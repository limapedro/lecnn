"""PTQ quantizer: torch model -> ONNX -> quantized .lecnn (INT8 or INT4 weights,
INT8 activations), calibrated on synthetic pattern inputs.

Usage: python benchmarks/quantize_ptq.py <modelname-substring> [--i4] [--steps N]
Example: python benchmarks/quantize_ptq.py resnet18 --i8
Writes benchmarks/tmp_bench/<name>_q8.lecnn (or _q4) and reports:
  FP32 torch sum/time (pattern input), quantized LeCNN sum/time, rel err.

Policy (v1):
- All conv weights quantized (i8 per-channel symmetric, or i4 packed).
- All conv outputs get INT8 activation scales from calibration max-abs,
  EXCEPT the graph output tensor and tensors feeding a Concat with
  mismatched scales (whole concat group falls back to FP32; executor
  dequantizes at group boundaries via scratch converts).
- First conv: FP32 input -> INT8 weights (int8w kernel) -> INT8 acts.
"""
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
import lecnn_convert  # noqa: E402
import bench_models as bm  # noqa: E402


def calibrate_scales_onnx(onnx_path, c, h, w, n_cal=4):
    """Max|tensor| per ONNX conv-output tensor via ORT intermediates (exact
    post-BN-fold tensors the converter will see)."""
    import onnxruntime as ort
    import onnx as _ox
    om = __import__("onnx").load(onnx_path)
    conv_outs = [n.output[0] for n in om.graph.node if n.op_type == "Conv"]
    # ORT requires intermediate tensors to be declared graph outputs.
    om2 = _ox.shape_inference.infer_shapes(_ox.load(onnx_path))
    vi_by_name = {vi.name: vi for vi in om2.graph.value_info}
    for nm in conv_outs:
        if nm in vi_by_name:
            om.graph.output.append(vi_by_name[nm])
    sess = ort.InferenceSession(om.SerializeToString(), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(123)
    cal = [bm.pattern_input(c, h, w)]
    for _ in range(n_cal - 1):
        cal.append((rng.standard_normal((1, c, h, w)) * 0.5).astype(np.float32))
    maxabs = {}
    for x in cal:
        outs = sess.run(conv_outs, {in_name: x})
        for nm, arr in zip(conv_outs, outs):
            v = float(np.abs(arr).max())
            if v > maxabs.get(nm, 0):
                maxabs[nm] = v
    return conv_outs, maxabs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode = "i4" if "--i4" in sys.argv else "i8"
    if not args:
        print(__doc__)
        return 2
    filt = args[0]
    reg = [r for r in bm.model_registry() if filt in r[0]]
    if not reg:
        print(f"no model matching {filt!r}")
        return 2
    name, task, builder, c, h, w = reg[0]
    torch.manual_seed(0)
    model = builder()
    if "--pretrained" in sys.argv:
        sd_path = os.path.join(bm.TMP, "resnet18_pretrained.pt")
        if os.path.exists(sd_path):
            model.load_state_dict(torch.load(sd_path, map_location="cpu"))
            print(f"loaded pretrained weights from {sd_path}")
        else:
            print("pretrained file not found, using random init")
    x_np = bm.pattern_input(c, h, w)
    onnx_path = os.path.join(bm.TMP, f"{name}.onnx")
    if "--pretrained" in sys.argv and os.path.exists(onnx_path):
        os.remove(onnx_path)  # cached export has random weights
    if not os.path.exists(onnx_path):
        torch.onnx.export(model.to("cpu").eval(), torch.tensor(x_np), onnx_path,
                          input_names=["input"], output_names=["output"],
                          opset_version=18, dynamo=False)
    import onnx
    om = onnx.load(onnx_path)
    conv_nodes = [n for n in om.graph.node if n.op_type == "Conv"]
    _, maxabs = calibrate_scales_onnx(onnx_path, c, h, w)
    out_final = om.graph.output[0].name
    weights = {}
    acts = {}
    for node in conv_nodes:
        weights[node.input[1]] = mode
        sc = maxabs.get(node.output[0], 1.0) / 127.0
        acts[node.output[0]] = max(float(sc), 1e-8)
    acts.pop(out_final, None)
    if "--weights-only" in sys.argv:
        acts = {}
    # Concat groups: equalize scales inside each group or fall back to FP32.
    g = om.graph
    for node in g.node:
        if node.op_type != "Concat":
            continue
        group = [nm for nm in node.input if nm in acts] + ([node.output[0]] if node.output[0] in acts else [])
        if not group:
            continue
        vals = [acts[nm] for nm in group]
        if max(vals) / max(min(vals), 1e-12) > 1.5:
            for nm in group:
                acts.pop(nm, None)
        else:
            mx = max(vals)
            for nm in group:
                acts[nm] = mx
    # FP32 reference sum/time from torch
    t_ms, t_sum, _ = bm.torch_checksum_and_time(model, x_np, iters=5)
    qpath = os.path.join(bm.TMP, f"{name}_q{'4' if mode == 'i4' else '8'}.lecnn")
    lecnn_convert.convert(onnx_path, qpath, quant={"weights": weights, "acts": acts})
    l_wall, l_gpu, l_sum = bm.lecnn_run(qpath, c, h, w, iters=5)
    rel = abs(l_sum - t_sum) / max(1.0, abs(t_sum))
    print(f"{name} {mode}: torch {t_ms:.3f}ms sum={t_sum:.6g} | lecnn-q wall={l_wall:.3f}ms gpu={l_gpu:.3f}ms "
          f"sum={l_sum:.6g} rel_err={rel:.2e} match={rel < 1e-2}")
    print(f"  file: {qpath} ({os.path.getsize(qpath)//1024} KiB)")
    if "--pretrained" in sys.argv:
        # full-logit comparison on the pattern input via --dump
        dump = qpath + ".bin"
        env = dict(os.environ)
        env["PATH"] = os.path.join(ROOT, "build", "Release") + ";" + env.get("PATH", "")
        subprocess.run([bm.RUNNER, qpath, "1", str(c), str(h), str(w), "1", f"--dump={dump}"],
                       capture_output=True, text=True, env=env, timeout=300)
        lq = np.fromfile(dump, dtype=np.float32)
        tq = t_sum  # placeholder
        model.eval()
        with torch.no_grad():
            out = model(torch.tensor(x_np, device=bm.DEVICE)).detach().cpu().numpy().reshape(-1)
        if lq.size == out.size:
            cos = float(np.dot(lq, out) / (np.linalg.norm(lq) * np.linalg.norm(out) + 1e-12))
            agree = int(np.argmax(lq) == np.argmax(out))
            print(f"  pretrained logit compare: cosine={cos:.6f} top1_agree={agree} "
                  f"maxabsdiff={np.abs(lq - out).max():.4f} torch_top1={out.argmax()} lecnn_top1={lq.argmax()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

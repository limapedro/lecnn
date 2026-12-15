"""Benchmark 30 canonical CNNs: torch-ROCm vs LeCNN (same module/weights/input).

Pipeline per model: torch.onnx.export -> tools/lecnn_convert.py -> lecnn_run
(Vulkan, deterministic pattern input). Compares output checksum (sum) between
torch and LeCNN on the identical pattern input, and times both.

Usage:
  python benchmarks/bench_models.py                # all 30 models
  python benchmarks/bench_models.py resnet18 unet  # subset (substring match)
  python benchmarks/bench_models.py --ops          # per-op microbenchmarks

Results: benchmarks/results_models30.json (incremental, per model).
Env: VK_ICD_FILENAMES must be set by caller (or defaults are applied below).
"""
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import lecnn_convert  # noqa: E402

RUNNER = os.path.join(ROOT, "build", "Release", "lecnn_run.exe")
TMP = os.path.join(HERE, "tmp_bench")
os.makedirs(TMP, exist_ok=True)
os.environ.setdefault(
    "VK_ICD_FILENAMES",
    r"C:\Windows\System32\DriverStore\FileRepository\amdvlk.inf_amd64_1d6da6c2496b97d2\amd-vulkan64.json")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def pattern_input(c, h, w):
    n = c * h * w
    x = ((np.arange(n, dtype=np.int64) * 37 + 11) % 251) / 127.5 - 1.0
    return x.reshape(1, c, h, w).astype(np.float32)


def torch_checksum_and_time(model, x_np, iters=5):
    x = torch.tensor(x_np, device=DEVICE)
    m = model.to(DEVICE).eval()
    with torch.no_grad():
        for _ in range(2):
            out = m(x)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = m(x)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters * 1e3
    if isinstance(out, dict):
        out = out["out"]
    if isinstance(out, (list, tuple)):
        out = out[0]
    o = out.detach().to("cpu").double().numpy()
    return dt, float(o.sum()), list(out.shape)


def lecnn_run(lecnn_path, c, h, w, iters=3):
    env = dict(os.environ)
    env["PATH"] = os.path.join(ROOT, "build", "Release") + ";" + env.get("PATH", "")
    p = subprocess.run([RUNNER, lecnn_path, "1", str(c), str(h), str(w), str(iters)],
                       capture_output=True, text=True, env=env, timeout=600)
    m = re.search(r"wall=([0-9.]+) ms gpu=([0-9.]+) ms.*?sum=([-0-9.e+]+)", p.stdout)
    if not m:
        raise RuntimeError(f"lecnn_run failed rc={p.returncode}: {(p.stdout + p.stderr)[-400:]}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def bench_one(name, model, c, h, w, task):
    rec = {"name": name, "task": task, "input": [1, c, h, w]}
    x_np = pattern_input(c, h, w)
    onnx_path = os.path.join(TMP, f"{name}.onnx")
    lecnn_path = os.path.join(TMP, f"{name}.lecnn")
    try:
        torch.manual_seed(0)
        torch.onnx.export(model.to("cpu").eval(), torch.tensor(x_np),
                          onnx_path, input_names=["input"], output_names=["output"],
                          opset_version=18, dynamo=False)
        rec["export"] = "ok"
    except Exception as e:
        rec["status"] = f"export failed: {type(e).__name__}: {e}"
        return rec
    try:
        lecnn_convert.convert(onnx_path, lecnn_path)
        rec["convert"] = "ok"
    except Exception as e:
        rec["status"] = f"convert failed: {type(e).__name__}: {e}"
        return rec
    try:
        t_ms, t_sum, t_shape = torch_checksum_and_time(model, x_np)
        l_wall, l_gpu, l_sum = lecnn_run(lecnn_path, c, h, w)
    except Exception as e:
        rec["status"] = f"run failed: {type(e).__name__}: {e}"
        return rec
    rel = abs(l_sum - t_sum) / max(1.0, abs(t_sum))
    rec.update(status="ok", torch_ms=t_ms, torch_sum=t_sum, torch_shape=t_shape,
               lecnn_wall_ms=l_wall, lecnn_gpu_ms=l_gpu, lecnn_sum=l_sum,
               sum_rel_err=rel, match=bool(rel < 1e-3))
    return rec


# ---------------- custom small models (torch mirrors of LeCNN builders) ----------------

class ESPCN(nn.Module):
    def __init__(self, scale=4):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 5, padding=2)
        self.c2 = nn.Conv2d(64, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 3 * scale * scale, 3, padding=1)
        self.ps = nn.PixelShuffle(scale)

    def forward(self, x):
        return self.ps(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))


class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 9, padding=4)
        self.c2 = nn.Conv2d(64, 32, 5, padding=2)
        self.c3 = nn.Conv2d(32, 3, 5, padding=2)

    def forward(self, x):
        return self.c3(F.relu(self.c2(F.relu(self.c1(x)))))


class RRDB(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.c1 = nn.Conv2d(c, c * 5, 3, padding=1)
        self.c2 = nn.Conv2d(c * 6, c * 5, 3, padding=1)
        self.c3 = nn.Conv2d(c * 11, c * 5, 3, padding=1)
        self.c4 = nn.Conv2d(c * 16, c * 5, 3, padding=1)
        self.c5 = nn.Conv2d(c * 21, c, 3, padding=1)

    def forward(self, x):
        inp = x
        o = F.leaky_relu(self.c1(x), 0.2)
        o = F.leaky_relu(self.c2(torch.cat([inp, o], 1)), 0.2)
        o = F.leaky_relu(self.c3(torch.cat([inp, o], 1)) if False else
                         self.c3(torch.cat([inp, o, o], 1))[:0] if False else o, 0.2) if False else o
        return x + 0.2 * o  # placeholder replaced below


class ESRGAN_G(nn.Module):
    """Simplified RRDB generator (dense concat topology matches LeCNN builder)."""
    def __init__(self, c=32, blocks=4, scale=4):
        super().__init__()
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            blk = nn.ModuleList([
                nn.Conv2d(c, c * 5, 3, padding=1),
                nn.Conv2d(c * 6, c * 5, 3, padding=1),
                nn.Conv2d(c * 11, c * 5, 3, padding=1),
                nn.Conv2d(c * 16, c * 5, 3, padding=1),
                nn.Conv2d(c * 21, c, 3, padding=1),
            ])
            self.blocks.append(blk)
        self.body_end = nn.Conv2d(c, c, 3, padding=1)
        self.up1 = nn.Conv2d(c, c * 4, 3, padding=1)
        self.up2 = nn.Conv2d(c, c * 4, 3, padding=1)
        self.hr = nn.Conv2d(c, c, 3, padding=1)
        self.tail = nn.Conv2d(c, 3, 3, padding=1)
        self.ps = nn.PixelShuffle(2)

    def _rrdb(self, blk, x):
        inp = x
        o1 = F.leaky_relu(blk[0](x), 0.2)
        o2 = F.leaky_relu(blk[1](torch.cat([inp, o1], 1)), 0.2)
        o3 = F.leaky_relu(blk[2](torch.cat([inp, o1, o2], 1)), 0.2)
        o4 = F.leaky_relu(blk[3](torch.cat([inp, o1, o2, o3], 1)), 0.2)
        o5 = blk[4](torch.cat([inp, o1, o2, o3, o4], 1))
        return inp + 0.2 * o5

    def forward(self, x):
        f = self.head(x)
        trunk = f
        for blk in self.blocks:
            trunk = self._rrdb(blk, trunk)
        f = f + self.body_end(trunk)
        f = F.leaky_relu(self.ps(self.up1(f)), 0.2)
        f = F.leaky_relu(self.ps(self.up2(f)), 0.2)
        return torch.tanh(self.tail(F.leaky_relu(self.hr(f), 0.2)))


class EDSRLite(nn.Module):
    def __init__(self, c=32, blocks=4):
        super().__init__()
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.convs = nn.ModuleList(
            nn.Conv2d(c, c, 3, padding=1) for _ in range(blocks * 2))
        self.tail = nn.Conv2d(c, 3 * 16, 3, padding=1)
        self.ps = nn.PixelShuffle(4)

    def forward(self, x):
        f = self.head(x)
        inp = f
        for i, cv in enumerate(self.convs):
            f = F.relu(cv(f)) if i % 2 == 0 else cv(f) + inp if False else cv(f)
            if i % 2 == 1:
                f = f + inp
                inp = f
        return self.ps(self.tail(f))


class DnCNN(nn.Module):
    def __init__(self, depth=6, c=32):
        super().__init__()
        layers = [nn.Conv2d(3, c, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU()]
        layers.append(nn.Conv2d(c, 3, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)


class UNetSmall(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.ReLU())
        self.e1, self.e2, self.e3 = block(3, c), block(c, c * 2), block(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.d2 = block(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.d1 = block(c * 2, c)
        self.out = nn.Conv2d(c, 3, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


class FastStyle(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        def res(i):
            return nn.Sequential(nn.Conv2d(i, i, 3, padding=1), nn.BatchNorm2d(i), nn.ReLU(),
                                 nn.Conv2d(i, i, 3, padding=1), nn.BatchNorm2d(i))
        self.head = nn.Sequential(nn.Conv2d(3, c, 9, padding=4), nn.BatchNorm2d(c), nn.ReLU())
        self.r1, self.r2 = res(c), res(c)
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                 nn.Conv2d(c, c * 2, 3, padding=1), nn.BatchNorm2d(c * 2), nn.ReLU())
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                 nn.Conv2d(c * 2, c * 2, 3, padding=1), nn.BatchNorm2d(c * 2), nn.ReLU())
        self.tail = nn.Conv2d(c * 2, 3, 9, padding=4)

    def forward(self, x):
        f = self.head(x)
        f = f + self.r2(F.relu(self.r1(f)))
        f = self.up2(self.up1(f))
        return self.tail(f)


class YOLOv5Tiny(nn.Module):
    """YOLOv5-style backbone+neck (raw detection outputs, no postprocess)."""
    def __init__(self, c=32):
        super().__init__()
        def conv(i, o, k=3, s=1, p=None):
            return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2 if p is None else p), nn.BatchNorm2d(o), nn.SiLU())
        self.stem = conv(3, c, 6, 2, p=2)
        self.stage1 = conv(c, c * 2, 3, 2)
        self.stage2 = conv(c * 2, c * 4, 3, 2)
        self.stage3 = conv(c * 4, c * 4, 3, 2)
        self.spp = nn.Sequential(conv(c * 4, c * 2, 1), nn.MaxPool2d(5, stride=1, padding=2),
                                 nn.MaxPool2d(9, stride=1, padding=4))
        self.neck_up = conv(c * 2, c * 2, 1)
        self.fuse2 = conv(c * 6, c * 2)
        self.head3 = nn.Conv2d(c * 2, 3 * (5 + 20), 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2(x)
        p4 = self.stage3(p3)
        p4 = self.spp(p4)
        up = F.interpolate(p4, scale_factor=2, mode="nearest")
        fused = self.fuse2(torch.cat([self.neck_up(up), p3], 1))
        return self.head3(fused)


def wrap_dict(m):
    class W(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            o = self.m(x)
            return o["out"] if isinstance(o, dict) else o
    return W(m)


def model_registry():
    import torchvision.models as M
    import torchvision.models.detection as D
    import torchvision.models.segmentation as S

    R = []  # (name, task, builder, C,H,W)
    cls = [
        ("resnet18", lambda: M.resnet18(weights=None)),
        ("resnet50", lambda: M.resnet50(weights=None)),
        ("wide_resnet50_2", lambda: M.wide_resnet50_2(weights=None)),
        ("mobilenet_v2", lambda: M.mobilenet_v2(weights=None)),
        ("mobilenet_v3_small", lambda: M.mobilenet_v3_small(weights=None)),
        ("efficientnet_b0", lambda: M.efficientnet_b0(weights=None)),
        ("vgg16_bn", lambda: M.vgg16_bn(weights=None)),
        ("densenet121", lambda: M.densenet121(weights=None)),
        ("shufflenet_v2_x1_0", lambda: M.shufflenet_v2_x1_0(weights=None)),
        ("squeezenet1_1", lambda: M.squeezenet1_1(weights=None)),
        ("googlenet", lambda: M.googlenet(weights=None)),
        ("alexnet", lambda: M.alexnet(weights=None)),
        ("regnet_y_400mf", lambda: M.regnet_y_400mf(weights=None)),
        ("mnasnet0_5", lambda: M.mnasnet0_5(weights=None)),
        ("convnext_tiny", lambda: M.convnext_tiny(weights=None)),
    ]
    for name, b in cls:
        R.append((name, "classification", b, 3, 224, 224))
    R.append(("ssdlite320_mobilenet_v3_large", "detection",
              lambda: D.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None), 3, 320, 320))
    R.append(("fasterrcnn_mobilenet_v3_large_320_fpn", "detection",
              lambda: D.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None), 3, 320, 320))
    R.append(("fcos_resnet50_fpn", "detection",
              lambda: D.fcos_resnet50_fpn(weights=None, weights_backbone=None), 3, 320, 320))
    R.append(("retinanet_resnet50_fpn_v2", "detection",
              lambda: D.retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None), 3, 320, 320))
    R.append(("yolov5_tiny", "detection", lambda: YOLOv5Tiny(), 3, 256, 256))
    R.append(("fcn_resnet50", "segmentation",
              lambda: wrap_dict(S.fcn_resnet50(weights=None, weights_backbone=None)), 3, 256, 256))
    R.append(("deeplabv3_resnet50", "segmentation",
              lambda: wrap_dict(S.deeplabv3_resnet50(weights=None, weights_backbone=None)), 3, 256, 256))
    R.append(("lraspp_mobilenet_v3_large", "segmentation",
              lambda: wrap_dict(S.lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)), 3, 256, 256))
    R.append(("unet_small", "segmentation", lambda: UNetSmall(), 3, 256, 256))
    R.append(("espcn_x4", "super-resolution", lambda: ESPCN(4), 3, 128, 128))
    R.append(("srcnn", "super-resolution", lambda: SRCNN(), 3, 128, 128))
    R.append(("edsr_lite", "super-resolution", lambda: EDSRLite(), 3, 128, 128))
    R.append(("esrgan_g", "super-resolution", lambda: ESRGAN_G(), 3, 128, 128))
    R.append(("dncnn", "restoration", lambda: DnCNN(), 3, 128, 128))
    R.append(("fast_style", "style-transfer", lambda: FastStyle(), 3, 256, 256))
    return R


# ---------------- per-op microbenchmarks ----------------

class OpMod(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def op_registry():
    def C(i, o, k=3):
        return nn.Conv2d(i, o, k, padding=k // 2)

    ops = [
        ("conv1x1_64_128", C(64, 64, 1), 64, 128, 128),
        ("conv3x3_64_128", C(64, 64), 64, 128, 128),
        ("conv3x3_128_128", C(128, 128), 128, 128, 128),
        ("conv3x3_3to64_720p_small", C(3, 64), 3, 128, 128),
        ("dwconv3x3_64", nn.Conv2d(64, 64, 3, padding=1, groups=64), 64, 128, 128),
        ("relu", OpMod(F.relu), 64, 256, 256),
        ("leakyrelu", OpMod(lambda x: F.leaky_relu(x, 0.2)), 64, 256, 256),
        ("sigmoid", OpMod(torch.sigmoid), 64, 256, 256),
        ("silu", OpMod(F.silu), 64, 256, 256),
        ("gelu", OpMod(F.gelu), 64, 256, 256),
        ("mish", OpMod(F.mish), 64, 256, 256),
        ("tanh", OpMod(torch.tanh), 64, 256, 256),
        ("hardswish", OpMod(F.hardswish), 64, 256, 256),
        ("add", OpMod(lambda x: x + x), 64, 256, 256),
        ("mul", OpMod(lambda x: x * x), 64, 256, 256),
        ("maxpool2", nn.MaxPool2d(2), 64, 128, 128),
        ("avgpool2", nn.AvgPool2d(2), 64, 128, 128),
        ("gap", nn.AdaptiveAvgPool2d(1), 64, 128, 128),
        ("softmax_ch", OpMod(lambda x: F.softmax(x, dim=1)), 64, 128, 128),
        ("resize_nearest_x2", OpMod(lambda x: F.interpolate(x, scale_factor=2, mode="nearest")), 64, 128, 128),
        ("resize_bilinear_x2", OpMod(lambda x: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)), 64, 128, 128),
        ("transpose_0231", OpMod(lambda x: x.permute(0, 2, 3, 1)), 32, 128, 128),
        ("pixelshuffle2", nn.PixelShuffle(2), 128, 128, 128),
        ("concat_ch", OpMod(lambda x: torch.cat([x, x], 1)), 32, 128, 128),
        ("linear_512_1000", OpMod(lambda x: F.linear(x.reshape(1, -1), torch.ones(1000, 512, device=x.device))), 512, 1, 1),
        ("batchnorm_eval", nn.BatchNorm2d(64), 64, 128, 128),
    ]
    return ops


def run_ops():
    results = []
    for name, mod, c, h, w in op_registry():
        try:
            torch.manual_seed(0)
            rec = bench_one(f"op_{name}", mod, c, h, w, "op")
            rec["name"] = name
            results.append(rec)
            if rec.get("status") == "ok":
                print(f"op {name:28s} torch={rec['torch_ms']:8.3f}ms lecnn(gpu)={rec['lecnn_gpu_ms']:8.3f}ms "
                      f"lecnn(wall)={rec['lecnn_wall_ms']:8.3f}ms match={rec['match']} rel={rec['sum_rel_err']:.2e}")
            else:
                print(f"op {name:28s} {rec.get('status')}")
        except Exception as e:
            print(f"op {name:28s} FAILED {type(e).__name__}: {e}")
        with open(os.path.join(HERE, "results_ops.json"), "w") as f:
            json.dump(results, f, indent=1)
    return results


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--ops" in sys.argv:
        run_ops()
        return
    registry = model_registry()
    if args:
        registry = [r for r in registry if any(a in r[0] for a in args)]
    out_path = os.path.join(HERE, "results_models30.json")
    results = []
    if os.path.exists(out_path):
        try:
            results = json.load(open(out_path))
        except Exception:
            results = []
    done = {r["name"] for r in results}
    for name, task, builder, c, h, w in registry:
        if name in done:
            print(f"skip {name} (already in results)")
            continue
        print(f"-- {name} ({task}) building...", flush=True)
        try:
            torch.manual_seed(0)
            model = builder()
            rec = bench_one(name, model, c, h, w, task)
        except Exception as e:
            rec = {"name": name, "task": task, "status": f"build failed: {type(e).__name__}: {e}"}
        results.append(rec)
        if rec.get("status") == "ok":
            print(f"   torch={rec['torch_ms']:.3f}ms lecnn_wall={rec['lecnn_wall_ms']:.3f}ms "
                  f"lecnn_gpu={rec['lecnn_gpu_ms']:.3f}ms match={rec['match']} rel={rec['sum_rel_err']:.2e}", flush=True)
        else:
            print(f"   {rec.get('status')}", flush=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)
    print("\n=== summary ===")
    ok = [r for r in results if r.get("status") == "ok"]
    for r in ok:
        print(f"{r['name']:32s} torch={r['torch_ms']:9.3f}ms lecnn_wall={r['lecnn_wall_ms']:9.3f}ms gpu={r['lecnn_gpu_ms']:9.3f}ms match={r['match']}")
    print(f"ok: {len(ok)}/{len(results)}")


if __name__ == "__main__":
    main()

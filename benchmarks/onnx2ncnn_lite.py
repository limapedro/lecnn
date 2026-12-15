"""Minimal ONNX -> NCNN param/bin converter for the common CNN subset.

Supports: Conv, ConvolutionDepthWise (group==Cin), Relu, LeakyRelu (slope),
Clip, Sigmoid, Add/Sub/Mul/Div (BinaryOp), MaxPool/AveragePool,
GlobalAveragePool, Flatten, Gemm (InnerProduct), PixelShuffle/DepthToSpace,
Identity. Binary layout matches NCNN ModelBinFromDataReader: type-0 loads
(weights) carry a 4-byte zero tag; type-1 loads (biases) are raw floats.

Usage: python benchmarks/onnx2ncnn_lite.py model.onnx prefix
Writes prefix.param / prefix.bin. Input blob is named "data", output "output".
"""
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

BINOP = {"Add": 0, "Sub": 1, "Mul": 3, "Div": 4}


def sanitize(name):
    return name.replace("/", "_").replace(".", "_").replace(" ", "_")


def convert(onnx_path, prefix):
    model = onnx.load(onnx_path)
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass
    g = model.graph
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        try:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        except Exception:
            continue
        if dims and all(d > 0 for d in dims):
            shapes[vi.name] = dims
    for init in g.initializer:
        shapes[init.name] = list(init.dims)
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    inits[n.output[0]] = numpy_helper.to_array(a.t).astype(np.float32)
                elif a.name == "value_float":
                    inits[n.output[0]] = np.array([a.f], dtype=np.float32)
                elif a.name == "value_floats":
                    inits[n.output[0]] = np.array(list(a.floats), dtype=np.float32)
    for n in g.node:  # exporter renames initializers through Identity nodes
        if n.op_type == "Identity" and n.input[0] in inits:
            inits[n.output[0]] = inits[n.input[0]]
    out_final = g.output[0].name

    alias = {}
    for n in g.node:
        if n.op_type == "Identity":
            alias[n.output[0]] = n.input[0]
    eff_final = out_final
    while eff_final in alias:
        eff_final = alias[eff_final]

    def blob(name):
        while name in alias:
            name = alias[name]
        if name == eff_final:
            return "output"
        return sanitize(name)

    layers = []
    bin_parts = []
    blobs = set()
    counter = [0]

    def layer(typ, bottoms, tops, params=""):
        counter[0] += 1
        nm = f"{typ}{counter[0]}"
        for b in bottoms + tops:
            blobs.add(b)
        layers.append(f"{typ} {nm} {len(bottoms)} {len(tops)} " +
                      " ".join(bottoms + tops) + (f" {params}" if params else ""))
        return nm

    init_names = set(inits)
    graph_input = next(gi.name for gi in g.input if gi.name not in init_names)
    alias[graph_input] = "data"  # Input layer top blob is named "data"
    ish = shapes[graph_input]
    while len(ish) < 4:
        ish = [1] + ish if len(ish) < 3 else ish + [1]
    layer("Input", [], ["data"], f"0={ish[3]} 1={ish[2]} 2={ish[1]}")

    def wtag(arr):
        bin_parts.append(b"\x00\x00\x00\x00" + arr.astype(np.float32).tobytes(order="C"))

    def wraw(arr):
        bin_parts.append(arr.astype(np.float32).tobytes(order="C"))

    for node in g.node:
        attrs = {}
        for a in node.attribute:
            v = onnx.helper.get_attribute_value(a)
            attrs[a.name] = v.decode() if isinstance(v, bytes) else v
        op = node.op_type
        if op == "Constant":
            continue
        if op == "Identity":
            alias[node.output[0]] = node.input[0]
            continue
        x = blob(node.input[0])
        y = blob(node.output[0])
        if op == "Conv":
            w = inits[node.input[1]]
            cout, cin_g, kh, kw = w.shape
            strides = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            # ONNX pads [top,left,bottom,right] (x1,x2 begin; x1,x2 end) for 4D: [t,l,b,r]
            pt, pl, pb, pr = [int(v) for v in pads]
            grp = int(attrs.get("group", 1))
            b = inits[node.input[2]] if len(node.input) > 2 and node.input[2] else None
            params = f"0={cout} 1={kw} 11={kh} 3={int(strides[1])} 13={int(strides[0])} " \
                     f"4={pl} 15={pr} 14={pt} 16={pb} 5={1 if b is not None else 0} 6={w.size}"
            in_cin = shapes.get(node.input[0], [1, 0])[1]
            if grp > 1 and grp == in_cin and cin_g == 1:  # depthwise: group == cin
                layer("ConvolutionDepthWise", [x], [y], params + f" 7={grp}")
            elif grp == 1:
                layer("Convolution", [x], [y], params)
            else:
                raise ValueError(f"grouped conv (group={grp}) not supported")
            wtag(w)
            if b is not None:
                wraw(b)
        elif op == "Relu":
            layer("ReLU", [x], [y], "0=0")
        elif op == "LeakyRelu":
            layer("ReLU", [x], [y], f"0={float(attrs.get('alpha', 0.01))}")
        elif op == "Clip":
            lo = float(attrs.get("min", -3.4e38))
            hi = float(attrs.get("max", 3.4e38))
            if len(node.input) > 1 and node.input[1] in inits:
                lo = float(inits[node.input[1]].reshape(-1)[0])
            if len(node.input) > 2 and node.input[2] in inits:
                hi = float(inits[node.input[2]].reshape(-1)[0])
            layer("Clip", [x], [y], f"0={lo} 1={hi}")
        elif op == "Sigmoid":
            layer("Sigmoid", [x], [y])
        elif op in BINOP:
            layer("BinaryOp", [x, blob(node.input[1])], [y], f"0={BINOP[op]}")
        elif op in ("MaxPool", "AveragePool"):
            kh, kw = [int(v) for v in attrs["kernel_shape"]]
            strides = attrs.get("strides", [kh, kw])
            pads = attrs.get("pads", [0, 0, 0, 0])
            ptype = 0 if op == "MaxPool" else 1
            layer("Pooling", [x], [y],
                  f"0={ptype} 1={kw} 11={kh} 2={int(strides[1])} 12={int(strides[0])} "
                  f"3={int(pads[1])} 14={int(pads[0])} 6={int(attrs.get('count_include_pad', 0))}")
        elif op == "GlobalAveragePool":
            layer("Pooling", [x], [y], "0=1 1=1 11=1 4=1")
        elif op == "Flatten":
            layer("Flatten", [x], [y])
        elif op == "Gemm":
            w = inits[node.input[1]]
            if int(attrs.get("transB", 0)) == 0:
                w = w.T.copy()
            b = inits[node.input[2]] if len(node.input) > 2 and node.input[2] else None
            in_shape = shapes.get(node.input[0], [])
            if len(in_shape) == 4:
                # per-pixel linear -> 1x1 Convolution
                wflat = w.reshape(w.shape[0], w.shape[1], 1, 1)
                params = f"0={w.shape[0]} 1=1 11=1 3=1 13=1 5={1 if b is not None else 0} 6={w.size}"
                layer("Convolution", [x], [y], params)
                wtag(wflat)
            else:
                params = f"0={w.shape[0]} 1={1 if b is not None else 0} 2={w.size}"
                layer("InnerProduct", [x], [y], params)
                wtag(w)
            if b is not None:
                wraw(b)
        elif op in ("PixelShuffle", "DepthToSpace"):
            r = int(attrs.get("upscale_factor", attrs.get("blocksize", 0)))
            layer("PixelShuffle", [x], [y], f"0={r}")
        else:
            raise ValueError(f"unsupported op {op!r}")

    with open(prefix + ".param", "w") as f:
        f.write("7767517\n")
        f.write(f"{len(layers)} {len(blobs)}\n")
        for ln in layers:
            f.write(ln + "\n")
    with open(prefix + ".bin", "wb") as f:
        for part in bin_parts:
            f.write(part)
    print(f"wrote {prefix}.param/.bin: {len(layers)} layers, {len(blobs)} blobs")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    convert(sys.argv[1], sys.argv[2])

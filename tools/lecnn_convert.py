"""Convert an ONNX model to LeCNN .lecnn format v5.

Supported ONNX ops (mapped to LeCNN primitives):
  Conv (dilation 1), Relu, LeakyRelu, Clip, Add, Sub, Mul, Div, Concat(axis=1),
  PixelShuffle / DepthToSpace(CRD), MaxPool, AveragePool (count_include_pad=0),
  GlobalAveragePool, Sigmoid, Tanh, HardSwish, Erf, Softmax(axis=1),
  BatchNormalization (folded into preceding Conv when possible, else
  CHANNEL_AFFINE), Flatten, Reshape, Squeeze, Unsqueeze, Resize (nearest/linear,
  axes 2,3), Transpose (4D), Gemm, MatMul (+ optional following Add bias fuse).
Anything else is an error (by design: the subset is what LeCNN kernels implement).

Usage: python tools/lecnn_convert.py model.onnx model.lecnn

The binary layout mirrors src/core/model.c exactly (see docs/FORMAT.md):
header, slots (dtype/dims/flags/shape/payload/scales), nodes (raw
lecnn_node struct: 13 int32 + 2 float32 + 4 int32 = 76 bytes, no padding
since every field is 4-byte aligned).
"""
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

LECNN_F32 = 0
WEIGHT = 1

OP_CONV2D = 0
OP_RELU = 1
OP_PIXELSHUFFLE = 2
OP_ADD = 3
OP_LEAKY_RELU = 4
OP_MUL = 5
OP_CLAMP = 6
OP_CONCAT = 7
OP_MAXPOOL2D = 8
OP_AVGPOOL2D = 9
OP_GLOBAL_AVGPOOL = 10
OP_SIGMOID = 11
OP_SILU = 12
OP_GELU = 13
OP_MISH = 14
OP_TANH = 15
OP_SOFTMAX_CH = 16
OP_CHANNEL_AFFINE = 17
OP_RESIZE = 18
OP_RESHAPE = 19
OP_LINEAR = 20
OP_TRANSPOSE = 21
OP_HARDSWISH = 22
OP_SUB = 23
OP_DIV = 24
OP_ERF = 25

NONE = 0xFFFFFFFF


def node_bytes(nd):
    def s32(v):
        return v - 2**32 if v > 0x7FFFFFFF else v
    ins = [s32(v) for v in (list(nd["inputs"]) + [NONE] * (2 - len(nd["inputs"])))]
    return struct.pack(
        "<13i2f4i",
        nd["op"], len(nd["inputs"]), ins[0], ins[1],
        s32(nd["weight"]), s32(nd["bias"]), nd["output"],
        nd.get("stride", (1, 1))[0], nd.get("stride", (1, 1))[1],
        nd.get("pad", (0, 0))[0], nd.get("pad", (0, 0))[1],
        nd.get("groups", 1), nd.get("relu", 0),
        float(nd.get("alpha", 0.0)), float(nd.get("beta", 0.0)),
        nd.get("upscale", 0), nd.get("kernel_h", 0), nd.get("kernel_w", 0),
        nd.get("axis", 0),
    )


def convert(onnx_path, out_path):
    model = onnx.load(onnx_path)
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as e:  # shape inference is best-effort; ops needing shapes will error clearly
        print(f"warning: shape inference failed: {e}", file=sys.stderr)
    graph = model.graph

    # concrete shapes by tensor name (for reshape/resize/linear decisions)
    shapes = {}
    for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
        try:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        except Exception:
            continue
        if dims and all(d > 0 for d in dims):
            shapes[vi.name] = dims
    for init in graph.initializer:
        shapes[init.name] = list(init.dims)

    slots = []   # dicts: dtype, dims, flags, shape, array(np|None)
    name_to_slot = {}
    slot_arrays = {}  # slot idx -> np array (for weight folding)

    def add_slot(name, dtype, dims, flags, shape, array=None):
        idx = len(slots)
        slots.append(dict(dtype=dtype, dims=dims, flags=flags,
                          shape=list(shape), array=array))
        if name:
            name_to_slot[name] = idx
        if array is not None:
            slot_arrays[idx] = array
        return idx

    def slot_of(name):
        if name not in name_to_slot:
            raise ValueError(f"unknown tensor {name!r}")
        return name_to_slot[name]

    def const_array(name):
        idx = name_to_slot.get(name)
        if idx is None or idx not in slot_arrays:
            raise ValueError(f"tensor {name!r} is not a constant")
        return slot_arrays[idx]

    def const_scalar(name, default=None):
        try:
            a = const_array(name)
            return float(a.reshape(-1)[0])
        except Exception:
            return default

    # graph input (first non-initializer input)
    init_names = {i.name for i in graph.initializer}
    input_slot = None
    for gi in graph.input:
        if gi.name in init_names:
            continue
        shape = list(shapes.get(gi.name, [d.dim_value for d in gi.type.tensor_type.shape.dim]))
        while len(shape) < 4:
            shape.append(1)
        input_slot = add_slot(gi.name, LECNN_F32, 4, 0, shape)
        break
    if input_slot is None:
        raise ValueError("no graph input found")

    # initializers -> weight slots
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        shape = list(arr.shape)
        while len(shape) < 4:
            shape.append(1)
        add_slot(init.name, LECNN_F32, len(shape), WEIGHT, shape, array=arr)

    nodes = []          # node dicts (packed at write time so folding can patch)
    conv_map = {}       # output slot -> dict(w=slot, b=slot|None, node=dict, cout)

    def emit(op, inputs, output_slot, **kw):
        nd = dict(op=op, inputs=list(inputs), weight=kw.pop("weight", NONE),
                  bias=kw.pop("bias", NONE), output=output_slot)
        nd.update(kw)
        nodes.append(nd)
        return nd

    def new_out(name, dims=4, shape=(1, 1, 1, 1)):
        return add_slot(name, LECNN_F32, dims, 0, list(shape))

    def zero_bias(cout):
        arr = np.zeros((cout,), dtype=np.float32)
        return add_slot(None, LECNN_F32, 4, WEIGHT, [cout, 1, 1, 1], array=arr)

    onnx_nodes = list(graph.node)
    i = 0
    while i < len(onnx_nodes):
        node = onnx_nodes[i]
        i += 1
        attrs = {}
        for a in node.attribute:
            v = onnx.helper.get_attribute_value(a)
            attrs[a.name] = v.decode() if isinstance(v, bytes) else v
        op = node.op_type
        out_name = node.output[0]

        if op == "Identity":
            name_to_slot[out_name] = slot_of(node.input[0])
            continue

        if op == "Constant":
            arr = None
            for a in node.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t).astype(np.float32)
                elif a.name == "value_float":
                    arr = np.array([a.f], dtype=np.float32)
                elif a.name == "value_int":
                    arr = np.array([a.i], dtype=np.float32)
                elif a.name == "value_floats":
                    arr = np.array(list(a.floats), dtype=np.float32)
                elif a.name == "value_ints":
                    arr = np.array(list(a.ints), dtype=np.float32)
            if arr is None:
                raise ValueError("Constant without value")
            shape = list(arr.shape)
            while len(shape) < 4:
                shape.append(1)
            add_slot(out_name, LECNN_F32, len(shape), WEIGHT, shape, array=arr)
            continue

        if op == "Conv":
            dil = attrs.get("dilations", [1, 1])
            if list(dil) != [1, 1]:
                raise ValueError("dilated conv not supported")
            strides = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            if pads[0] != pads[2] or pads[1] != pads[3]:
                raise ValueError("asymmetric padding not supported")
            x = slot_of(node.input[0])
            w = slot_of(node.input[1])
            cout = int(slot_arrays[w].shape[0])
            if len(node.input) > 2 and node.input[2]:
                b = slot_of(node.input[2])
            else:
                b = zero_bias(cout)  # LeCNN conv shaders require a bias buffer
            out_slot = new_out(out_name)
            nd = emit(OP_CONV2D, [x], out_slot, weight=w, bias=b,
                      stride=(int(strides[0]), int(strides[1])),
                      pad=(int(pads[0]), int(pads[1])),
                      groups=int(attrs.get("group", 1)))
            conv_map[out_slot] = dict(w=w, b=b, node=nd, cout=cout)
        elif op == "BatchNormalization":
            if int(attrs.get("training_mode", 0)) != 0:
                raise ValueError("training-mode BatchNorm not supported")
            eps = float(attrs.get("epsilon", 1e-5))
            scale = const_array(node.input[1])   # gamma
            shift = const_array(node.input[2])   # beta
            mean = const_array(node.input[3])
            var = const_array(node.input[4])
            s = (scale / np.sqrt(var + eps)).astype(np.float32)
            x = slot_of(node.input[0])
            if x in conv_map:
                # fold into the preceding conv: w' = w*s, b' = (b-mean)*s+beta
                cm = conv_map[x]
                warr = slot_arrays[cm["w"]]
                slot_arrays[cm["w"]] = (warr * s.reshape((-1,) + (1,) * (warr.ndim - 1))).astype(np.float32)
                slots[cm["w"]]["array"] = slot_arrays[cm["w"]]
                if cm["b"] is None:
                    cm["b"] = zero_bias(cm["cout"])
                    cm["node"]["bias"] = cm["b"]
                barr = slot_arrays[cm["b"]]
                nb = ((barr - mean) * s + shift).astype(np.float32)
                slot_arrays[cm["b"]] = nb
                slots[cm["b"]]["array"] = nb
                name_to_slot[out_name] = x  # BN output aliases conv output slot
            else:
                sh = (shift - mean * s).astype(np.float32)
                ws = add_slot(None, LECNN_F32, 4, WEIGHT, [len(s), 1, 1, 1], array=s)
                wb = add_slot(None, LECNN_F32, 4, WEIGHT, [len(s), 1, 1, 1], array=sh)
                out_slot = new_out(out_name)
                emit(OP_CHANNEL_AFFINE, [x], out_slot, weight=ws, bias=wb)
        elif op in ("Relu", "LeakyRelu", "Sigmoid", "Tanh", "HardSwish", "Erf",
                    "GlobalAveragePool"):
            lut = {"Relu": OP_RELU, "LeakyRelu": OP_LEAKY_RELU, "Sigmoid": OP_SIGMOID,
                   "Tanh": OP_TANH, "HardSwish": OP_HARDSWISH, "Erf": OP_ERF,
                   "GlobalAveragePool": OP_GLOBAL_AVGPOOL}
            out_slot = new_out(out_name)
            kw = {}
            if op == "LeakyRelu":
                kw["alpha"] = float(attrs.get("alpha", 0.01))
            emit(lut[op], [slot_of(node.input[0])], out_slot, **kw)
        elif op in ("MaxPool", "AveragePool"):
            if list(attrs.get("dilations", [1, 1])) != [1, 1]:
                raise ValueError("dilated pooling not supported")
            if op == "AveragePool" and int(attrs.get("count_include_pad", 0)) != 0:
                raise ValueError("AveragePool count_include_pad=1 not supported")
            kh, kw_ = [int(v) for v in attrs["kernel_shape"]]
            strides = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            if pads[0] != pads[2] or pads[1] != pads[3]:
                raise ValueError("asymmetric padding not supported")
            out_slot = new_out(out_name)
            emit(OP_MAXPOOL2D if op == "MaxPool" else OP_AVGPOOL2D,
                 [slot_of(node.input[0])], out_slot,
                 stride=(int(strides[0]), int(strides[1])),
                 pad=(int(pads[0]), int(pads[1])),
                 kernel_h=kh, kernel_w=kw_,
                 groups=int(attrs.get("ceil_mode", 0)))  # groups field = ceil flag for pools
        elif op == "Softmax":
            axis = int(attrs.get("axis", -1))
            if axis != 1:
                raise ValueError(f"Softmax axis={axis} not supported (only channel axis=1)")
            out_slot = new_out(out_name)
            emit(OP_SOFTMAX_CH, [slot_of(node.input[0])], out_slot, axis=1)
        elif op == "PixelShuffle":
            if attrs.get("mode", "pixelshuffle") != "pixelshuffle":
                raise ValueError(f"PixelShuffle mode {attrs.get('mode')!r} not supported")
            out_slot = new_out(out_name)
            emit(OP_PIXELSHUFFLE, [slot_of(node.input[0])], out_slot,
                 upscale=int(attrs["upscale_factor"]))
        elif op == "DepthToSpace":
            if attrs.get("mode", "CRD") != "CRD":
                raise ValueError(f"DepthToSpace mode {attrs.get('mode')!r} not supported (only 'CRD')")
            out_slot = new_out(out_name)
            emit(OP_PIXELSHUFFLE, [slot_of(node.input[0])], out_slot,
                 upscale=int(attrs["blocksize"]))
        elif op in ("Add", "Sub", "Mul", "Div"):
            lut = {"Add": OP_ADD, "Sub": OP_SUB, "Mul": OP_MUL, "Div": OP_DIV}
            a, b = slot_of(node.input[0]), slot_of(node.input[1])
            # scalar broadcast constants: materialize as full-shape const slot via reshape target shape
            oshape = shapes.get(out_name)
            for which, nm in ((0, node.input[0]), (1, node.input[1])):
                sidx = a if which == 0 else b
                arr = slot_arrays.get(sidx)
                bshape = shapes.get(nm) or (list(arr.shape) if arr is not None else None)
                if arr is not None and oshape and bshape is not None and list(bshape) != list(oshape):
                    try:
                        full = np.broadcast_to(arr, oshape).astype(np.float32).copy()
                    except ValueError:
                        continue
                    nslot = add_slot(None, LECNN_F32, 4, WEIGHT, list(oshape), array=full)
                    if which == 0:
                        a = nslot
                    else:
                        b = nslot
            out_slot = new_out(out_name)
            emit(lut[op], [a, b], out_slot)
        elif op == "Concat":
            if int(attrs.get("axis", 1)) != 1:
                raise ValueError("only channel-axis (axis=1) Concat supported")
            acc = slot_of(node.input[0])
            for j, nm in enumerate(node.input[1:]):
                last = j == len(node.input) - 2
                s = new_out(out_name) if last else new_out(None)
                emit(OP_CONCAT, [acc, slot_of(nm)], s, axis=1)
                acc = s
        elif op == "Clip":
            lo = float(attrs.get("min", -3.4e38))
            hi = float(attrs.get("max", 3.4e38))
            if len(node.input) > 1 and node.input[1]:
                v = const_scalar(node.input[1])
                if v is not None:
                    lo = v
            if len(node.input) > 2 and node.input[2]:
                v = const_scalar(node.input[2])
                if v is not None:
                    hi = v
            out_slot = new_out(out_name)
            emit(OP_CLAMP, [slot_of(node.input[0])], out_slot, alpha=lo, beta=hi)
        elif op in ("Flatten", "Reshape", "Squeeze", "Unsqueeze"):
            oshape = shapes.get(out_name)
            if not oshape:
                raise ValueError(f"{op}: output shape unknown (shape inference failed)")
            out_slot = new_out(out_name, dims=len(oshape), shape=list(oshape))
            emit(OP_RESHAPE, [slot_of(node.input[0])], out_slot)
        elif op == "Resize":
            mode = attrs.get("mode", "nearest")
            if mode not in ("nearest", "linear"):
                raise ValueError(f"Resize mode {mode!r} not supported")
            axes = attrs.get("axes")
            oshape = shapes.get(out_name)
            if not oshape or len(oshape) != 4:
                raise ValueError("Resize: output shape unknown (shape inference failed)")
            if axes is not None and list(axes) not in ([2, 3], [1, 2, 3], [-2, -1]):
                raise ValueError(f"Resize axes {list(axes)} not supported (only spatial)")
            out_slot = new_out(out_name)
            emit(OP_RESIZE, [slot_of(node.input[0])], out_slot,
                 kernel_h=int(oshape[2]), kernel_w=int(oshape[3]),
                 upscale=1 if mode == "linear" else 0)
        elif op == "Transpose":
            perm = attrs.get("perm")
            if not perm or len(perm) != 4:
                raise ValueError("Transpose: only 4D perm supported")
            packed = 0
            for k, pv in enumerate(perm):
                packed |= (int(pv) & 3) << (2 * k)
            out_slot = new_out(out_name)
            emit(OP_TRANSPOSE, [slot_of(node.input[0])], out_slot, upscale=packed)
        elif op == "Gemm":
            if float(attrs.get("alpha", 1.0)) != 1.0 or float(attrs.get("beta", 1.0)) != 1.0:
                raise ValueError("Gemm alpha/beta != 1 not supported")
            if int(attrs.get("transA", 0)) != 0:
                raise ValueError("Gemm transA=1 not supported")
            x = slot_of(node.input[0])
            wname = node.input[1]
            warr = const_array(wname)
            # LeCNN LINEAR/CONV1x1 store weight as [M,K] (out,in).
            # Gemm transB=0: B is [K,M] -> transpose. transB=1: B is [M,K] -> as-is.
            if int(attrs.get("transB", 0)) == 0:
                warr = warr.T.copy()
            b = slot_of(node.input[2]) if len(node.input) > 2 and node.input[2] else NONE
            in_shape = shapes.get(node.input[0], [])
            out_slot = new_out(out_name)
            if len(in_shape) == 4:
                # 4D Gemm (Linear over channels) -> 1x1 conv
                wflat = warr.reshape(warr.shape[0], warr.shape[1], 1, 1).astype(np.float32)
                wslot = add_slot(None, LECNN_F32, 4, WEIGHT, list(wflat.shape), array=wflat)
                if b == NONE:
                    b = zero_bias(wflat.shape[0])
                emit(OP_CONV2D, [x], out_slot, weight=wslot, bias=b, stride=(1, 1), pad=(0, 0))
            else:
                wslot = add_slot(None, LECNN_F32, 4, WEIGHT,
                                 [warr.shape[0], warr.shape[1], 1, 1], array=warr.astype(np.float32))
                emit(OP_LINEAR, [x], out_slot, weight=wslot, bias=b)
        elif op == "MatMul":
            warr = const_array(node.input[1])
            x = slot_of(node.input[0])
            in_shape = shapes.get(node.input[0], [])
            b = NONE
            # fuse a following Add(bias) if present
            if i < len(onnx_nodes):
                nxt = onnx_nodes[i]
                if nxt.op_type == "Add" and len(nxt.input) == 2:
                    bn = nxt.input[1] if nxt.input[0] == out_name else (nxt.input[0] if nxt.input[1] == out_name else None)
                    if bn is not None and bn in name_to_slot and bn in slot_arrays:
                        barr = slot_arrays[name_to_slot[bn]]
                        if barr.ndim == 1:
                            b = name_to_slot[bn]
                            out_name = nxt.output[0]
                            i += 1
            out_slot = new_out(out_name)
            if len(in_shape) == 4:
                if warr.ndim != 2:
                    raise ValueError("MatMul with batched weights not supported")
                wflat = warr.T.reshape(warr.shape[1], warr.shape[0], 1, 1).astype(np.float32)  # [K,M] -> [M,K,1,1]
                wslot = add_slot(None, LECNN_F32, 4, WEIGHT, list(wflat.shape), array=wflat)
                if b == NONE:
                    b = zero_bias(wflat.shape[0])
                emit(OP_CONV2D, [x], out_slot, weight=wslot, bias=b, stride=(1, 1), pad=(0, 0))
            else:
                if warr.ndim != 2:
                    raise ValueError("MatMul with non-2D weights not supported (2D case only)")
                wslot = add_slot(None, LECNN_F32, 4, WEIGHT,
                                 [warr.shape[1], warr.shape[0], 1, 1], array=warr.T.astype(np.float32))  # [K,M] -> [M,K]
                emit(OP_LINEAR, [x], out_slot, weight=wslot, bias=b)
        else:
            raise ValueError(f"unsupported op {op!r}")

    out_name = graph.output[0].name
    output_slot = name_to_slot[out_name]

    with open(out_path, "wb") as f:
        f.write(b"LECN")
        f.write(struct.pack("<5I", 5, len(slots), len(nodes), input_slot, output_slot))
        for si, s in enumerate(slots):
            shape = (list(s["shape"]) + [1, 1, 1, 1])[:4]
            f.write(struct.pack("<3I", s["dtype"], s["dims"], s["flags"]))
            f.write(struct.pack("<4q", *shape))
            arr = slot_arrays.get(si)
            payload = arr.tobytes(order="C") if (arr is not None and (s["flags"] & WEIGHT)) else b""
            f.write(struct.pack("<Q", len(payload)))
            f.write(payload)
            f.write(struct.pack("<I", 0))  # no per-channel scales in converted FP32 models
        for n in nodes:
            f.write(node_bytes(n))
    print(f"wrote {out_path}: {len(slots)} slots, {len(nodes)} nodes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    convert(sys.argv[1], sys.argv[2])

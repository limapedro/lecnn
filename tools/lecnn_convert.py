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
import os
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
OP_SLICE_CH = 26
OP_CHANNEL_SHUFFLE = 27
OP_SOFTPLUS = 28
OP_LAYERNORM_CH = 29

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


LECNN_I8 = 2
LECNN_I4 = 4


def convert(onnx_path, out_path, quant=None):
    """quant: optional {'weights': {onnx_init_name: 'i8'|'i4'}, 'acts': {onnx_tensor_name: scale}}
    Weight quantization is applied at write time (after BN folding)."""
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

    # Constant folding for size/bound tensors (Slice starts/ends, etc.):
    # evaluate initializer/Constant/arithmetic chains in graph order.
    const_vals = {}
    for init in graph.initializer:
        const_vals[init.name] = numpy_helper.to_array(init)
    for node in graph.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    const_vals[node.output[0]] = numpy_helper.to_array(a.t)
        elif node.op_type in ("Add", "Sub", "Mul", "Div") and len(node.input) == 2 \
                and node.input[0] in const_vals and node.input[1] in const_vals:
            x, y = const_vals[node.input[0]], const_vals[node.input[1]]
            const_vals[node.output[0]] = {"Add": x + y, "Sub": x - y, "Mul": x * y, "Div": x / y}[node.op_type]
        elif node.op_type == "Cast" and node.input and node.input[0] in const_vals:
            for a in node.attribute:
                if a.name == "to":
                    const_vals[node.output[0]] = const_vals[node.input[0]].astype(
                        {1: np.float32, 6: np.int32, 7: np.int64, 3: np.uint8}.get(a.i, np.float32))
        elif node.op_type == "Shape" and node.input and node.input[0] in shapes:
            const_vals[node.output[0]] = np.asarray(shapes[node.input[0]], dtype=np.int64)
        elif node.op_type == "Gather" and len(node.input) == 2 and node.input[0] in const_vals and node.input[1] in const_vals:
            gattrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            const_vals[node.output[0]] = np.take(const_vals[node.input[0]],
                                                 np.asarray(const_vals[node.input[1]]).reshape(-1).astype(np.int64),
                                                 axis=int(gattrs.get("axis", 0)))
        elif node.op_type == "Slice" and len(node.input) >= 3 and all(nm in const_vals for nm in node.input[:5] if nm):
            data = np.asarray(const_vals[node.input[0]])
            starts = [int(v) for v in np.asarray(const_vals[node.input[1]]).reshape(-1).tolist()]
            ends = [int(v) for v in np.asarray(const_vals[node.input[2]]).reshape(-1).tolist()]
            axes = [int(v) for v in np.asarray(const_vals[node.input[3]]).reshape(-1).tolist()] if len(node.input) > 3 and node.input[3] in const_vals else list(range(data.ndim))
            steps = [int(v) for v in np.asarray(const_vals[node.input[4]]).reshape(-1).tolist()] if len(node.input) > 4 and node.input[4] in const_vals else [1] * len(axes)
            sl = [slice(None)] * data.ndim
            for ax, st_, en_, sp_ in zip(axes, starts, ends, steps):
                ax = ax if ax >= 0 else data.ndim + ax
                sl[ax] = slice(st_, en_, sp_)
            const_vals[node.output[0]] = data[tuple(sl)]
        elif node.op_type == "Concat" and node.input and all(nm in const_vals for nm in node.input if nm):
            cattrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            const_vals[node.output[0]] = np.concatenate(
                [np.asarray(const_vals[nm]) for nm in node.input if nm], axis=int(cattrs.get("axis", 0)))

    slots = []   # dicts: dtype, dims, flags, shape, array(np|None)
    name_to_slot = {}
    slot_arrays = {}  # slot idx -> np array (for weight folding)
    ignored = set()   # names of dummy (shape-plumbing) slots

    def add_slot(name, dtype, dims, flags, shape, array=None, scales=None):
        idx = len(slots)
        slots.append(dict(dtype=dtype, dims=dims, flags=flags,
                          shape=list(shape), array=array, scales=list(scales or [])))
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
    # fanout of every tensor name (for safe in-place slot reuse / epilogue folding)
    uses = {}
    for _n in graph.node:
        for _nm in _n.input:
            if _nm:
                uses[_nm] = uses.get(_nm, 0) + 1
    relu_alias = {}     # relu output name -> conv output slot (folded into conv epilogue)
    nhwc_mode = False   # inside a Transpose(0,2,3,1)..Transpose(0,3,1,2) LN/MLP region:
                        # tensors are NHWC in ONNX but stay NCHW in LeCNN (LN_CH + 1x1 convs
                        # are layout-equivariant), so the closing transpose is an alias.

    def emit(op, inputs, output_slot, **kw):
        nd = dict(op=op, inputs=list(inputs), weight=kw.pop("weight", NONE),
                  bias=kw.pop("bias", NONE), output=output_slot)
        nd.update(kw)
        nodes.append(nd)
        return nd

    quant_w = (quant or {}).get("weights", {})
    quant_a = (quant or {}).get("acts", {})
    quant_w_slots = {}  # slot idx -> 'i8'|'i4' (applied at write time, after BN folding)

    def new_out(name, dims=4, shape=(1, 1, 1, 1)):
        if name and name in quant_a:
            return add_slot(name, LECNN_I8, dims, 0, list(shape), scales=[float(quant_a[name])])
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
        if os.environ.get("LECNN_CONVERT_DEBUG"):
            print(f"[{i - 1}] {op} {list(node.input)} -> {list(node.output)}")

        if op == "Identity":
            name_to_slot[out_name] = slot_of(node.input[0])
            continue

        if op in ("Shape", "Gather", "ConstantOfShape", "Expand"):
            # Size-computation plumbing (dynamic resize/reshape sizes). LeCNN
            # uses statically inferred shapes instead (Resize/Reshape nodes read
            # shapes from ONNX shape inference), so register dummy slots only.
            # If such a value ever feeds real compute, checksums will catch it.
            for nm in node.output:
                if nm:
                    add_slot(nm, LECNN_F32, 4, 0, [1, 1, 1, 1])
                    ignored.add(nm)
            continue

        if op == "Split":
            if node.input[0] in ignored:
                for nm in node.output:
                    if nm:
                        add_slot(nm, LECNN_F32, 4, 0, [1, 1, 1, 1])
                        ignored.add(nm)
                continue
            if int(attrs.get("axis", 0)) == 0:
                # exporter artifact: splitting the batch dim into one chunk = identity
                sizes0 = attrs.get("split")
                if sizes0 is None and len(node.input) > 1 and node.input[1] in const_vals:
                    sizes0 = [int(v) for v in np.asarray(const_vals[node.input[1]]).reshape(-1).tolist()]
                if sizes0 and len(sizes0) == 1 and len(node.output) == 1:
                    name_to_slot[node.output[0]] = slot_of(node.input[0])
                    continue
                raise ValueError("Split: only single-chunk axis-0 supported")
            if int(attrs.get("axis", 0)) != 1:
                raise ValueError("Split: only channel axis supported")
            in_shape = shapes.get(node.input[0])
            sizes = attrs.get("split")
            if sizes is None:
                sizes = []
                for nm in node.output:
                    s = shapes.get(nm)
                    sizes.append(int(s[1]) if s and len(s) > 1 else None)
            if any(s is None for s in sizes):
                raise ValueError("Split: output channel sizes unknown")
            start = 0
            for nm, sz in zip(node.output, sizes):
                os_ = new_out(nm)
                emit(OP_SLICE_CH, [slot_of(node.input[0])], os_,
                     kernel_h=int(start), kernel_w=int(start + int(sz)))
                start += int(sz)
            continue

        if op == "Slice":
            if node.input[0] in ignored:
                for nm in node.output:
                    if nm:
                        add_slot(nm, LECNN_F32, 4, 0, [1, 1, 1, 1])
                        ignored.add(nm)
                continue
            # channel-only slice: axes==[1], steps all 1
            def const_ints(nm):
                if nm in const_vals:
                    return [int(round(float(v))) for v in np.asarray(const_vals[nm]).reshape(-1).tolist()]
                return [int(round(float(v))) for v in const_array(nm).reshape(-1).tolist()]
            starts = const_ints(node.input[1])
            ends = const_ints(node.input[2])
            axes = const_ints(node.input[3]) if len(node.input) > 3 and node.input[3] else [0, 1]
            steps = const_ints(node.input[4]) if len(node.input) > 4 and node.input[4] else [1] * len(axes)
            axes = [a if a >= 0 else 4 + a for a in axes]
            if axes != [1] or steps != [1] or len(starts) != 1:
                raise ValueError(f"Slice axes={axes} steps={steps} not supported (channel-only)")
            in_shape = shapes.get(node.input[0], [1, 0, 1, 1])
            c0 = starts[0]
            c1 = min(ends[0], int(in_shape[1])) if in_shape[1] else ends[0]
            if c0 < 0:
                c0 = int(in_shape[1]) + c0
            out_slot = new_out(out_name)
            emit(OP_SLICE_CH, [slot_of(node.input[0])], out_slot, kernel_h=int(c0), kernel_w=int(c1))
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

        # Any other op whose PRIMARY data input is shape-plumbing (ignored) is
        # plumbing too. (Auxiliary inputs like Resize sizes are ignored by
        # design and must not trigger this.)
        if node.input and node.input[0] in ignored:
            for nm in node.output:
                if nm:
                    add_slot(nm, LECNN_F32, 4, 0, [1, 1, 1, 1])
                    ignored.add(nm)
            continue

        if op == "ConvTranspose":
            # k == stride case (decoder upsampling): ConvTranspose == 1x1 conv
            # channel expansion + PixelShuffle, with per-channel bias affine after.
            strides = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            kshape = attrs.get("kernel_shape")
            warr = const_array(node.input[1])  # [Cin, Cout/groups, kh, kw]
            if list(pads) != [0, 0, 0, 0] or not kshape or kshape[0] != kshape[1] \
                    or int(strides[0]) != int(kshape[0]) or int(strides[1]) != int(kshape[1]) \
                    or int(attrs.get("group", 1)) != 1:
                raise ValueError(f"ConvTranspose pads={pads} kernel={kshape} strides={strides} not supported (only k=stride, pad=0)")
            s = int(kshape[0])
            cin, cout = int(warr.shape[0]), int(warr.shape[1])
            # weight'[c_out*s*s + ky*s + kx, c_in] = W[c_in, c_out, ky, kx]
            wflat = warr.transpose(1, 2, 3, 0).reshape(cout * s * s, cin, 1, 1).astype(np.float32)
            wslot = add_slot(None, LECNN_F32, 4, WEIGHT, list(wflat.shape), array=wflat)
            x = slot_of(node.input[0])
            zb = zero_bias(cout * s * s)
            mid = new_out(out_name + "#ct_expand")
            emit(OP_CONV2D, [x], mid, weight=wslot, bias=zb, stride=(1, 1), pad=(0, 0))
            if len(node.input) > 2 and node.input[2]:
                barr = const_array(node.input[2])
                ones = np.ones((cout,), dtype=np.float32)
                ws = add_slot(None, LECNN_F32, 4, WEIGHT, [cout, 1, 1, 1], array=ones)
                wb = add_slot(None, LECNN_F32, 4, WEIGHT, [cout, 1, 1, 1], array=barr.astype(np.float32))
                ps_out = new_out(out_name + "#ct_ps")
                emit(OP_PIXELSHUFFLE, [mid], ps_out, upscale=s)
                out_slot = new_out(out_name)
                emit(OP_CHANNEL_AFFINE, [ps_out], out_slot, weight=ws, bias=wb)
            else:
                out_slot = new_out(out_name)
                emit(OP_PIXELSHUFFLE, [mid], out_slot, upscale=s)
        elif op == "Conv":
            dil = attrs.get("dilations", [1, 1])
            strides = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            if pads[0] != pads[2] or pads[1] != pads[3]:
                raise ValueError("asymmetric padding not supported")
            x = slot_of(node.input[0])
            w = slot_of(node.input[1])
            if node.input[1] in quant_w:
                quant_w_slots[w] = quant_w[node.input[1]]
            cout = int(slot_arrays[w].shape[0])
            if len(node.input) > 2 and node.input[2]:
                b = slot_of(node.input[2])
            else:
                b = zero_bias(cout)  # LeCNN conv shaders require a bias buffer
            out_slot = new_out(out_name)
            nd = emit(OP_CONV2D, [x], out_slot, weight=w, bias=b,
                      stride=(int(strides[0]), int(strides[1])),
                      pad=(int(pads[0]), int(pads[1])),
                      kernel_h=int(dil[0]), kernel_w=int(dil[1]),  # CONV2D: kernel_* = dilation
                      groups=int(attrs.get("group", 1)))
            conv_map[out_slot] = dict(w=w, b=b, node=nd, cout=cout)
            # Fold a following single-use Relu into the conv epilogue (relu flag).
            if uses.get(out_name, 0) == 1 and i < len(onnx_nodes):
                nxt = onnx_nodes[i]
                if nxt.op_type == "Relu" and list(nxt.input) == [out_name]:
                    nd["relu"] = 1
                    relu_alias[nxt.output[0]] = out_slot
                    conv_map.pop(out_slot, None)  # BN after a folded relu must not fold into conv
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
        elif op in ("Relu", "LeakyRelu", "Sigmoid", "Tanh", "HardSwish", "Erf", "Softplus",
                    "GlobalAveragePool"):
            lut = {"Relu": OP_RELU, "LeakyRelu": OP_LEAKY_RELU, "Sigmoid": OP_SIGMOID,
                   "Tanh": OP_TANH, "HardSwish": OP_HARDSWISH, "Erf": OP_ERF,
                   "Softplus": OP_SOFTPLUS,
                   "GlobalAveragePool": OP_GLOBAL_AVGPOOL}
            if op == "Relu" and out_name in relu_alias:
                name_to_slot[out_name] = relu_alias[out_name]
                continue
            # In-place slot reuse for single-use elementwise activations:
            # output slot == input slot (executor runs these in-place), saving
            # an allocation and a buffer round-trip per activation.
            if op in ("Relu", "LeakyRelu", "Sigmoid", "Tanh", "HardSwish", "Erf", "Softplus") \
                    and uses.get(node.input[0], 0) == 1 \
                    and not (slots[slot_of(node.input[0])]["flags"] & WEIGHT):
                ins = slot_of(node.input[0])
                conv_map.pop(ins, None)
                emit(lut[op], [ins], ins, **({"alpha": float(attrs.get("alpha", 0.01))} if op == "LeakyRelu" else {}))
                name_to_slot[out_name] = ins
                continue
            out_slot = new_out(out_name)
            kw = {}
            if op == "LeakyRelu":
                kw["alpha"] = float(attrs.get("alpha", 0.01))
            emit(lut[op], [slot_of(node.input[0])], out_slot, **kw)
        elif op in ("MaxPool", "AveragePool"):
            if list(attrs.get("dilations", [1, 1])) != [1, 1]:
                raise ValueError("dilated pooling not supported")
            kh, kw_ = [int(v) for v in attrs["kernel_shape"]]
            strides = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            if pads[0] != pads[2] or pads[1] != pads[3]:
                raise ValueError("asymmetric padding not supported")
            out_slot = new_out(out_name)
            # groups field for pools: bit0=ceil_mode, bit1=count_include_pad
            gflags = int(attrs.get("ceil_mode", 0)) | (int(attrs.get("count_include_pad", 0)) << 1)
            emit(OP_MAXPOOL2D if op == "MaxPool" else OP_AVGPOOL2D,
                 [slot_of(node.input[0])], out_slot,
                 stride=(int(strides[0]), int(strides[1])),
                 pad=(int(pads[0]), int(pads[1])),
                 kernel_h=kh, kernel_w=kw_,
                 groups=gflags)
        elif op == "HardSigmoid":
            # y = clamp(alpha*x + beta, 0, 1); decomposed into Mul/Add/Clamp
            # over broadcast scalar constants (executor broadcast binary ops).
            alpha = float(attrs.get("alpha", 0.2))
            beta = float(attrs.get("beta", 0.5))
            x = slot_of(node.input[0])
            def scalar_slot(v):
                return add_slot(None, LECNN_F32, 4, WEIGHT, [1, 1, 1, 1],
                                array=np.array([v], dtype=np.float32))
            t1 = new_out(out_name + "#hs_mul")
            emit(OP_MUL, [x, scalar_slot(alpha)], t1)
            t2 = new_out(out_name + "#hs_add")
            emit(OP_ADD, [t1, scalar_slot(beta)], t2)
            out_slot = new_out(out_name)
            emit(OP_CLAMP, [t2], out_slot, alpha=0.0, beta=1.0)
        elif op == "ReduceMean":
            axes = [int(a) for a in attrs.get("axes", [])]
            if not axes and len(node.input) > 1 and node.input[1]:
                try:
                    axes = [int(v) for v in const_array(node.input[1]).reshape(-1).tolist()]
                except Exception:
                    axes = []
            in_shape = shapes.get(node.input[0], [1, 1, 1, 1])
            axes = sorted(a if a >= 0 else len(in_shape) + a for a in axes)
            if axes == [2, 3]:
                if int(attrs.get("keepdims", 1)) == 1:
                    out_slot = new_out(out_name)
                    emit(OP_GLOBAL_AVGPOOL, [slot_of(node.input[0])], out_slot)
                else:
                    gap_slot = new_out(out_name + "#gap")
                    emit(OP_GLOBAL_AVGPOOL, [slot_of(node.input[0])], gap_slot)
                    oshape = shapes.get(out_name)
                    if not oshape:
                        raise ValueError("ReduceMean keepdims=0: output shape unknown")
                    out_slot = new_out(out_name, dims=len(oshape), shape=list(oshape))
                    emit(OP_RESHAPE, [gap_slot], out_slot)
            else:
                raise ValueError(f"ReduceMean axes={axes} not supported (only [2,3])")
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
            if any(nm in ignored for nm in node.input if nm):
                add_slot(out_name, LECNN_F32, 4, 0, [1, 1, 1, 1])
                ignored.add(out_name)
                continue
            if all(nm in const_vals for nm in node.input if nm):
                x, y = const_vals[node.input[0]], const_vals[node.input[1]]
                const_vals[out_name] = {"Add": x + y, "Sub": x - y, "Mul": x * y, "Div": x / y}[op]
                add_slot(out_name, LECNN_F32, 4, 0, [1, 1, 1, 1])
                ignored.add(out_name)
                continue
            lut = {"Add": OP_ADD, "Sub": OP_SUB, "Mul": OP_MUL, "Div": OP_DIV}
            a, b = slot_of(node.input[0]), slot_of(node.input[1])
            # scalar broadcast constants: materialize as full-shape const slot via reshape target shape
            oshape = shapes.get(out_name)
            if nhwc_mode and oshape and len(oshape) == 4:
                oshape = [oshape[0], oshape[3], oshape[1], oshape[2]]  # ONNX NHWC -> LeCNN NCHW
            for which, nm in ((0, node.input[0]), (1, node.input[1])):
                sidx = a if which == 0 else b
                arr = slot_arrays.get(sidx)
                bshape = shapes.get(nm) or (list(arr.shape) if arr is not None else None)
                if nhwc_mode and arr is not None and arr.ndim == 1:
                    arr = arr.reshape(1, -1, 1, 1)  # per-channel scale in NHWC -> [1,C,1,1]
                    bshape = [1, int(arr.shape[1]), 1, 1]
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
            if any(nm in ignored for nm in node.input):
                for nm in node.output:
                    add_slot(nm, LECNN_F32, 4, 0, [1, 1, 1, 1])
                    ignored.add(nm)
                continue
            if all(nm in const_vals for nm in node.input):
                cax = int(attrs.get("axis", 0))
                const_vals[out_name] = np.concatenate(
                    [np.asarray(const_vals[nm]) for nm in node.input], axis=cax)
                add_slot(out_name, LECNN_F32, 4, 0, [1, 1, 1, 1])
                ignored.add(out_name)
                continue
            caxis = int(attrs.get("axis", 1))
            in0_shape = shapes.get(node.input[0], [1, 1, 1, 1])
            if caxis < 0:
                caxis += len(in0_shape)
            if caxis != 1:
                raise ValueError(f"only channel-axis (axis=1) Concat supported, got {attrs.get('axis')}")
            if len(node.input) == 1:
                name_to_slot[out_name] = slot_of(node.input[0])
                continue
            acc = slot_of(node.input[0])
            # INT8 propagation: if every input is I8 with the same scale, outputs stay I8.
            in_slots = [slot_of(nm) for nm in node.input]
            cat_scale = None
            if all(slots[s]["dtype"] == LECNN_I8 for s in in_slots):
                sc0 = slots[in_slots[0]]["scales"]
                if sc0 and all(slots[s]["scales"][:1] == sc0[:1] for s in in_slots):
                    cat_scale = float(sc0[0])
            for j, nm in enumerate(node.input[1:]):
                last = j == len(node.input) - 2
                if cat_scale is not None:
                    s = add_slot(out_name if last else None, LECNN_I8, 4, 0, [1, 1, 1, 1], scales=[cat_scale])
                else:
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
            # Channel-shuffle pattern: Reshape -> Transpose(0,2,1,3,4) -> Reshape
            # (5D intermediate cannot be represented in LeCNN's 4D slots).
            if op == "Reshape" and i < len(onnx_nodes):
                tnode = onnx_nodes[i]
                j = i + 1
                while j < len(onnx_nodes) and onnx_nodes[j].op_type == "Constant":
                    j += 1  # shape constants between Transpose and Reshape
                rnode = onnx_nodes[j] if j < len(onnx_nodes) else None
                tattrs = {a.name: onnx.helper.get_attribute_value(a) for a in tnode.attribute}
                tperm = [int(v) for v in tattrs.get("perm", [])]
                if tnode.op_type == "Transpose" and tperm == [0, 2, 1, 3, 4] and rnode is not None and rnode.op_type == "Reshape":
                    mid_shape = shapes.get(tnode.input[0], [])
                    if len(mid_shape) == 5:
                        groups = int(mid_shape[1])
                        final_name = rnode.output[0]
                        out_slot = new_out(final_name)
                        emit(OP_CHANNEL_SHUFFLE, [slot_of(node.input[0])], out_slot, upscale=groups)
                        i = j + 1
                        continue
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
            if (not oshape or len(oshape) != 4) and len(node.input) > 3 and node.input[3] in const_vals:
                sizes = [int(v) for v in np.asarray(const_vals[node.input[3]]).reshape(-1).tolist()]
                in_shape = shapes.get(node.input[0], [1, 1, 1, 1])
                if len(sizes) == 4:
                    oshape = sizes
                elif len(sizes) == 2 and len(in_shape) == 4:
                    oshape = [in_shape[0], in_shape[1], sizes[0], sizes[1]]
            if not oshape or len(oshape) != 4:
                raise ValueError("Resize: output shape unknown (shape inference failed)")
            if axes is not None and list(axes) not in ([2, 3], [1, 2, 3], [-2, -1]):
                raise ValueError(f"Resize axes {list(axes)} not supported (only spatial)")
            out_slot = new_out(out_name)
            emit(OP_RESIZE, [slot_of(node.input[0])], out_slot,
                 kernel_h=int(oshape[2]), kernel_w=int(oshape[3]),
                 upscale=1 if mode == "linear" else 0)
        elif op == "LayerNormalization":
            # Direct NCHW channel LN (axis=1) only; the NHWC pattern is handled in Transpose below.
            if int(attrs.get("axis", -1)) != 1:
                raise ValueError(f"LayerNormalization axis={attrs.get('axis')} not supported directly (NHWC pattern handled via Transpose)")
            gamma = slot_of(node.input[1])
            beta = slot_of(node.input[2]) if len(node.input) > 2 and node.input[2] else NONE
            out_slot = new_out(out_name)
            emit(OP_LAYERNORM_CH, [slot_of(node.input[0])], out_slot, weight=gamma, bias=beta,
                 alpha=float(attrs.get("epsilon", 1e-5)))
        elif op == "Transpose":
            perm = attrs.get("perm")
            if not perm or len(perm) != 4:
                raise ValueError("Transpose: only 4D perm supported")
            # Close of an NHWC region: identity in LeCNN's virtual-NCHW handling.
            if list(perm) == [0, 3, 1, 2] and nhwc_mode:
                name_to_slot[out_name] = slot_of(node.input[0])
                nhwc_mode = False
                continue
            # ConvNeXt pattern start: Transpose(0,2,3,1) -> LayerNormalization(axis=-1) -> [MLP] -> Transpose(0,3,1,2)
            if list(perm) == [0, 2, 3, 1] and i < len(onnx_nodes) and onnx_nodes[i].op_type == "LayerNormalization":
                ln = onnx_nodes[i]
                lnattrs = {a.name: onnx.helper.get_attribute_value(a) for a in ln.attribute}
                if int(lnattrs.get("axis", -1)) in (-1, 3):
                    gamma = slot_of(ln.input[1])
                    beta = slot_of(ln.input[2]) if len(ln.input) > 2 and ln.input[2] else NONE
                    i += 1
                    out_slot = new_out(ln.output[0])
                    emit(OP_LAYERNORM_CH, [slot_of(node.input[0])], out_slot, weight=gamma, bias=beta,
                         alpha=float(lnattrs.get("epsilon", 1e-5)))
                    nhwc_mode = True
                    continue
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
            arr = slot_arrays.get(si)
            dtype = s["dtype"]
            scales = list(s.get("scales") or [])
            payload = arr.tobytes(order="C") if (arr is not None and (s["flags"] & WEIGHT)) else b""
            if si in quant_w_slots and arr is not None:
                mode = quant_w_slots[si]
                cout = int(arr.shape[0])
                flat = arr.reshape(cout, -1)
                mx = np.maximum(np.abs(flat).max(axis=1), 1e-12)
                if mode == "i8":
                    sc = (mx / 127.0).astype(np.float32)
                    q = np.clip(np.rint(flat / sc[:, None]), -128, 127).astype(np.int8)
                    payload = q.tobytes(order="C")
                    dtype = LECNN_I8
                    scales = [float(v) for v in sc]
                else:  # i4: scale=max/7, pack 2 per byte (even index = low nibble)
                    sc = (mx / 7.0).astype(np.float32)
                    q = np.clip(np.rint(flat / sc[:, None]), -8, 7).astype(np.int64)
                    scales = [float(v) for v in sc]
                    nib = (q & 0xF).reshape(-1)
                    if nib.size % 2:
                        nib = np.concatenate([nib, np.zeros(1, dtype=np.int64)])
                    payload = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes()
                    dtype = LECNN_I4
            f.write(struct.pack("<3I", dtype, s["dims"], s["flags"]))
            f.write(struct.pack("<4q", *shape))
            f.write(struct.pack("<Q", len(payload)))
            f.write(payload)
            f.write(struct.pack("<I", len(scales)))
            if scales:
                f.write(struct.pack("<%df" % len(scales), *[float(v) for v in scales]))
        for n in nodes:
            f.write(node_bytes(n))
    print(f"wrote {out_path}: {len(slots)} slots, {len(nodes)} nodes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    convert(sys.argv[1], sys.argv[2])

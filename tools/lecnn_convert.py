"""Convert an ONNX model (supported op subset) to LeCNN .lecnn format v4.

Supported ops: Conv (stride 1/any, dilation 1), Relu, LeakyRelu, PixelShuffle
(mode='pixelshuffle'), Add, Clip. Anything else is an error (by design: the
subset is what LeCNN kernels implement).

Usage: python tools/lecnn_convert.py model.onnx model.lecnn

The binary layout mirrors src/core/model.c exactly (see docs/FORMAT.md):
header, slots (dtype/dims/flags/shape/payload/scales), nodes (raw
lecnn_node struct: 13 int32 + 2 float32 + 2 int32 = 68 bytes, no padding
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
OP_CLAMP = 6
OP_CONCAT = 7


def node_bytes(op, inputs, weight, bias, output, stride=(1, 1), pad=(0, 0),
               groups=1, relu=0, alpha=0.0, beta=0.0, upscale=0, axis=0):
    def s32(v):
        return v - 2**32 if v > 0x7FFFFFFF else v
    weight, bias = s32(weight), s32(bias)
    ins = [s32(v) for v in (list(inputs) + [0xFFFFFFFF] * (2 - len(inputs)))]
    return struct.pack(
        "<13i2f2i",
        op, len(inputs), ins[0], ins[1], weight, bias, output,
        stride[0], stride[1], pad[0], pad[1], groups, relu,
        alpha, beta, upscale, axis,
    )


def convert(onnx_path, out_path):
    model = onnx.load(onnx_path)
    graph = model.graph

    slots = []          # dicts: dtype, dims, flags, shape, payload(bytes), scales
    name_to_slot = {}

    def add_slot(name, dtype, dims, flags, shape, payload=b"", scales=None):
        idx = len(slots)
        slots.append(dict(dtype=dtype, dims=dims, flags=flags, shape=list(shape),
                          payload=payload, scales=scales or []))
        if name:
            name_to_slot[name] = idx
        return idx

    # graph input (first non-initializer input)
    init_names = {i.name for i in graph.initializer}
    input_slot = None
    for gi in graph.input:
        if gi.name in init_names:
            continue
        shape = [d.dim_value for d in gi.type.tensor_type.shape.dim]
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
        add_slot(init.name, LECNN_F32, len(shape), WEIGHT, shape,
                 payload=arr.tobytes(order="C"))

    nodes = []
    for node in graph.node:
        attrs = {}
        for a in node.attribute:
            v = onnx.helper.get_attribute_value(a)
            attrs[a.name] = v.decode() if isinstance(v, bytes) else v
        op = node.op_type
        out_name = node.output[0]
        out_slot = add_slot(out_name, LECNN_F32, 4, 0, [1, 1, 1, 1])

        def slot_of(name):
            if name not in name_to_slot:
                raise ValueError(f"unknown tensor {name!r} for op {op}")
            return name_to_slot[name]

        if op == "Conv":
            dil = attrs.get("dilations", [1, 1])
            if list(dil) != [1, 1]:
                raise ValueError("dilated conv not supported")
            strides = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            # ONNX pads are [x1_begin, x2_begin, x1_end, x2_end]
            if pads[0] != pads[2] or pads[1] != pads[3]:
                raise ValueError("asymmetric padding not supported")
            x = slot_of(node.input[0])
            w = slot_of(node.input[1])
            b = slot_of(node.input[2]) if len(node.input) > 2 and node.input[2] else 0xFFFFFFFF
            nodes.append(node_bytes(
                OP_CONV2D, [x], w, b, out_slot,
                stride=(int(strides[0]), int(strides[1])),
                pad=(int(pads[0]), int(pads[1])),
                groups=int(attrs.get("group", 1))))
        elif op == "Relu":
            nodes.append(node_bytes(OP_RELU, [slot_of(node.input[0])],
                                    0xFFFFFFFF, 0xFFFFFFFF, out_slot))
        elif op == "LeakyRelu":
            nodes.append(node_bytes(OP_LEAKY_RELU, [slot_of(node.input[0])],
                                    0xFFFFFFFF, 0xFFFFFFFF, out_slot,
                                    alpha=float(attrs.get("alpha", 0.01))))
        elif op == "PixelShuffle":
            mode = attrs.get("mode", "pixelshuffle")
            if mode != "pixelshuffle":
                raise ValueError(f"PixelShuffle mode {mode!r} not supported (only 'pixelshuffle')")
            nodes.append(node_bytes(OP_PIXELSHUFFLE, [slot_of(node.input[0])],
                                    0xFFFFFFFF, 0xFFFFFFFF, out_slot,
                                    upscale=int(attrs["upscale_factor"])))
        elif op == "DepthToSpace":
            # torch PixelShuffle exports as DepthToSpace(CRD) == our PixelShuffle
            mode = attrs.get("mode", "CRD")
            if mode != "CRD":
                raise ValueError(f"DepthToSpace mode {mode!r} not supported (only 'CRD')")
            nodes.append(node_bytes(OP_PIXELSHUFFLE, [slot_of(node.input[0])],
                                    0xFFFFFFFF, 0xFFFFFFFF, out_slot,
                                    upscale=int(attrs["blocksize"])))
        elif op == "Add":
            nodes.append(node_bytes(OP_ADD, [slot_of(node.input[0]), slot_of(node.input[1])],
                                    0xFFFFFFFF, 0xFFFFFFFF, out_slot))
        elif op == "Concat":
            if int(attrs.get("axis", 1)) != 1:
                raise ValueError("only channel-axis (axis=1) Concat supported")
            # fold n-ary concat into pairwise binary concats (LeCNN concat is binary)
            acc = slot_of(node.input[0])
            # intermediate outputs of folded concats (except the last = out_slot)
            for i, nm in enumerate(node.input[1:]):
                last = i == len(node.input) - 2
                s = out_slot if last else add_slot(None, LECNN_F32, 4, 0, [1, 1, 1, 1])
                nodes.append(node_bytes(OP_CONCAT, [acc, slot_of(nm)],
                                        0xFFFFFFFF, 0xFFFFFFFF, s, axis=1))
                acc = s
        elif op == "Clip":
            lo = float(attrs.get("min", -3.4e38))
            hi = float(attrs.get("max", 3.4e38))
            nodes.append(node_bytes(OP_CLAMP, [slot_of(node.input[0])],
                                    0xFFFFFFFF, 0xFFFFFFFF, out_slot, alpha=lo, beta=hi))
        else:
            raise ValueError(f"unsupported op {op!r}")

    out_name = graph.output[0].name
    output_slot = name_to_slot[out_name]

    with open(out_path, "wb") as f:
        f.write(b"LECN")
        f.write(struct.pack("<5I", 4, len(slots), len(nodes), input_slot, output_slot))
        for s in slots:
            shape = (s["shape"] + [1, 1, 1, 1])[:4]
            f.write(struct.pack("<3I", s["dtype"], s["dims"], s["flags"]))
            f.write(struct.pack("<4q", *shape))
            payload = s["payload"] if (s["flags"] & WEIGHT) else b""
            f.write(struct.pack("<Q", len(payload)))
            f.write(payload)
            scales = s["scales"]
            f.write(struct.pack("<I", len(scales)))
            if scales:
                f.write(struct.pack("<%df" % len(scales), *scales))
        for n in nodes:
            f.write(n)
    print(f"wrote {out_path}: {len(slots)} slots, {len(nodes)} nodes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    convert(sys.argv[1], sys.argv[2])

"""Generate NCNN param/bin for ESPCN (for benchmarks/ncnn_bench.cpp).

Modes:
  correctness: weights copied from the torch ESPCN in verify_onnx.py (seed 7,
               16/8 channels, scale 2) so output can be compared vs torch.
  bench:       random weights, 64/32 channels, scale 4 (LeCNN ESPCN config).

Usage: python benchmarks/ncnn_espcn.py correctness|bench <prefix>
Writes <prefix>.param and <prefix>.bin.
"""
import sys

import numpy as np


def write_espcn(prefix, scale, c1, c2, weights, W=1280, H=720):
    """weights: list of (conv_weight[out,in,kh,kw], bias[out]) for 3 convs."""
    layers = []
    blobs = ["data", "conv1_out", "conv2_out", "conv3_out", "output"]
    bin_parts = []

    layers.append(
        f"Input input 0 1 data 0={W} 1={H} 2=3")
    names = ["conv1", "conv2", "conv3"]
    ins = ["data", "conv1_out", "conv2_out"]
    outs = ["conv1_out", "conv2_out", "conv3_out"]
    for i, (w, b) in enumerate(weights):
        cout, cin, kh, kw = w.shape
        act = " 9=1" if i < 2 else ""
        layers.append(
            f"Convolution {names[i]} 1 1 {ins[i]} {outs[i]} "
            f"0={cout} 1={kw} 11={kh} 3=1 4={kh // 2} 5=1 6={w.size}{act}")
        # NCNN .bin: weights (type 0) carry a 4-byte tag (0 = raw fp32);
        # biases (type 1) are raw floats with NO tag (see src/modelbin.cpp).
        bin_parts.append(b"\x00\x00\x00\x00" + w.astype(np.float32).tobytes(order="C"))
        bin_parts.append(b.astype(np.float32).tobytes(order="C"))
    layers.append(f"PixelShuffle shuffle 1 1 conv3_out output 0={scale}")
    with open(prefix + ".param", "w") as f:
        f.write("7767517\n")
        f.write(f"{len(layers)} {len(blobs)}\n")
        for ln in layers:
            f.write(ln + "\n")
    with open(prefix + ".bin", "wb") as f:
        for part in bin_parts:
            f.write(part)
    print(f"wrote {prefix}.param/.bin: {len(layers)} layers, {len(blobs)} blobs")


def main():
    mode, prefix = sys.argv[1], sys.argv[2]
    if mode == "correctness":
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class ESPCN(nn.Module):
            def __init__(self, scale=2):
                super().__init__()
                self.c1 = nn.Conv2d(3, 16, 5, padding=2)
                self.c2 = nn.Conv2d(16, 8, 3, padding=1)
                self.c3 = nn.Conv2d(8, 3 * scale * scale, 3, padding=1)
                self.ps = nn.PixelShuffle(scale)

            def forward(self, x):
                return self.ps(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))

        torch.manual_seed(7)
        m = ESPCN(2).eval()
        ws = [(m.c1.weight.detach().numpy(), m.c1.bias.detach().numpy()),
              (m.c2.weight.detach().numpy(), m.c2.bias.detach().numpy()),
              (m.c3.weight.detach().numpy(), m.c3.bias.detach().numpy())]
        write_espcn(prefix, 2, 16, 8, ws, W=32, H=32)
    elif mode == "bench":
        rng = np.random.default_rng(12345)
        ws = []
        for cin, cout, k in [(3, 64, 5), (64, 32, 3), (32, 48, 3)]:
            scale = np.sqrt(2.0 / (cin * k * k))
            w = (rng.random((cout, cin, k, k)).astype(np.float32) * 2 - 1) * scale
            ws.append((w, np.zeros(cout, dtype=np.float32)))
        write_espcn(prefix, 4, 64, 32, ws)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()

"""ESRGAN ONNX round-trip: tiny torch ESRGAN (mirrors lecnn_model_build_esrgan
topology, beta folded into last conv) -> ONNX -> lecnn_convert -> espcn_demo
--load on Vulkan -> compare output statistics vs torch.

Run: python benchmarks/verify_onnx_esrgan.py   (from repo root, after building)
"""
import subprocess
import sys
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBlock(nn.Module):
    def __init__(self, C, beta=0.2):
        super().__init__()
        self.c1 = nn.Conv2d(C, C, 3, padding=1)
        self.c2 = nn.Conv2d(2 * C, C, 3, padding=1)
        self.c3 = nn.Conv2d(3 * C, C, 3, padding=1)
        self.c4 = nn.Conv2d(4 * C, C, 3, padding=1)
        self.c5 = nn.Conv2d(5 * C, C, 3, padding=1)
        with torch.no_grad():  # fold beta into conv5 (matches LeCNN builder)
            self.c5.weight.mul_(beta)
            self.c5.bias.mul_(beta)

    def forward(self, x):
        x1 = F.leaky_relu(self.c1(x), 0.2)
        x2 = F.leaky_relu(self.c2(torch.cat([x, x1], 1)), 0.2)
        x3 = F.leaky_relu(self.c3(torch.cat([x, x1, x2], 1)), 0.2)
        x4 = F.leaky_relu(self.c4(torch.cat([x, x1, x2, x3], 1)), 0.2)
        x5 = self.c5(torch.cat([x, x1, x2, x3, x4], 1))
        return x + x5


class ESRGAN(nn.Module):
    def __init__(self, C=8, blocks=1):
        super().__init__()
        self.head = nn.Conv2d(3, C, 3, padding=1)
        self.blocks = nn.Sequential(*[DenseBlock(C) for _ in range(blocks)])
        self.trunk = nn.Conv2d(C, C, 3, padding=1)
        self.up = nn.Conv2d(C, C * 4, 3, padding=1)
        self.tail = nn.Conv2d(C, 3, 3, padding=1)

    def forward(self, x):
        h = self.head(x)
        y = self.blocks(h)
        y = self.trunk(y) + h
        y = F.pixel_shuffle(self.up(y), 2)
        return self.tail(y)


def main():
    torch.manual_seed(11)
    W, H = 32, 32
    model = ESRGAN().eval()
    x = torch.zeros(1, 3, H, W)
    for c in range(3):
        for y in range(H):
            for xx in range(W):
                x[0, c, y, xx] = (xx % 256) / 255.0 * 0.5 + (y % 256) / 255.0 * 0.25 + c * 0.05
    with torch.no_grad():
        y = model(x)
    stats = dict(mean=float(y.mean()), mn=float(y.min()), mx=float(y.max()))
    print("torch:", stats, "shape:", tuple(y.shape))

    torch.onnx.export(model, torch.zeros(1, 3, H, W), "tmp_esrgan.onnx",
                      input_names=["input"], output_names=["output"],
                      opset_version=17, dynamo=False)
    subprocess.run([sys.executable, "tools/lecnn_convert.py", "tmp_esrgan.onnx", "tmp_esrgan.lecnn"], check=True)

    cmd = [r"build\Release\espcn_demo.exe", "--load", "tmp_esrgan.lecnn", "--backend", "vulkan",
           "--width", str(W), "--height", str(H), "--scale", "2", "--iters", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    print(out)
    m = re.search(r"out mean=([-\d.e]+) min=([-\d.e]+) max=([-\d.e]+)", out)
    if not m:
        print("FAIL: could not parse demo output")
        return 1
    got = dict(mean=float(m.group(1)), mn=float(m.group(2)), mx=float(m.group(3)))
    print("lecnn:", got)
    ok = all(abs(got[k] - stats[k]) < 2e-3 for k in stats)
    print("ESRGAN ONNX round-trip:", "PASS" if ok else "FAIL (stats differ >2e-3)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

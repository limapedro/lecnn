"""End-to-end ONNX check: torch ESPCN -> ONNX -> lecnn_convert.py -> .lecnn
-> espcn_demo --load (Vulkan) -> compare output statistics vs torch.

Run: python benchmarks/verify_onnx.py   (from repo root, after building)
"""
import subprocess
import sys
import re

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


def main():
    torch.manual_seed(7)
    W, H, scale = 32, 32, 2
    model = ESPCN(scale).eval()
    # deterministic input matching espcn_demo's gradient pattern (at 32x32)
    x = torch.zeros(1, 3, H, W)
    for c in range(3):
        for y in range(H):
            for xx in range(W):
                x[0, c, y, xx] = (xx % 256) / 255.0 * 0.5 + (y % 256) / 255.0 * 0.25 + c * 0.05
    with torch.no_grad():
        y = model(x)
    stats = dict(mean=float(y.mean()), mn=float(y.min()), mx=float(y.max()))
    print("torch:", stats, "shape:", tuple(y.shape))

    torch.onnx.export(model, torch.zeros(1, 3, H, W), "tmp_espcn.onnx",
                      input_names=["input"], output_names=["output"],
                      opset_version=17, dynamo=False)
    subprocess.run([sys.executable, "tools/lecnn_convert.py", "tmp_espcn.onnx", "tmp_espcn.lecnn"], check=True)

    exe = r"build\Release\espcn_demo.exe"
    cmd = [exe, "--load", "tmp_espcn.lecnn", "--backend", "vulkan",
           "--width", str(W), "--height", str(H), "--scale", str(scale), "--iters", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    print(out)
    m = re.search(r"out mean=([-\d.e]+) min=([-\d.e]+) max=([-\d.e]+)", out)
    if not m:
        print("FAIL: could not parse demo output")
        return 1
    got = dict(mean=float(m.group(1)), mn=float(m.group(2)), mx=float(m.group(3)))
    print("lecnn:", got)
    ok = all(abs(got[k] - stats[k]) < 1e-3 for k in stats)
    print("ONNX round-trip:", "PASS" if ok else "FAIL (stats differ >1e-3)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

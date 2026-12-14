"""LeCNN vs PyTorch-ROCm (same GPU) reference timings.

Run: python benchmarks/compare_pytorch.py
Measures PyTorch times for the workloads lecnn_benchmark / espcn_demo measure,
so LeCNN numbers can be compared like-for-like. LeCNN side: run
  lecnn_benchmark --iters 20
  espcn_demo --backend vulkan --width 1280 --height 720 --scale 4 --iters 3
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

dev = "cuda"  # ROCm presents as cuda API on this machine
print("torch", torch.__version__, "device:", torch.cuda.get_device_name(0))


def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16")]:
    x = torch.randn(1, 64, 128, 128, device=dev, dtype=dtype)
    conv = nn.Conv2d(64, 64, 3, padding=1).to(dev).to(dtype)
    dw = nn.Conv2d(64, 64, 3, padding=1, groups=64).to(dev).to(dtype)
    ms = bench(lambda: F.relu(conv(x)))
    print(f"dense conv 1x64x128x128 3x3+relu {name}: {ms:.3f} ms")
    ms = bench(lambda: F.relu(dw(x)))
    print(f"depthwise conv 1x64x128x128 3x3+relu {name}: {ms:.3f} ms")
    xcl = x.to(memory_format=torch.channels_last)
    convcl = nn.Conv2d(64, 64, 3, padding=1).to(dev).to(dtype).to(memory_format=torch.channels_last)
    ms = bench(lambda: F.relu(convcl(xcl)))
    print(f"dense conv channels_last {name}: {ms:.3f} ms")


class ESPCN(nn.Module):
    def __init__(self, scale=4):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 5, padding=2)
        self.c2 = nn.Conv2d(64, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 3 * scale * scale, 3, padding=1)
        self.ps = nn.PixelShuffle(scale)

    def forward(self, x):
        return self.ps(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))


for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16")]:
    m = ESPCN().to(dev).to(dtype).eval()
    x = torch.randn(1, 3, 720, 1280, device=dev, dtype=dtype)
    with torch.no_grad():
        ms = bench(lambda: m(x), iters=5, warmup=2)
    print(f"ESPCN 1280x720 -> 5120x2880 {name}: {ms:.2f} ms")


class DenseBlock(nn.Module):
    def __init__(self, C, beta=0.2):
        super().__init__()
        self.c1 = nn.Conv2d(C, C, 3, padding=1)
        self.c2 = nn.Conv2d(2 * C, C, 3, padding=1)
        self.c3 = nn.Conv2d(3 * C, C, 3, padding=1)
        self.c4 = nn.Conv2d(4 * C, C, 3, padding=1)
        self.c5 = nn.Conv2d(5 * C, C, 3, padding=1)
        with torch.no_grad():
            self.c5.weight.mul_(beta)
            self.c5.bias.mul_(beta)

    def forward(self, x):
        x1 = F.leaky_relu(self.c1(x), 0.2)
        x2 = F.leaky_relu(self.c2(torch.cat([x, x1], 1)), 0.2)
        x3 = F.leaky_relu(self.c3(torch.cat([x, x1, x2], 1)), 0.2)
        x4 = F.leaky_relu(self.c4(torch.cat([x, x1, x2, x3], 1)), 0.2)
        return x + self.c5(torch.cat([x, x1, x2, x3, x4], 1))


class ESRGAN(nn.Module):
    def __init__(self, C=32, blocks=4):
        super().__init__()
        self.head = nn.Conv2d(3, C, 3, padding=1)
        self.blks = nn.Sequential(*[DenseBlock(C) for _ in range(blocks)])
        self.trunk = nn.Conv2d(C, C, 3, padding=1)
        self.up1 = nn.Conv2d(C, C * 4, 3, padding=1)
        self.up2 = nn.Conv2d(C, C * 4, 3, padding=1)
        self.tail = nn.Conv2d(C, 3, 3, padding=1)

    def forward(self, x):
        h = self.head(x)
        y = self.trunk(self.blks(h)) + h
        y = F.pixel_shuffle(self.up1(y), 2)
        y = F.pixel_shuffle(self.up2(y), 2)
        return self.tail(y)


for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16")]:
    m = ESRGAN().to(dev).to(dtype).eval()
    x = torch.randn(1, 3, 720, 1280, device=dev, dtype=dtype)
    with torch.no_grad():
        ms = bench(lambda: m(x), iters=3, warmup=1)
    print(f"ESRGAN(C32,b4) 1280x720 -> 5120x2880 {name}: {ms:.2f} ms")

"""Training comparison: LeCNN graph trainer vs PyTorch (same ESPCN workload).

Mirrors examples/train_espcn.c: ESPCN 3->32 (5x5), 32->16 (3x3), 16->12 (3x3),
PixelShuffle x2; procedural HR images (gen_hr), LR = nearest downsample,
full-image steps, AdamW lr=0.01 wd=0, L1 loss. LeCNN timing = trainer_step only
(data gen excluded, matching the C example); torch timing = fwd+bwd+step with
data already on device. Loss trajectories are comparable (same math, different
init/rounding), not bit-identical.

Usage: python benchmarks/train_compare.py [--steps 200] [--size 64] [--fp16]
"""
import math
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def gen_hr_np(W, H, seed):
    x = np.arange(W, dtype=np.float32)[None, None, :]
    y = np.arange(H, dtype=np.float32)[None, :, None]
    c = np.arange(3, dtype=np.float32)[:, None, None]
    v = (0.5 + 0.25 * np.sin((x * 3 + seed) * np.float32(0.11))
         + 0.25 * np.cos((y * 2 + c * 17 + seed) * np.float32(0.13))
         + np.where(((x // 8 + y // 8) % 2) == 1, np.float32(0.15), np.float32(-0.15))
         + c * np.float32(0.05))
    return v.astype(np.float32)


class ESPCN(nn.Module):
    def __init__(self, scale=2):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 5, padding=2)
        self.c2 = nn.Conv2d(32, 16, 3, padding=1)
        self.c3 = nn.Conv2d(16, 3 * scale * scale, 3, padding=1)
        self.ps = nn.PixelShuffle(scale)

    def forward(self, x):
        return self.ps(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))


def run_torch(steps, W, H, scale, fp16=False):
    torch.manual_seed(42)
    m = ESPCN(scale).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=0.01, weight_decay=0.0)
    LW, LH = W // scale, H // scale
    losses = []
    times = []
    for step in range(steps):
        hr_np = gen_hr_np(W, H, (step // 50) * 7 + 3)
        lr_np = hr_np[:, ::scale, ::scale].copy()
        hr = torch.tensor(hr_np, device=DEVICE)
        lr = torch.tensor(lr_np, device=DEVICE)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad()
        if fp16:
            with torch.autocast("cuda" if DEVICE == "cuda" else "cpu", dtype=torch.float16,
                                enabled=DEVICE == "cuda"):
                out = m(lr)
                loss = F.l1_loss(out.float(), hr)
        else:
            out = m(lr)
            loss = F.l1_loss(out, hr)
        loss.backward()
        opt.step()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
        losses.append(float(loss.detach().cpu()))
    return losses, times


def run_lecnn(steps, W, H, scale, backend="vulkan", fp16=False):
    exe = os.path.join(ROOT, "build", "Release", "train_espcn.exe")
    env = dict(os.environ)
    env.setdefault("VK_ICD_FILENAMES",
                   r"C:\Windows\System32\DriverStore\FileRepository\amdvlk.inf_amd64_1d6da6c2496b97d2\amd-vulkan64.json")
    args = [exe, "--backend", backend, "--steps", str(steps),
            "--width", str(W // 2), "--height", str(H // 2),
            "--scale", str(scale), "--lr", "0.01"]
    if fp16:
        args.append("--fp16")
    p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=1200)
    out = p.stdout + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"train_espcn failed rc={p.returncode}:\n{out[-800:]}")
    losses = {}
    avg = None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("step"):
            parts = line.split()
            losses[int(parts[1])] = float(parts[2].split("=")[1])
        elif line.startswith("done:"):
            avg = float(line.split()[2])
    return losses, avg, out


def main():
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 200
    size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 128
    fp16 = "--fp16" in sys.argv
    W = H = size
    scale = 2
    print(f"training compare: ESPCN {W//scale}x{H//scale} -> {W}x{H}, steps={steps}, device={DEVICE}, fp16={fp16}")
    t_losses, t_times = run_torch(steps, W, H, scale, fp16=fp16)
    print(f"torch : median {statistics.median(t_times):.2f} ms/step  mean {np.mean(t_times):.2f}  "
          f"loss[0]={t_losses[0]:.5f} loss[-1]={t_losses[-1]:.5f}")
    l_losses, l_avg, _ = run_lecnn(steps, W, H, scale, backend="vulkan", fp16=fp16)
    last = l_losses.get(steps - 1, l_losses.get(max(l_losses) if l_losses else 0, float('nan')))
    print(f"lecnn : avg {l_avg} ms/step (trainer-reported)  loss[0]={l_losses.get(0)} loss[-1]={last}")
    if l_avg:
        print(f"speedup (torch median / lecnn avg): {statistics.median(t_times) / l_avg:.2f}x")
    if not fp16:
        c_losses, c_avg, _ = run_lecnn(steps, W, H, scale, backend="cpu", fp16=False)
        print(f"lecnn CPU backend: avg {c_avg} ms/step  loss[-1]={c_losses.get(steps - 1)}")


if __name__ == "__main__":
    main()

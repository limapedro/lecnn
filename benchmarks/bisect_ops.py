"""Bisect ResNet18 Vulkan mismatch: tiny models, CPU vs Vulkan vs torch sums."""
import os
import re
import subprocess
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import lecnn_convert  # noqa: E402

RUNNER = os.path.join(ROOT, "build", "Release", "lecnn_run.exe")
os.environ.setdefault(
    "VK_ICD_FILENAMES",
    r"C:\Windows\System32\DriverStore\FileRepository\amdvlk.inf_amd64_1d6da6c2496b97d2\amd-vulkan64.json")


def pattern(c, h, w):
    n = c * h * w
    x = ((np.arange(n, dtype=np.int64) * 37 + 11) % 251) / 127.5 - 1.0
    return x.reshape(1, c, h, w).astype(np.float32)


def run_lecnn(path, c, h, w, cpu=False):
    env = dict(os.environ)
    env["PATH"] = os.path.join(ROOT, "build", "Release") + ";" + env.get("PATH", "")
    args = [RUNNER, path, "1", str(c), str(h), str(w), "1"] + (["--cpu"] if cpu else [])
    p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=300)
    m = re.search(r"sum=([-0-9.e+]+)", p.stdout)
    if not m:
        return f"FAIL rc={p.returncode} {(p.stdout + p.stderr)[-300:]}"
    return float(m.group(1))


def check(name, model, c, h, w):
    x = pattern(c, h, w)
    model.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        t = float(model(torch.tensor(x)).double().sum())
    onnx_path = os.path.join(HERE, f"tmp_bisect_{name}.onnx")
    lecnn_path = os.path.join(HERE, f"tmp_bisect_{name}.lecnn")
    torch.onnx.export(model, torch.tensor(x), onnx_path, input_names=["input"],
                      output_names=["output"], opset_version=18, dynamo=False)
    lecnn_convert.convert(onnx_path, lecnn_path)
    sc = run_lecnn(lecnn_path, c, h, w, cpu=True)
    sv = run_lecnn(lecnn_path, c, h, w, cpu=False)
    def fmt(v):
        return f"{v:.6f}" if isinstance(v, float) else str(v)
    print(f"{name:28s} torch={fmt(t)} cpu={fmt(sc)} vulkan={fmt(sv)}")


def M(fn):
    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.fn = fn

        def forward(self, x):
            return self.fn(x)
    return W()


torch.manual_seed(0)
check("conv7x7_s2", M(nn.Conv2d(3, 8, 7, stride=2, padding=3)), 3, 32, 32)
check("conv1x1_s2", M(nn.Conv2d(8, 16, 1, stride=2)), 8, 32, 32)
check("conv3x3_s2", M(nn.Conv2d(8, 16, 3, stride=2, padding=1)), 8, 32, 32)
check("conv3x3_s2_odd", M(nn.Conv2d(8, 16, 3, stride=2, padding=1)), 8, 31, 31)
check("conv3x3_56", M(nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())), 64, 56, 56)
check("conv3x3_28_128", M(nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())), 128, 28, 28)
check("conv1x1_64_56", M(nn.Sequential(nn.Conv2d(64, 64, 1), nn.ReLU())), 64, 56, 56)
check("maxpool3_s2", M(nn.MaxPool2d(3, stride=2, padding=1)), 8, 15, 15)
check("conv5x5_s1", M(nn.Conv2d(3, 16, 5, padding=2)), 3, 32, 32)
check("conv3x3_add_skip", M(nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())), 16, 56, 56)

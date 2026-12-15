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


def gpu_ms(path, c, h, w, no_wino):
    env = dict(os.environ)
    env["PATH"] = os.path.join(ROOT, "build", "Release") + ";" + env.get("PATH", "")
    if no_wino:
        env["LECNN_NO_WINOGRAD"] = "1"
    p = subprocess.run([RUNNER, path, "1", str(c), str(h), str(w), "10"],
                       capture_output=True, text=True, env=env, timeout=300)
    m = re.search(r"gpu=([0-9.]+) ms", p.stdout)
    return float(m.group(1)) if m else float("nan")


class M(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c = nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x):
        return self.c(x)


shapes = [(64, 64, 128), (64, 64, 56), (128, 128, 28), (256, 256, 14),
          (512, 512, 7), (128, 256, 14), (256, 512, 7), (32, 64, 56), (64, 128, 28)]
for cin, cout, hw in shapes:
    torch.manual_seed(0)
    m = M(cin, cout).eval()
    x = torch.zeros(1, cin, hw, hw)
    name = f"wino_{cin}_{cout}_{hw}"
    onnx_path = os.path.join(HERE, f"tmp_{name}.onnx")
    lecnn_path = os.path.join(HERE, f"tmp_{name}.lecnn")
    torch.onnx.export(m, x, onnx_path, input_names=["input"], output_names=["output"],
                      opset_version=18, dynamo=False)
    lecnn_convert.convert(onnx_path, lecnn_path)
    g_wino = gpu_ms(lecnn_path, cin, hw, hw, False)
    g_sg = gpu_ms(lecnn_path, cin, hw, hw, True)
    print(f"{cin:4d}->{cout:4d} @{hw:3d}x{hw:3d}  winograd={g_wino:8.3f}ms  sgemm/direct={g_sg:8.3f}ms  "
          f"{'WINO' if g_wino < g_sg else 'BASE'} ({abs(g_wino-g_sg)/max(g_wg:=g_sg,1e-9)*100:.0f}%)")
    os.remove(onnx_path)
    os.remove(lecnn_path)

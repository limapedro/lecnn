import numpy as np
import ncnn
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
W = H = 32
x = torch.zeros(1, 3, H, W)
for c in range(3):
    for y in range(H):
        for xx in range(W):
            x[0, c, y, xx] = (xx % 256) / 255.0 * 0.5 + (y % 256) / 255.0 * 0.25 + c * 0.05
with torch.no_grad():
    c1 = F.relu(m.c1(x))
    print("torch conv1_out mean/min/max:", float(c1.mean()), float(c1.min()), float(c1.max()))

net = ncnn.Net()
net.load_param("tmp_ncnn_check.param")
net.load_model("tmp_ncnn_check.bin")
arr = x[0].numpy()  # (3,32,32) planar CHW
mat = ncnn.Mat(arr.copy())  # ncnn takes (c,h,w) numpy as w,h,c? verify dims below
print("mat dims w,h,c,d:", mat.w, mat.h, mat.c, mat.d if hasattr(mat, 'd') else '?')
ex = net.create_extractor()
ex.input("data", mat)
out = ncnn.Mat()
ex.extract("conv1_out", out)
o = np.array(out)
print("ncnn conv1_out shape:", o.shape, "mean/min/max:", float(o.mean()), float(o.min()), float(o.max()))
t = c1[0].numpy()
print("torch conv1_out shape:", t.shape)
if o.shape == t.shape:
    print("max abs diff:", np.abs(o - t).max())

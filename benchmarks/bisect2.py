import sys
sys.path.insert(0, "benchmarks")
from bisect_ops import check, M
import torch
import torch.nn as nn

torch.manual_seed(0)
check("c16_48exact", M(nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())), 16, 48, 48)
check("c16_56", M(nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())), 16, 56, 56)
check("c16_40", M(nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())), 16, 40, 40)
check("c6_56", M(nn.Sequential(nn.Conv2d(16, 6, 3, padding=1), nn.ReLU())), 16, 56, 56)
check("c18_56", M(nn.Sequential(nn.Conv2d(16, 18, 3, padding=1), nn.ReLU())), 16, 56, 56)
check("c128_32exact", M(nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())), 128, 32, 32)
check("c128_28", M(nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU())), 64, 28, 28)

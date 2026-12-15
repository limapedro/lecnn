# NCNN (Vulkan) comparison — RX 7600

NCNN built from source (`-DNCNN_VULKAN=ON`), models converted with
`benchmarks/onnx2ncnn_lite.py` (hand-written ONNX→NCNN param/bin generator for the
common subset; binary layout verified against NCNN `modelbin.cpp`), timed with
`benchmarks/ncnn_bench.cpp` (wall, includes extractor overhead, 1 thread).
LeCNN numbers from `docs/MODELS30.md` (GPU timestamps / wall, same machine).
NCNN input pattern differs from LeCNN's — timings only are comparable.

| Model (224²) | NCNN FP32 wall | NCNN FP16 wall | LeCNN GPU / wall | Torch-ROCm |
|---|---:|---:|---:|---:|
| ResNet-18 | 3.00 ms | **1.44 ms** | 5.5 / 6.3 ms | 2.2–2.6 ms |
| ResNet-50 | 2.43 ms | 2.38 ms | 15.4 / 16.5 ms | 6.1 ms |
| MobileNetV2 | 1.36 ms | 1.42 ms | 3.1 / 4.1 ms | 5.7 ms |
| ESPCN 720p→2880p | 78.9 ms | 76.6 ms | ~60 GPU / ~130 ms wall (FP16) | 8.1 ms GPU (FP16) |

Notes:
- EfficientNet-B0 NCNN conversion currently produces NaN/inf outputs (generator bug
  in SE/broadcast handling) — no NCNN number recorded for it.
- NCNN's ResNet advantage is Winograd 3×3 + packed kernels; that's the gap Phase 3
  of `docs/COMPETITIVE_REPORT.md` targets.
- NCNN has no INT4; LeCNN's INT8/INT4 paths (once chained) remain the differentiator.

# 30-model CNN benchmark suite

Thirty canonical CNNs across tasks. Tiers by current LeCNN op support:

- **T1** — exports with today's op set (Conv/BN-fold/ReLU-family/Pool/Add/Mul/
  Concat/PixelShuffle/Resize/Softmax/Linear/GAP/Transpose/Reshape).
- **T2** — likely T1 with minor converter work (aten decompositions, ceil pools).
- **T3** — needs ops not yet implemented (dilation, LayerNorm, deformable conv,
  grid_sample, NMS/postprocess, RoIAlign, attention matmul patterns).

Benchmarks run via `benchmarks/bench_models.py` (torch ONNX export → lecnn
convert → `lecnn_run`, plus torch-ROCm timing on the same module/weights/input).
Results land in `benchmarks/results_models30.json`.

## Classification (224×224 unless noted)

| # | Model | Source | Tier | Notes |
|---|-------|--------|------|-------|
| 1 | ResNet-18 | torchvision | T1 | BN folded, GAP+Linear head |
| 2 | ResNet-50 | torchvision | T1 | bottleneck 1×1/3×3/1×1 |
| 3 | WideResNet-50-2 | torchvision | T1 | wider bottlenecks |
| 4 | MobileNetV2 | torchvision | T1 | inverted residuals, hardswish-free (ReLU6 via Clip) |
| 5 | MobileNetV3-Small | torchvision | T1/T2 | hard-swish + SE (sigmoid/mul) |
| 6 | EfficientNet-B0 | torchvision | T2 | SE + SiLU, depthwise |
| 7 | VGG16-BN | torchvision | T1 | plain stack + pools |
| 8 | DenseNet-121 | torchvision | T1 | dense concat feature reuse |
| 9 | ShuffleNetV2-x1.0 | torchvision | T1 | channel shuffle = reshape/transpose |
| 10 | SqueezeNet-1.1 | torchvision | T1 | Fire modules (1×1 squeeze/expand) |
| 11 | GoogLeNet | torchvision | T1 | Inception concat branches |
| 12 | AlexNet | torchvision | T1 | large kernels 11×11/5×5, ceil pools |
| 13 | RegNetY-400MF | torchvision | T2 | SE blocks |
| 14 | MNASNet-0.5 | torchvision | T2 | SE + hardswish variants |
| 15 | ConvNeXt-Tiny | torchvision | T3 | LayerNorm, GELU, 7×7 depthwise (LN missing) |

## Detection

| # | Model | Source | Tier | Notes |
|---|-------|--------|------|-------|
| 16 | SSDLite320-MobileNetV3 | torchvision | T3 | postprocess/NMS in graph |
| 17 | Faster R-CNN MobileNetV3-FPN | torchvision | T3 | RoIAlign, FPN, RPN |
| 18 | FCOS-ResNet50-FPN | torchvision | T3 | anchor-free head, deformable? |
| 19 | RetinaNet-ResNet50-FPN | torchvision | T3 | FPN + focal head |
| 20 | YOLOv5s (tiny reimpl) | custom | T2 | SiLU C3/SPPF, nearest upsample; neck only exports cleanly — full head has postprocess |

## Segmentation

| # | Model | Source | Tier | Notes |
|---|-------|--------|------|-------|
| 21 | FCN-ResNet50 | torchvision | T2 | bilinear upsample, no dilation in backbone head path |
| 22 | DeepLabV3-ResNet50 | torchvision | T3 | dilated convs + ASPP (dilation unsupported) |
| 23 | LR-ASPP-MobileNetV3 | torchvision | T2/T3 | low-res ASPP |
| 24 | U-Net (small) | custom | T1 | encoder/decoder + concat skips |

## Restoration / super-resolution / style

| # | Model | Source | Tier | Notes |
|---|-------|--------|------|-------|
| 25 | ESPCN x4 | custom/builder | T1 | already first-class in LeCNN |
| 26 | SRCNN | custom | T1 | 3-conv SR baseline |
| 27 | EDSR-lite | LeCNN builder | T1 | residual SR, no BN/act |
| 28 | ESRGAN generator (RRDB) | LeCNN builder | T1 | dense RRDB blocks, beta conv |
| 29 | DnCNN | custom | T1 | BN-folded denoiser |
| 30 | Fast neural style (Johnson) | custom | T1 | BN + nearest-upsample residual net |

## Op-support gaps this suite drives (in expected order)

1. Dilation → would unlock DeepLab/ASPP (T3→T2).
2. LayerNorm → ConvNeXt and descendants.
3. GridSample → optical-flow / deformable alignment models.
4. Softmax over last dim (spatial) → attention-adjacent heads.

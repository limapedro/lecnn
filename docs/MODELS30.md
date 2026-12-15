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

## Measured results (bench_models.py, RX 7600, FP32)

| model | torch ms | lecnn wall ms | lecnn GPU ms | checksum match |
|---|---:|---:|---:|---|
| alexnet | 2.432 | 5.407 | 4.753 | True |
| convnext_tiny | 12.064 | 22.963 | 21.377 | True |
| deeplabv3_resnet50 | 398.906 | 46.874 | 37.768 | True |
| densenet121 | 13.201 | 26.046 | 14.550 | True |
| dncnn | 1.382 | 1.149 | 0.634 | True |
| edsr_lite | 0.898 | 2.964 | 1.366 | True |
| efficientnet_b0 | 7.940 | 7.398 | 5.833 | True |
| espcn_x4 | 0.487 | 2.076 | 0.385 | True |
| esrgan_g | 19.958 | 60.075 | 57.997 | True |
| fast_style | 41.297 | 189.585 | 104.031 | True |
| fcn_resnet50 | 233.650 | 30.617 | 24.902 | True |
| googlenet | 6.133 | 7.803 | 6.565 | True |
| lraspp_mobilenet_v3_large | 6.274 | 7.160 | 3.829 | True |
| mnasnet0_5 | 5.270 | 2.720 | 1.720 | True |
| mobilenet_v2 | 6.214 | 4.165 | 3.136 | True |
| mobilenet_v3_small | 4.767 | 2.777 | 1.727 | True |
| regnet_y_400mf | 8.293 | 5.121 | 3.919 | True |
| resnet18 | 2.715 | 4.533 | 3.873 | True |
| resnet50 | 5.872 | 13.169 | 12.272 | True |
| shufflenet_v2_x1_0 | 6.248 | 3.041 | 1.813 | True |
| squeezenet1_1 | 2.057 | 2.025 | 1.366 | True |
| srcnn | 0.459 | 1.589 | 0.917 | True |
| unet_small | 4.005 | 5.508 | 4.573 | True |
| vgg16_bn | 6.029 | 15.990 | 15.171 | True |
| wide_resnet50_2 | 7.599 | 29.751 | 26.342 | True |
| yolov5_tiny | 1.110 | 1.321 | 0.600 | True |

Not yet converting (detection postprocess: ReduceMin/ReduceMax/NMS-area ops): ssdlite320_mobilenet_v3_large, fasterrcnn_mobilenet_v3_large_320_fpn, fcos_resnet50_fpn, retinanet_resnet50_fpn_v2. Backbones/heads convert; postprocessing does not.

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
| alexnet | 2.438 | 8.792 | 7.943 | True |
| convnext_tiny | 12.413 | 27.876 | 23.139 | True |
| deeplabv3_resnet50 | 435.408 | 53.878 | 43.605 | True |
| densenet121 | 14.463 | 53.849 | 40.885 | True |
| dncnn | 0.896 | 1.230 | 0.640 | True |
| edsr_lite | 0.924 | 2.927 | 1.345 | True |
| efficientnet_b0 | 10.125 | 9.519 | 8.086 | True |
| espcn_x4 | 0.470 | 2.252 | 0.559 | True |
| esrgan_g | 20.263 | 154.243 | 152.374 | True |
| fast_style | 38.160 | 84.649 | 79.950 | True |
| fcn_resnet50 | 250.135 | 42.158 | 31.984 | True |
| googlenet | 6.393 | 10.570 | 9.479 | True |
| lraspp_mobilenet_v3_large | 8.066 | 8.479 | 5.040 | True |
| mnasnet0_5 | 5.230 | 2.870 | 1.936 | True |
| mobilenet_v2 | 5.698 | 4.440 | 3.499 | True |
| mobilenet_v3_small | 5.987 | 3.521 | 2.257 | True |
| regnet_y_400mf | 8.629 | 6.193 | 5.009 | True |
| resnet18 | 2.400 | 6.631 | 5.723 | True |
| resnet50 | 6.308 | 17.662 | 16.914 | True |
| shufflenet_v2_x1_0 | 7.071 | 3.254 | 2.180 | True |
| squeezenet1_1 | 2.392 | 2.618 | 2.002 | True |
| srcnn | 0.424 | 1.714 | 0.932 | True |
| unet_small | 2.660 | 6.492 | 5.515 | True |
| vgg16_bn | 6.681 | 27.285 | 26.196 | True |
| wide_resnet50_2 | 7.752 | 37.742 | 36.895 | True |
| yolov5_tiny | 1.091 | 1.529 | 0.755 | True |

Not yet converting (detection postprocess: ReduceMin/ReduceMax/NMS-area ops): ssdlite320_mobilenet_v3_large, fasterrcnn_mobilenet_v3_large_320_fpn, fcos_resnet50_fpn, retinanet_resnet50_fpn_v2. Backbones/heads convert; postprocessing does not.

**Architectures compared**

| Model | Architecture | Pre-training |
|---|---|---|
| VGG-19 | 16 conv (3×3) + 3 FC (4096-4096-7) | ImageNet-1k |
| ResNet-50 | conv1 + 16 bottleneck blocks [3,4,6,3] (49 conv) + GAP + FC | ImageNet-1k |
| DenseNet-121 | 4 dense blocks [6,12,24,16], growth 32, 3 transitions + GAP + FC | ImageNet-1k |
| EfficientNet-B4 | MBConv stages with SE (width 1.4, depth 1.8) + GAP + FC (dropout 0.4) | ImageNet-1k |
| MobileNetV3-L | inverted residual blocks with SE/h-swish + 1280-d FC | ImageNet-1k |
| ConvNeXt-T | 4 stages [3,3,9,3], widths 96-768, 7×7 depthwise conv | ImageNet-1k |
| Swin-T | 4 stages [2,2,6,2], heads [3,6,12,24], window 7, dim 96 | ImageNet-1k |
| ViT-B/16 | 12 transformer layers, dim 768, 12 heads, patch 16 | ImageNet-1k |
| LR-Net | 3 multi-kernel blocks (3/5/7 conv, 24 ch out) + FC 256-128-128-64 (dropout 0.3) | none (scratch) |
| YOLO11s/YOLOv8s-cls | Ultralytics backbone + classification head | ImageNet-1k |
| Ours | ResNet-50 (GAP, 2048-d) + MLP 2048-512-128 (ReLU); prototypes = class means; logits = −squared Euclidean distance | ImageNet-1k |

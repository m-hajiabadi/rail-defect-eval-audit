**Per-class F1 (pooled out-of-fold predictions). Cracks, Grooves: a single location each - used for training, never tested (no unseen location exists)**

| Model | Cracks | Flakings | Grooves | Joints | Shellings | Spallings | Squats |
|---|---|---|---|---|---|---|---|
| VGG-19 | – | 0.819 | – | 0.000 | 0.325 | 0.204 | 0.850 |
| ResNet-50 | – | 0.757 | – | 0.000 | 0.309 | 0.088 | 0.853 |
| DenseNet-121 | – | 0.858 | – | 0.000 | 0.363 | 0.186 | 0.860 |
| EfficientNet-B4 | – | 0.793 | – | 0.000 | 0.266 | 0.167 | 0.791 |
| MobileNetV3-L | – | 0.783 | – | 0.000 | 0.270 | 0.105 | 0.775 |
| ConvNeXt-T | – | 0.868 | – | 0.000 | 0.464 | 0.252 | 0.870 |
| Swin-T | – | 0.861 | – | 0.000 | 0.402 | 0.228 | 0.870 |
| YOLOv8s-cls | – | 0.899 | – | 0.000 | 0.345 | 0.123 | 0.892 |
| YOLO11s-cls | – | 0.892 | – | 0.000 | 0.354 | 0.253 | 0.904 |
| ImageNet features + NC | – | 0.509 | – | 0.000 | 0.140 | 0.162 | 0.467 |
| ImageNet features + LogReg | – | 0.579 | – | 0.000 | 0.186 | 0.142 | 0.593 |
| ProtoNet (λ=0) | – | 0.838 | – | 0.000 | 0.342 | 0.145 | 0.830 |
| Ours: ProtoNet + SupCon | – | 0.875 | – | 0.000 | 0.349 | 0.209 | 0.844 |

**Most severe tested degradation that keeps macro-F1 ≥ 95% of the clean value**

| Model | gaussian_noise | gaussian_blur | motion_blur_h | motion_blur_v | jpeg | low_resolution | darkness | low_contrast | glare |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 (CE) | < level 1 | 1.500 | 3 | 3 | < level 1 | 112 | 0.800 | 0.750 | 0.600 |
| DenseNet-121 (CE) | < level 1 | 0.500 | 3 | 3 | 50 | < level 1 | 0.600 | 0.500 | 0.600 |
| EfficientNet-B4 (CE) | < level 1 | 1.000 | 3 | 3 | < level 1 | < level 1 | 0.450 | 0.500 | 0.400 |
| ConvNeXt-T (CE) | 0.020 | 1.000 | 3 | 3 | < level 1 | < level 1 | 0.300 | 0.350 | 0.400 |
| Swin-T (CE) | < level 1 | 1.000 | 3 | 3 | 50 | 112 | 0.600 | 0.350 | 0.400 |
| MobileNetV3-L (CE) | < level 1 | 1.500 | 3 | 3 | 50 | 112 | 0.450 | 0.500 | 0.400 |
| ProtoNet (λ=0) | < level 1 | 1.000 | 3 | 3 | 50 | 112 | 0.800 | 0.750 | 0.400 |
| Ours | < level 1 | 1.000 | 3 | 3 | 50 | < level 1 | 0.800 | < level 1 | 0.600 |

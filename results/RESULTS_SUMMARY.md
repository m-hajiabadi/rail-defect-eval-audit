# Results summary (auto-generated)

Classes (images / separate locations / videos): Cracks (40 / 1 / 1), Flakings (2829 / 58 / 6), Grooves (8 / 1 / 1), Joints (11 / 2 / 2), Shellings (130 / 22 / 4), Spallings (291 / 26 / 6), Squats (1844 / 184 / 6)
Source videos: 6; grouping gap: 12 frames
Classes tested: Flakings, Joints, Shellings, Spallings, Squats; trained on but never tested (one location each): Cracks, Grooves
Novel (rare) classes for the few-shot protocol: Joints, Shellings, Spallings

## Dataset

| class | images | share_% | videos | groups_image_comparison_only | groups (distinct locations) | largest_group | role | images_in_multi_image_groups_% | width_range | height_range |
|---|---|---|---|---|---|---|---|---|---|---|
| Cracks | 40 | 0.780 | 1 | 39 | 1 | 40 | train only | 100.000 | 1280-1280 | 720-720 |
| Flakings | 2829 | 54.900 | 6 | 926 | 58 | 353 | base | 100.000 | 1280-1280 | 720-720 |
| Grooves | 8 | 0.160 | 1 | 7 | 1 | 8 | train only | 100.000 | 1280-1280 | 720-720 |
| Joints | 11 | 0.210 | 2 | 3 | 2 | 7 | novel | 100.000 | 1280-1280 | 720-720 |
| Shellings | 130 | 2.520 | 4 | 43 | 22 | 12 | novel | 100.000 | 1280-1280 | 720-720 |
| Spallings | 291 | 5.650 | 6 | 78 | 26 | 47 | novel | 99.700 | 1280-1280 | 720-720 |
| Squats | 1844 | 35.780 | 6 | 738 | 184 | 67 | base | 100.000 | 1280-1280 | 720-720 |

## Leakage

| Model | Macro-F1 (random, all classes) | Macro-F1 (random) | Accuracy (random) | Macro-F1 (group) | Accuracy (group) | Δ Macro-F1 (random − group) |
|---|---|---|---|---|---|---|
| ResNet-50 (CE) | 0.960 | 0.967 | 0.973 | 0.401 | 0.709 | 0.565 |
| Ours: ProtoNet + SupCon | 0.950 | 0.960 | 0.967 | 0.455 | 0.824 | 0.505 |
| ImageNet features + LogReg | 0.405 | 0.448 | 0.551 | 0.300 | 0.472 | 0.148 |

## Main benchmark

| Model | Family | Folds | Accuracy | Balanced acc. | Macro-P | Macro-R | Macro-F1 | Macro-F1 95% CI | Macro-F1 fold mean ± sd | MCC | Macro-AUPRC | Params (M) | McNemar p (vs Ours) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGG-19 | CNN (CE) | 5 | 0.769 | 0.474 | 0.426 | 0.474 | 0.440 | [0.391, 0.581] | 0.487 ± 0.055 | 0.609 | 0.455 | 139.599 | 0.000 |
| ResNet-50 | CNN (CE) | 5 | 0.709 | 0.438 | 0.398 | 0.438 | 0.401 | [0.350, 0.532] | 0.464 ± 0.061 | 0.540 | 0.432 | 23.522 | 0.000 |
| DenseNet-121 | CNN (CE) | 5 | 0.795 | 0.476 | 0.441 | 0.476 | 0.453 | [0.406, 0.607] | 0.530 ± 0.049 | 0.649 | 0.476 | 6.961 | 0.000 |
| EfficientNet-B4 | CNN (CE) | 5 | 0.712 | 0.438 | 0.399 | 0.438 | 0.403 | [0.368, 0.525] | 0.467 ± 0.025 | 0.525 | 0.415 | 17.561 | 0.000 |
| MobileNetV3-L | CNN (CE) | 5 | 0.715 | 0.417 | 0.377 | 0.417 | 0.387 | [0.348, 0.508] | 0.428 ± 0.025 | 0.516 | 0.419 | 4.211 | 0.000 |
| ConvNeXt-T | CNN (CE) | 5 | 0.816 | 0.487 | 0.499 | 0.487 | 0.491 | [0.443, 0.638] | 0.556 ± 0.051 | 0.679 | 0.485 | 27.826 | 0.180 |
| Swin-T | Transformer (CE) | 5 | 0.806 | 0.475 | 0.471 | 0.475 | 0.472 | [0.423, 0.621] | 0.535 ± 0.050 | 0.660 | 0.481 | 27.525 | 0.001 |
| YOLOv8s-cls | YOLO classification | 5 | 0.851 | 0.443 | 0.482 | 0.443 | 0.452 | [0.409, 0.591] | 0.494 ± 0.049 | 0.728 | 0.465 | 5.090 | 0.000 |
| YOLO11s-cls | YOLO classification | 5 | 0.848 | 0.467 | 0.510 | 0.467 | 0.480 | [0.427, 0.633] | 0.529 ± 0.048 | 0.727 | 0.487 | 5.452 | 0.000 |
| ImageNet features + NC | Training-free | 5 | 0.385 | 0.310 | 0.314 | 0.310 | 0.256 | [0.198, 0.343] | 0.288 ± 0.056 | 0.204 | 0.258 | – | 0.000 |
| ImageNet features + LogReg | Linear probe | 5 | 0.472 | 0.373 | 0.341 | 0.373 | 0.300 | [0.249, 0.400] | 0.340 ± 0.025 | 0.290 | 0.359 | – | 0.000 |
| ProtoNet (λ=0) | Metric learning | 5 | 0.787 | 0.420 | 0.464 | 0.420 | 0.431 | [0.384, 0.561] | 0.491 ± 0.030 | 0.625 | 0.453 | 24.623 | 0.000 |
| Ours: ProtoNet + SupCon | Metric learning | 5 | 0.824 | 0.443 | 0.497 | 0.443 | 0.455 | [0.414, 0.596] | 0.513 ± 0.034 | 0.681 | 0.461 | 24.623 | – |

## Leave-one-video-out

| Model | Videos held out | Macro-F1 (pooled) | 95% CI | Balanced acc. | Accuracy | Macro-F1 (5-fold group split) | F1 1.MOV | F1 3.MOV | F1 4.MOV | F1 5.MOV | F1 6.MOV | F1 7.MOV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 (CE) | 6 | 0.284 | [0.238, 0.386] | 0.328 | 0.472 | 0.401 | 0.201 | 0.448 | 0.644 | 0.321 | 0.618 | 0.061 |
| Ours: ProtoNet + SupCon | 6 | 0.313 | [0.276, 0.413] | 0.306 | 0.599 | 0.455 | 0.293 | 0.428 | 0.518 | 0.318 | 0.518 | 0.081 |
| ImageNet features + LogReg | 6 | 0.186 | [0.156, 0.255] | 0.229 | 0.306 | 0.300 | 0.146 | 0.221 | 0.132 | 0.177 | 0.376 | 0.014 |

## Generalized few-shot

| Method | Folds | K=1 Macro-F1 | K=1 Novel recall | K=1 H | K=3 Macro-F1 | K=3 Novel recall | K=3 H | K=5 Macro-F1 | K=5 Novel recall | K=5 H |
|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet features + NC | 5 | 0.280 ± 0.052 | 0.024 ± 0.012 | 0.042 ± 0.019 | 0.280 ± 0.042 | 0.049 ± 0.026 | 0.083 ± 0.041 | 0.282 ± 0.036 | 0.105 ± 0.037 | 0.159 ± 0.043 |
| ImageNet features + LogReg | 5 | 0.305 ± 0.047 | 0.006 ± 0.004 | 0.012 ± 0.008 | 0.320 ± 0.051 | 0.043 ± 0.021 | 0.076 ± 0.037 | 0.326 ± 0.053 | 0.086 ± 0.034 | 0.140 ± 0.055 |
| CE on base classes + NC | 5 | 0.425 ± 0.020 | 0.137 ± 0.063 | 0.213 ± 0.095 | 0.419 ± 0.022 | 0.224 ± 0.076 | 0.320 ± 0.086 | 0.424 ± 0.020 | 0.239 ± 0.048 | 0.341 ± 0.048 |
| CE fine-tuning (base + K novel shots) | 5 | 0.423 ± 0.069 | 0.031 ± 0.062 | 0.053 ± 0.106 | 0.398 ± 0.035 | 0.002 ± 0.005 | 0.005 ± 0.009 | 0.406 ± 0.053 | 0.070 ± 0.091 | 0.115 ± 0.147 |
| ProtoNet (λ=0) | 5 | 0.370 ± 0.036 | 0.210 ± 0.026 | 0.294 ± 0.027 | 0.397 ± 0.044 | 0.241 ± 0.055 | 0.336 ± 0.064 | 0.397 ± 0.038 | 0.229 ± 0.075 | 0.326 ± 0.088 |
| Ours: ProtoNet + SupCon | 5 | 0.374 ± 0.034 | 0.169 ± 0.027 | 0.245 ± 0.017 | 0.393 ± 0.032 | 0.184 ± 0.041 | 0.276 ± 0.039 | 0.397 ± 0.023 | 0.171 ± 0.044 | 0.265 ± 0.050 |

## λ/τ selection

| λ | τ | Folds | Val GFSL macro-F1 (selection) | Test GFSL macro-F1 (K=5) | Test H | Test 5-shot episode acc. |
|---|---|---|---|---|---|---|
| 0.000 | – | 3 | 0.403 | 0.379 | 0.341 | 0.472 |
| 0.100 | 0.100 | 3 | 0.439 | 0.382 | 0.269 | 0.394 |
| 0.500 | 0.100 | 3 | 0.402 | 0.378 | 0.228 | 0.405 |
| 1.000 | 0.100 | 3 | 0.405 | 0.364 | 0.375 | 0.487 |
| 0.100 | 0.300 | 3 | 0.395 | 0.356 | 0.184 | 0.381 |
| 0.500 | 0.300 | 3 | 0.380 | 0.362 | 0.256 | 0.378 |
| 1.000 | 0.300 | 3 | 0.380 | 0.379 | 0.281 | 0.365 |

## Ablation

| Variant | GFSL macro-F1 (K=5) | H (base/novel) | Novel recall | 5-shot episode acc. | Δ macro-F1 vs Ours |
|---|---|---|---|---|---|
| Ours (full model) | 0.382 | 0.269 | 0.171 | 0.394 | 0.000 |
| backbone-resnet18 | 0.365 | 0.276 | 0.183 | 0.439 | -0.017 |
| backbone-densenet121 | 0.380 | 0.274 | 0.179 | 0.419 | -0.003 |
| backbone-convnext_tiny | 0.400 | 0.248 | 0.151 | 0.367 | 0.018 |
| metric-cosine | 0.399 | 0.319 | 0.213 | 0.446 | 0.017 |
| no-pretraining | 0.189 | 0.140 | 0.122 | 0.342 | -0.193 |
| aug-none | 0.373 | 0.304 | 0.207 | 0.423 | -0.009 |
| supcon-support-only | 0.394 | 0.316 | 0.204 | 0.435 | 0.011 |
| supcon-only | 0.347 | 0.332 | 0.237 | 0.402 | -0.036 |
| episodes-not-group-disjoint | 0.385 | 0.284 | 0.184 | 0.374 | 0.003 |
| no SupCon (λ=0, plain ProtoNet) | 0.379 | 0.341 | 0.236 | 0.472 | -0.004 |

## Imbalance

| ResNet-50 training | Folds | Macro-F1 | Balanced acc. | Recall Joints | Recall Shellings | Recall Spallings |
|---|---|---|---|---|---|---|
| Class-weighted CE (main setting) | 3 | 0.442 | 0.479 | 0.000 | 0.594 | 0.055 |
| Unweighted CE | 3 | 0.450 | 0.431 | 0.000 | 0.145 | 0.195 |
| sqrt class weights | 3 | 0.512 | 0.484 | 0.000 | 0.391 | 0.230 |
| Focal loss (γ=2) | 3 | 0.452 | 0.443 | 0.000 | 0.348 | 0.075 |
| Class-balanced sampling | 3 | 0.508 | 0.512 | 0.000 | 0.594 | 0.235 |

## Label efficiency

_not available yet (plan not run)_

## Robustness / data quality

| Model | Folds | Clean | gaussian_noise | gaussian_blur | motion_blur_h | motion_blur_v | jpeg | low_resolution | darkness | low_contrast | glare | Mean corrupted | Relative robustness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 (CE) | 5 | 0.464 | 0.223 | 0.395 | 0.316 | 0.339 | 0.362 | 0.347 | 0.343 | 0.339 | 0.439 | 0.345 | 0.744 |
| DenseNet-121 (CE) | 5 | 0.530 | 0.297 | 0.423 | 0.355 | 0.350 | 0.429 | 0.358 | 0.460 | 0.433 | 0.504 | 0.401 | 0.757 |
| EfficientNet-B4 (CE) | 5 | 0.467 | 0.153 | 0.385 | 0.330 | 0.343 | 0.330 | 0.329 | 0.424 | 0.397 | 0.430 | 0.347 | 0.743 |
| ConvNeXt-T (CE) | 5 | 0.556 | 0.420 | 0.468 | 0.386 | 0.362 | 0.435 | 0.409 | 0.535 | 0.522 | 0.525 | 0.451 | 0.812 |
| Swin-T (CE) | 5 | 0.535 | 0.376 | 0.471 | 0.380 | 0.390 | 0.438 | 0.430 | 0.493 | 0.510 | 0.501 | 0.443 | 0.828 |
| MobileNetV3-L (CE) | 5 | 0.428 | 0.231 | 0.370 | 0.262 | 0.316 | 0.345 | 0.309 | 0.386 | 0.335 | 0.398 | 0.328 | 0.767 |
| ProtoNet (λ=0) | 5 | 0.491 | 0.257 | 0.412 | 0.288 | 0.366 | 0.419 | 0.359 | 0.356 | 0.367 | 0.464 | 0.365 | 0.744 |
| Ours | 5 | 0.513 | 0.304 | 0.429 | 0.291 | 0.336 | 0.436 | 0.377 | 0.342 | 0.343 | 0.477 | 0.371 | 0.723 |

## Mixed defects

| Model | Folds | left_right: top-1 is one of the two | left_right: top-2 contains both | top_bottom: top-1 is one of the two | top_bottom: top-2 contains both |
|---|---|---|---|---|---|
| ResNet-50 (CE) | 5 | 0.797 | 0.450 | 0.816 | 0.506 |
| DenseNet-121 (CE) | 5 | 0.863 | 0.504 | 0.884 | 0.609 |
| ConvNeXt-T (CE) | 5 | 0.879 | 0.497 | 0.878 | 0.554 |
| ProtoNet (λ=0) | 5 | 0.871 | 0.570 | 0.886 | 0.644 |
| Ours | 5 | 0.896 | 0.635 | 0.909 | 0.688 |

## XAI verification

| Model | Saliency | Deletion AUC ↓ | Insertion AUC ↑ | Sanity ρ (randomised) ↓ |
|---|---|---|---|---|
| CE ResNet-50 | Grad-CAM | 0.277 | 0.772 | 0.256 |
| CE ResNet-50 | Grad-CAM++ | 0.279 | 0.772 | – |
| CE ResNet-50 | Random map | 0.356 | 0.408 | – |
| CE ResNet-50 | Centre prior | 0.300 | 0.683 | – |
| CE DenseNet-121 | Grad-CAM | 0.509 | 0.846 | 0.380 |
| CE DenseNet-121 | Grad-CAM++ | 0.516 | 0.843 | – |
| CE DenseNet-121 | Random map | 0.617 | 0.658 | – |
| CE DenseNet-121 | Centre prior | 0.367 | 0.793 | – |
| ProtoNet ResNet-50 | Grad-CAM | 0.595 | 0.737 | 0.029 |
| ProtoNet ResNet-50 | Grad-CAM++ | 0.579 | 0.705 | – |
| ProtoNet ResNet-50 | Random map | 0.544 | 0.581 | – |
| ProtoNet ResNet-50 | Centre prior | 0.437 | 0.708 | – |
| Ours ResNet-50 | Grad-CAM | 0.430 | 0.626 | 0.043 |
| Ours ResNet-50 | Grad-CAM++ | 0.288 | 0.647 | – |
| Ours ResNet-50 | Random map | 0.343 | 0.409 | – |
| Ours ResNet-50 | Centre prior | 0.241 | 0.545 | – |

## Embedding

| Embedding | Dim | Silhouette (cosine) ↑ | Davies–Bouldin ↓ | 1-NN acc. (other groups) ↑ |
|---|---|---|---|---|
| ImageNet features (frozen) | 2048 | -0.053 | 4.294 | 0.601 |
| CE ResNet-50 (penultimate) | 2048 | 0.190 | 2.154 | 0.810 |
| ProtoNet (λ=0) | 128 | -0.022 | 1.912 | 0.720 |
| Ours (ProtoNet + SupCon) | 128 | 0.149 | 2.184 | 0.741 |

## Efficiency

| model | params_M | GFLOPs | cpu_latency_ms_b1 | gpu_latency_ms_b1_fp32 | gpu_latency_ms_b1_amp | gpu_throughput_img_s_b64_amp |
|---|---|---|---|---|---|---|
| MobileNetV3-L | 4.21 | 0.43 | 22.73 | 5.89 | 8.33 | 2189.56 |
| ResNet-50 | 23.52 | 8.17 | 68.97 | 5.58 | 7.71 | 790.49 |
| DenseNet-121 | 6.96 | 5.67 | 74.52 | 13.97 | 19.32 | 702.45 |
| EfficientNet-B4 | 17.56 | 3.00 | 72.40 | 15.29 | 22.19 | 589.21 |
| ConvNeXt-T | 27.83 | 8.91 | 68.65 | 6.33 | 8.32 | 649.41 |
| Swin-T | 27.52 | 8.98 | 100.81 | 11.92 | 15.24 | 452.17 |
| VGG-19 | 139.60 | 39.26 | 229.81 | 11.86 | 8.56 | 308.36 |
| ViT-B/16 | 85.80 | 22.54 | 188.57 | 15.96 | 8.57 | 297.35 |
| Ours (ResNet-50 + 128-d head) | 24.62 | 8.18 | 72.47 | 5.55 | 7.90 | 725.96 |
| yolo11s-cls | 6.72 | 1.47 | 21.61 | 5.72 | 6.44 | 2868.02 |
| yolov8s-cls | 6.36 | 1.53 | 18.00 | 3.34 | 4.23 | 3169.86 |

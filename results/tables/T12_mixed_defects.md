**Composite images with two defect types (halves of two test images)**

| Model | Folds | left_right: top-1 is one of the two | left_right: top-2 contains both | top_bottom: top-1 is one of the two | top_bottom: top-2 contains both |
|---|---|---|---|---|---|
| ResNet-50 (CE) | 5 | 0.797 | 0.450 | 0.816 | 0.506 |
| DenseNet-121 (CE) | 5 | 0.863 | 0.504 | 0.884 | 0.609 |
| ConvNeXt-T (CE) | 5 | 0.879 | 0.497 | 0.878 | 0.554 |
| ProtoNet (λ=0) | 5 | 0.871 | 0.570 | 0.886 | 0.644 |
| Ours | 5 | 0.896 | 0.635 | 0.909 | 0.688 |

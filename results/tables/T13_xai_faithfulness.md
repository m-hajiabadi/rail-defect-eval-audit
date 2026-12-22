**Quantitative verification of saliency maps (fold-0 test images)**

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

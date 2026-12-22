**Embedding-space quality (fold-0 test set)**

| Embedding | Dim | Silhouette (cosine) ↑ | Davies–Bouldin ↓ | 1-NN acc. (other groups) ↑ |
|---|---|---|---|---|
| ImageNet features (frozen) | 2048 | -0.053 | 4.294 | 0.601 |
| CE ResNet-50 (penultimate) | 2048 | 0.190 | 2.154 | 0.810 |
| ProtoNet (λ=0) | 128 | -0.022 | 1.912 | 0.720 |
| Ours (ProtoNet + SupCon) | 128 | 0.149 | 2.184 | 0.741 |

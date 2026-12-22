**Effect of near-duplicate leakage: random image-level split vs. group-aware split (Macro-F1 (random) and Δ are computed on the classes tested under both protocols)**

| Model | Macro-F1 (random, all classes) | Macro-F1 (random) | Accuracy (random) | Macro-F1 (group) | Accuracy (group) | Δ Macro-F1 (random − group) |
|---|---|---|---|---|---|---|
| ResNet-50 (CE) | 0.960 | 0.967 | 0.973 | 0.401 | 0.709 | 0.565 |
| Ours: ProtoNet + SupCon | 0.950 | 0.960 | 0.967 | 0.455 | 0.824 | 0.505 |
| ImageNet features + LogReg | 0.405 | 0.448 | 0.551 | 0.300 | 0.472 | 0.148 |

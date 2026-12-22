**Leave-one-video-out: each video in turn is the test set, models are trained on the others (per-video columns: macro-F1 over the classes present in that video). Cracks, Grooves: a single location each - used for training, never tested (no unseen location exists)**

| Model | Videos held out | Macro-F1 (pooled) | 95% CI | Balanced acc. | Accuracy | Macro-F1 (5-fold group split) | F1 1.MOV | F1 3.MOV | F1 4.MOV | F1 5.MOV | F1 6.MOV | F1 7.MOV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 (CE) | 6 | 0.284 | [0.238, 0.386] | 0.328 | 0.472 | 0.401 | 0.201 | 0.448 | 0.644 | 0.321 | 0.618 | 0.061 |
| Ours: ProtoNet + SupCon | 6 | 0.313 | [0.276, 0.413] | 0.306 | 0.599 | 0.455 | 0.293 | 0.428 | 0.518 | 0.318 | 0.518 | 0.081 |
| ImageNet features + LogReg | 6 | 0.186 | [0.156, 0.255] | 0.229 | 0.306 | 0.300 | 0.146 | 0.221 | 0.132 | 0.177 | 0.376 | 0.014 |

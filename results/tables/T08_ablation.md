**Ablation study (generalized few-shot protocol, folds 0-2)**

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

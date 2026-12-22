**Novel-class N-way K-shot episodes (Joints, Shellings, Spallings); support/query from different near-duplicate groups (mean accuracy ± mean 95% CI over folds)**

| Method | 1-shot acc. | 1-shot group fallback | 3-shot acc. | 3-shot group fallback | 5-shot acc. | 5-shot group fallback |
|---|---|---|---|---|---|---|
| ImageNet features + NC | 0.376 ± 0.009 | 0.000 | 0.397 ± 0.009 | 0.000 | 0.404 ± 0.008 | 0.000 |
| ImageNet features + LogReg | 0.380 ± 0.009 | 0.000 | 0.398 ± 0.009 | 0.000 | 0.406 ± 0.009 | 0.000 |
| CE on base classes + NC | 0.430 ± 0.009 | 0.000 | 0.435 ± 0.009 | 0.000 | 0.433 ± 0.009 | 0.000 |
| ProtoNet (λ=0) | 0.437 ± 0.009 | 0.000 | 0.443 ± 0.009 | 0.000 | 0.442 ± 0.008 | 0.000 |
| Ours: ProtoNet + SupCon | 0.397 ± 0.009 | 0.000 | 0.398 ± 0.008 | 0.000 | 0.405 ± 0.008 | 0.000 |

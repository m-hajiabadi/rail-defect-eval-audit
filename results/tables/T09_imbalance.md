**Class-imbalance handling for the CE baseline (folds 0-2)**

| ResNet-50 training | Folds | Macro-F1 | Balanced acc. | Recall Joints | Recall Shellings | Recall Spallings |
|---|---|---|---|---|---|---|
| Class-weighted CE (main setting) | 3 | 0.442 | 0.479 | 0.000 | 0.594 | 0.055 |
| Unweighted CE | 3 | 0.450 | 0.431 | 0.000 | 0.145 | 0.195 |
| sqrt class weights | 3 | 0.512 | 0.484 | 0.000 | 0.391 | 0.230 |
| Focal loss (γ=2) | 3 | 0.452 | 0.443 | 0.000 | 0.348 | 0.075 |
| Class-balanced sampling | 3 | 0.508 | 0.512 | 0.000 | 0.594 | 0.235 |

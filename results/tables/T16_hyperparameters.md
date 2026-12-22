**Implementation details and hyper-parameters**

| Item | Setting |
|---|---|
| Input | 224×224 RGB, ImageNet normalisation (all models) |
| Grouping | near-duplicate frames (verified phase correlation) + frames of the same video at most 12 frames apart (camera-motion estimate: no shared rail beyond ~12 frames) |
| Cross-validation | 5-fold StratifiedGroupKFold on these groups; 1/8 of training groups = validation; leave-one-video-out as a second protocol; Cracks, Grooves (one location each) are always in training and never tested |
| Augmentation (train) | random resized crop (scale 0.6-1), h/v flip, rotation ±10°, brightness/contrast ±0.2, saturation ±0.1, Gaussian blur p=0.2 |
| CE models: optimiser | AdamW, lr 0.0001 (backbone) / 0.001 (head), weight decay 0.01, warm-up 5% + cosine |
| CE models: schedule | 20 epochs, batch 32, mixed precision, grad-clip 5.0, class-weighted CE (balanced), best epoch by val macro-F1 |
| Ours: embedding | MLP 512-128, metric sqeuclidean |
| Ours: episodes | 2000 episodes, N = all training classes, K=5, Q=10 per class, support/query from different near-duplicate groups |
| Ours: loss | L_proto + λ·L_SupCon on all episode embeddings; λ=0.1, τ=0.1 (selected on validation) |
| Ours: optimiser | AdamW, lr 0.0001 / 0.001, wd 0.01, warm-up + cosine, best checkpoint by val macro-F1 (every 200 episodes) |
| GFSL evaluation | novel = Joints, Shellings, Spallings; K ∈ {1,3,5}; 10 random draws of the K shots per fold |
| Episodes evaluation | 3-way, Q=5, 1000 episodes per fold, mean ± 95% CI |
| YOLO-cls | Ultralytics default recipe, 20 epochs, imgsz 224, batch 32 |

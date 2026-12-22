"""Default hyper-parameters of every run type (torch-free, used by the engines and the tables)."""

SUP_DEFAULT = dict(
    kind="sup", model="resnet50", pretrained=True, loss="wce", sampler="random", epochs=20, min_steps=0,
    batch_size=32, lr_backbone=1e-4, lr_head=1e-3, weight_decay=0.01, warmup_frac=0.05, aug="std",
    grad_clip=5.0, train_classes=None, kshot=None, novel_kshot=None, extras=(), extras_folds=(0, 1, 2, 3, 4),
    ckpt_folds=(), post=None, gfsl_K=(1, 3, 5), draws=10, ep_N=3, ep_K=(1, 3, 5), ep_Q=5, n_episodes=1000,
    seed=0,
)

PROTO_DEFAULT = dict(
    kind="proto", mode="full", backbone="resnet50", pretrained=True, emb_dim=128, hidden=512,
    metric="sqeuclidean", lam=0.5, tau=0.1, scope="all", w_cls=1.0, supcon_head=False,
    episodes=2000, n_way=0, k_shot=5, q_query=10, lr_backbone=1e-4, lr_head=1e-3, weight_decay=0.01,
    warmup_frac=0.05, aug="std", val_every=200, group_disjoint=True, grad_clip=5.0,
    gfsl_K=(1, 3, 5), draws=10, ep_N=3, ep_K=(1, 3, 5), ep_Q=5, n_episodes=1000, kshot=None,
    extras=(), extras_folds=(0, 1, 2, 3, 4), ckpt_folds=(), seed=0,
)

FROZEN_DEFAULT = dict(kind="frozen", backbone="resnet50", method="nc", gfsl_K=(1, 3, 5), draws=10, ep_N=3,
                      ep_K=(1, 3, 5), ep_Q=5, n_episodes=1000, seed=0)

YOLO_DEFAULT = dict(kind="yolo", weights="yolo11s-cls.pt", epochs=20, imgsz=224, batch=32, seed=0)

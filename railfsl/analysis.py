"""E8 embedding-space analysis and E9 computational efficiency."""
from __future__ import annotations

import time

import numpy as np

from .common import find_run, log, save_json

EMBED_SOURCES = [  # label, run name
    ("ImageNet features (frozen)", "frozen-nc"),
    ("CE ResNet-50 (penultimate)", "sup-resnet50"),
    ("ProtoNet (λ=0)", "protonet-full"),
    ("Ours (ProtoNet + SupCon)", "ours-full"),
]


def _nn_acc_group_excluded(X, y, g):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    S = Xn @ Xn.T
    same_group = g[:, None] == g[None, :]
    S[same_group] = -np.inf  # never match a frame of the same near-duplicate group (incl. itself)
    nn = S.argmax(1)
    ok = np.isfinite(S.max(1))
    return float((y[nn][ok] == y[ok]).mean()) if ok.any() else None


def run_embed(ctx, args):
    from sklearn.manifold import TSNE
    from sklearn.metrics import davies_bouldin_score, silhouette_score

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .data import Index

    index = Index(ctx)
    out_dir = ctx.analysis_dir / "embedding"
    out_dir.mkdir(parents=True, exist_ok=True)
    res, panels = {}, []
    for label, run in EMBED_SOURCES:
        d = find_run(ctx, run, need="emb_test.npz")
        if d is None:
            log(f"  (skip {label}: no emb_test.npz for '{run}' fold 0)")
            continue
        z = np.load(d / "emb_test.npz")
        X, y, g = z["emb"].astype(np.float32), z["y"], z["groups"]
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        r = {"n": int(len(y)), "dim": int(X.shape[1])}
        if len(np.unique(y)) > 1:
            r["silhouette_cosine"] = float(silhouette_score(Xn, y, metric="cosine"))
            r["davies_bouldin"] = float(davies_bouldin_score(Xn, y))
        r["nn1_accuracy_other_groups"] = _nn_acc_group_excluded(X, y, g)
        res[label] = r
        perp = min(30, max(5, len(y) // 10))
        T = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(Xn)
        panels.append((label, T, y))
        log(f"  {label}: silhouette {r.get('silhouette_cosine')}, DB {r.get('davies_bouldin')}, "
            f"1-NN (other groups) {r['nn1_accuracy_other_groups']}")
    save_json(res, out_dir / "embedding_metrics.json")
    if panels:
        n = len(panels)
        cols = min(2, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.3 * rows))
        axes = np.atleast_1d(axes).ravel()
        cmap = plt.get_cmap("tab10")
        for ax, (label, T, y) in zip(axes, panels):
            for c in np.unique(y):
                m = y == c
                ax.scatter(T[m, 0], T[m, 1], s=6 if m.sum() > 50 else 22, color=cmap(int(c) % 10),
                           label=index.classes[int(c)], alpha=0.75, edgecolors="none")
            ax.set_title(label, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes[len(panels):]:
            ax.axis("off")
        axes[0].legend(fontsize=7, markerscale=2, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / "tsne.png", dpi=300)
        fig.savefig(out_dir / "tsne.pdf")
        plt.close(fig)
    log(f"Embedding analysis done -> {out_dir}")


# --------------------------------------------------------------------------- #
# Efficiency
# --------------------------------------------------------------------------- #
EFF_MODELS = ["mobilenet_v3_large", "resnet50", "densenet121", "efficientnet_b4", "convnext_tiny", "swin_t",
              "vgg19", "vit_b_16", "lrnet", "ours"]


def _flops(model, x):
    try:
        import torch
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        return float(fc.get_total_flops())
    except Exception as ex:  # older torch / unsupported op
        log(f"    FLOP counting failed: {ex}")
        return None


def _latency(model, x, device, n_warm=10, n_rep=50, amp=False):
    import torch

    from .engine_common import autocast

    ctx_amp = autocast(device) if amp else torch.no_grad()
    with torch.no_grad():
        for _ in range(n_warm):
            with ctx_amp:
                model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            with ctx_amp:
                model(x)
        if device == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_rep


def run_efficiency(ctx, args):
    import torch

    from .models import PRETTY, ProtoNet, build_classifier, count_params

    out_dir = ctx.analysis_dir / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = args.models.split(",") if getattr(args, "models", None) else list(EFF_MODELS)
    if ctx.smoke:
        names = ["resnet50", "ours"]
    S = ctx.img_size
    rows = []
    for name in names:
        try:
            if name == "ours":
                m = ProtoNet("resnet50", 128, 512, pretrained=False)
                label = "Ours (ResNet-50 + 128-d head)"
            else:
                m = build_classifier(name, 7, pretrained=False)
                label = PRETTY.get(name, name)
            m.eval()
            r = {"model": label, "params_M": count_params(m) / 1e6}
            fl = _flops(m, torch.randn(1, 3, S, S))
            r["GFLOPs"] = fl / 1e9 if fl else None
            rc = _latency(m, torch.randn(1, 3, S, S), "cpu", n_warm=2, n_rep=3 if ctx.smoke else 10)
            r["cpu_latency_ms_b1"] = 1000 * rc
            if ctx.device == "cuda":
                mg = m.to("cuda")
                x1 = torch.randn(1, 3, S, S, device="cuda")
                r["gpu_latency_ms_b1_fp32"] = 1000 * _latency(mg, x1, "cuda")
                r["gpu_latency_ms_b1_amp"] = 1000 * _latency(mg, x1, "cuda", amp=True)
                xb = torch.randn(64, 3, S, S, device="cuda")
                t = _latency(mg, xb, "cuda", n_warm=3, n_rep=10, amp=True)
                r["gpu_throughput_img_s_b64_amp"] = 64 / t
                m = mg.cpu()
                torch.cuda.empty_cache()
            rows.append(r)
            log(f"  {label}: {r['params_M']:.1f} M params, {r.get('GFLOPs')} GFLOPs, "
                f"GPU b1 {r.get('gpu_latency_ms_b1_amp', float('nan')):.1f} ms (AMP)")
        except Exception as ex:
            log(f"  efficiency for {name} failed: {ex!r}")
    # YOLO classification models (optional)
    for w in ("yolo11s-cls.pt", "yolov8s-cls.pt"):
        if ctx.smoke:
            break
        try:
            from ultralytics import YOLO

            ym = YOLO(w).model.float().eval()
            r = {"model": w.replace(".pt", ""), "params_M": count_params(ym) / 1e6}
            fl = _flops(ym, torch.randn(1, 3, S, S))
            r["GFLOPs"] = fl / 1e9 if fl else None
            r["cpu_latency_ms_b1"] = 1000 * _latency(ym, torch.randn(1, 3, S, S), "cpu", 2, 10)
            if ctx.device == "cuda":
                yg = ym.to("cuda")
                r["gpu_latency_ms_b1_fp32"] = 1000 * _latency(yg, torch.randn(1, 3, S, S, device="cuda"), "cuda")
                r["gpu_latency_ms_b1_amp"] = 1000 * _latency(yg, torch.randn(1, 3, S, S, device="cuda"), "cuda", amp=True)
                r["gpu_throughput_img_s_b64_amp"] = 64 / _latency(yg, torch.randn(64, 3, S, S, device="cuda"), "cuda", 3, 10, True)
            rows.append(r)
        except Exception as ex:
            log(f"  (YOLO efficiency skipped for {w}: {ex!r})")
    import pandas as pd

    from .common import env_info

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "efficiency.csv", index=False)
    save_json({"rows": rows, "env": env_info(), "img_size": S}, out_dir / "efficiency.json")
    log("\n" + df.to_string(index=False))

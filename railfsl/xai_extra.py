"""E7b - further attribution methods, checked with the same tests as E7 (railfsl.xai).

Reviewer question: are the Grad-CAM findings specific to Grad-CAM? This module explains exactly the same
fold-0 test images (read from analysis/xai/xai.json) for the same models with

  * Grad-CAM               (re-computed here, so that all rows of the table come from one run)
  * LayerCAM               (Jiang et al., 2021): positive-gradient-weighted activations, per location
  * Score-CAM              (Wang et al., 2020): gradient-free; activation maps used as masks of the input
  * GradientSHAP           (expected gradients; Lundberg & Lee 2017 / Erion et al. 2021): a SHAP-family method for
                           networks, attribution of the class logit to input pixels, positive part, smoothed

and verifies every map with deletion / insertion AUC (against random and centre maps, paired Wilcoxon tests over
images), the model-randomisation sanity check, and the agreement between the methods.
Nothing is trained; the fold-0 checkpoints of the earlier plans are needed (as for `xai`).
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from .common import log, save_json
from .data import Index, build_or_load_cache, load_split
from .tensors import MEM_FMT, ImageStore
from .xai import MODELS, _Hook, baseline_maps, compute_cam, deletion_insertion, load_scorer, randomize_last_stage

METHOD_LABEL = {"gradcam": "Grad-CAM", "layercam": "LayerCAM", "scorecam": "Score-CAM", "gradshap": "GradientSHAP"}


def _norm01(cam: torch.Tensor) -> torch.Tensor:
    mn = cam.flatten(1).min(1)[0].view(-1, 1, 1)
    mx = cam.flatten(1).max(1)[0].view(-1, 1, 1)
    return ((cam - mn) / (mx - mn + 1e-8)).detach()


def layercam(scorer, layer, x, targets):
    hook = _Hook(layer)
    try:
        scorer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            lg = scorer(x)
            lg.gather(1, targets.view(-1, 1)).sum().backward()
        A, G = hook.acts.detach().float(), hook.grads.detach().float()
    finally:
        hook.remove()
    cam = F.relu((F.relu(G) * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    return _norm01(cam)


@torch.no_grad()
def scorecam(scorer, layer, x, targets, topk=128, chunk=64):
    """Score-CAM with the `topk` activation channels of highest spatial variance (all channels if topk >= C).
    Weights = softmax over the class logits obtained with the input masked by each (up-sampled, normalised) channel."""
    hook = _Hook(layer)
    try:
        scorer(x)
        A = hook.acts.detach().float()
    finally:
        hook.remove()
    B, K = A.shape[:2]
    H, W = x.shape[-2:]
    out = []
    for b in range(B):
        k = min(int(topk), K)
        idx = A[b].flatten(1).std(1).topk(k).indices
        m = F.interpolate(A[b][idx].unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0]
        mn = m.flatten(1).min(1)[0].view(-1, 1, 1)
        mx = m.flatten(1).max(1)[0].view(-1, 1, 1)
        m = (m - mn) / (mx - mn + 1e-8)
        t = int(targets[b])
        sc = []
        for s in range(0, k, chunk):
            xm = (x[b:b + 1] * m[s:s + chunk].unsqueeze(1)).contiguous(memory_format=MEM_FMT)
            sc.append(scorer(xm)[:, t].float())
        w = torch.softmax(torch.cat(sc), 0)
        out.append(F.relu((w.view(-1, 1, 1) * m).sum(0)))
    return _norm01(torch.stack(out))


def gradshap(scorer, x, targets, pool, n_samples=50, noise=0.1, smooth=11):
    """GradientSHAP / expected gradients. Baselines are random images of `pool` (normalised, same distribution as
    the data); attribution = mean over samples of (x - baseline) * d logit / d input at a random point of the
    straight path from the baseline to x (+ Gaussian noise). Channels are summed, the positive part is kept
    (evidence for the class) and smoothed with a box filter."""
    dt = next(scorer.parameters()).dtype
    outs = []
    for b in range(x.shape[0]):
        xb = x[b:b + 1].to(dt)
        base = pool[torch.randint(0, pool.shape[0], (n_samples,), device=x.device)].to(dt)
        alpha = torch.rand(n_samples, 1, 1, 1, device=x.device, dtype=dt)
        z = (base + alpha * (xb - base) + noise * torch.randn_like(base)).detach().requires_grad_(True)
        scorer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            lg = scorer(z)[:, int(targets[b])]
            g, = torch.autograd.grad(lg.sum(), z)
        outs.append(((xb - base) * g).mean(0).sum(0).float())
    a = F.relu(torch.stack(outs)).unsqueeze(1)
    a = F.avg_pool2d(a, smooth, stride=1, padding=smooth // 2)
    return _norm01(a.squeeze(1))


def _pool8(m):
    return F.avg_pool2d(m.unsqueeze(1), 8).flatten(1).cpu().numpy()


def run_xai_extra(ctx, args):
    from scipy.stats import spearmanr, wilcoxon

    torch.manual_seed(0)
    index = Index(ctx)
    store = ImageStore(build_or_load_cache(ctx, index), ctx.device, on_gpu=ctx.data_on_gpu)
    xj = ctx.analysis_dir / "xai" / "xai.json"
    if not xj.exists():
        log("analysis/xai/xai.json not found: run `xai` first (it selects the images that are explained).")
        return
    rel = json.loads(xj.read_text())["images"]
    pos = {r: i for i, r in enumerate(index.relpaths)}
    sel = np.asarray([pos[r] for r in rel if r in pos])
    lim = int(getattr(args, "limit", 0) or 0)
    if lim and lim < len(sel):
        sel = sel[np.linspace(0, len(sel) - 1, lim).round().astype(int)]
    N = len(sel)
    C = len(index.classes)
    scorers = {}
    for label, run, kind, arch in MODELS:
        sc = load_scorer(ctx, run, kind, arch, C)
        if sc is None:
            log(f"  (skip {label}: no fold-0 checkpoint for run '{run}')")
            continue
        scorers[label] = (sc, arch)
    if not scorers:
        log("No checkpoints found.")
        return
    split = load_split(ctx, "group", 0)
    te = np.asarray(split["test"])
    rng = np.random.default_rng(0)
    pool_idx = rng.choice(te, size=min(128, len(te)), replace=False)
    pool = store.batch(pool_idx)
    targets_all = torch.as_tensor(index.labels[sel], device=ctx.device)
    out_dir = ctx.analysis_dir / "xai_extra"
    out_dir.mkdir(parents=True, exist_ok=True)
    topk, n_samples = int(args.topk), int(args.n_samples)
    steps = 5 if ctx.smoke else 20
    bs = 4
    fns = {
        "gradcam": lambda s, l, x, t: compute_cam(s, l, x, t, "gradcam"),
        "layercam": layercam,
        "scorecam": lambda s, l, x, t: scorecam(s, l, x, t, topk=topk),
        "gradshap": lambda s, l, x, t: gradshap(s, x, t, pool, n_samples=n_samples),
    }
    log(f"  explaining {N} images, {len(scorers)} models, methods: {', '.join(fns)} "
        f"(Score-CAM top-{topk} channels, GradientSHAP {n_samples} samples)")
    results, keep = {}, {}
    for label, (sc, arch) in scorers.items():
        layer = sc.cam_target(arch)
        sc_r = randomize_last_stage(sc, arch)
        layer_r = sc_r.cam_target(arch)
        maps, maps_r = {}, {}
        for name, fn in fns.items():
            M, Mr = [], []
            for s in range(0, N, bs):
                x = store.batch(sel[s: s + bs])
                t = targets_all[s: s + bs]
                M.append(fn(sc, layer, x, t))
                Mr.append(fn(sc_r, layer_r, x, t))
            maps[name], maps_r[name] = torch.cat(M), torch.cat(Mr)
            log(f"    {label}: {METHOD_LABEL[name]} done")
        del sc_r
        maps["random"] = baseline_maps("random", N, store.size, store.size, ctx.device)
        maps["center"] = baseline_maps("center", N, store.size, store.size, ctx.device)
        dele, ins = {}, {}
        for name, Mx in maps.items():
            d_, i_ = [], []
            for s in range(0, N, bs):
                r = deletion_insertion(sc, store, store.raw(sel[s: s + bs]), Mx[s: s + bs],
                                       targets_all[s: s + bs], steps=steps)
                d_.append(r["deletion"][0])
                i_.append(r["insertion"][0])
            dele[name], ins[name] = np.concatenate(d_), np.concatenate(i_)
        res = {}
        for name in fns:
            e = {"deletion_auc": float(dele[name].mean()), "insertion_auc": float(ins[name].mean())}
            for base in ("random", "center"):
                for mode, arr, alt in (("deletion", dele, "less"), ("insertion", ins, "greater")):
                    diff = arr[name] - arr[base]
                    better = float(np.mean(diff < 0 if mode == "deletion" else diff > 0))
                    try:
                        p = float(wilcoxon(diff, alternative=alt).pvalue)
                    except ValueError:  # all differences zero
                        p = float("nan")
                    e[f"{mode}_vs_{base}"] = {"frac_images_better": better, "wilcoxon_p": p}
            rr = []
            for u, v in zip(_pool8(maps[name]), _pool8(maps_r[name])):
                rho = spearmanr(u, v)[0]
                rr.append(0.0 if np.isnan(rho) else float(rho))
            e["sanity_spearman_vs_randomized"] = {"mean": float(np.mean(rr)), "std": float(np.std(rr))}
            res[name] = e
        for name in ("random", "center"):
            res[name] = {"deletion_auc": float(dele[name].mean()), "insertion_auc": float(ins[name].mean())}
        names = list(fns)
        agree = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                rho = [spearmanr(u, v)[0] for u, v in zip(_pool8(maps[a]), _pool8(maps[b]))]
                agree[f"{a}|{b}"] = float(np.nanmean(rho))
        res["agreement_spearman"] = agree
        results[label] = res
        keep[label] = {n: maps[n].cpu().numpy() for n in fns}
        log(f"  {label}: " + " | ".join(
            f"{METHOD_LABEL[n]} del {res[n]['deletion_auc']:.3f} ins {res[n]['insertion_auc']:.3f} "
            f"san {res[n]['sanity_spearman_vs_randomized']['mean']:.2f}" for n in fns)
            + f" | random del {res['random']['deletion_auc']:.3f} ins {res['random']['insertion_auc']:.3f}"
            f" | centre del {res['center']['deletion_auc']:.3f} ins {res['center']['insertion_auc']:.3f}")
    save_json({"n_images": int(N), "images": [index.relpaths[i] for i in sel], "score_cam_topk": topk,
               "gradshap_samples": n_samples, "results": results}, out_dir / "xai_extra.json")
    _write_table(out_dir, results)
    _figure(out_dir, index, store, sel, keep)
    log(f"XAI-extra done -> {out_dir}")


def _write_table(out_dir, results):
    import pandas as pd

    rows = []
    for label, res in results.items():
        for name in ("gradcam", "layercam", "scorecam", "gradshap", "random", "center"):
            r = res[name]
            row = {"Model": label, "Map": METHOD_LABEL.get(name, {"random": "Random map", "center": "Centre prior"}.get(name)),
                   "Deletion AUC (lower=better)": round(r["deletion_auc"], 3),
                   "Insertion AUC (higher=better)": round(r["insertion_auc"], 3)}
            if name in METHOD_LABEL:
                row["Deletion: images better than random"] = round(r["deletion_vs_random"]["frac_images_better"], 2)
                row["Deletion p vs random"] = round(r["deletion_vs_random"]["wilcoxon_p"], 4)
                row["Insertion: images better than random"] = round(r["insertion_vs_random"]["frac_images_better"], 2)
                row["Insertion p vs random"] = round(r["insertion_vs_random"]["wilcoxon_p"], 4)
                row["Sanity rho (lower=better)"] = round(r["sanity_spearman_vs_randomized"]["mean"], 3)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "T13b_xai_extra.csv", index=False)
    try:
        md = df.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        md = df.to_string(index=False)
    (out_dir / "T13b_xai_extra.md").write_text(md)
    ag = [{"Model": lab, **res["agreement_spearman"]} for lab, res in results.items()]
    pd.DataFrame(ag).to_csv(out_dir / "T13c_method_agreement.csv", index=False)


def _figure(out_dir, index, store, sel, keep):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labs = [l for l in ("CE ResNet-50", "Ours ResNet-50") if l in keep] or list(keep)[:2]
    names = ["gradcam", "layercam", "scorecam", "gradshap"]
    labels = index.labels
    first = []
    for c in range(len(index.classes)):
        js = [j for j, i in enumerate(sel) if labels[i] == c]
        if js:
            first.append(js[0])
    if not first:
        return
    cols = [(lab, n) for lab in labs for n in names]
    fig, axes = plt.subplots(len(first), 1 + len(cols), figsize=(1.5 * (1 + len(cols)), 1.5 * len(first)))
    axes = np.atleast_2d(axes)
    for r, j in enumerate(first):
        img = store.raw([sel[j]])[0].permute(1, 2, 0).cpu().numpy()
        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(index.classes[labels[sel[j]]], fontsize=7)
        for k, (lab, n) in enumerate(cols, start=1):
            axes[r, k].imshow(img)
            axes[r, k].imshow(keep[lab][n][j], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            if r == 0:
                axes[r, k].set_title(f"{lab}\n{METHOD_LABEL[n]}", fontsize=5)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
    axes[0, 0].set_title("Input", fontsize=6)
    fig.tight_layout()
    fig.savefig(out_dir / "cam_grid_extra.png", dpi=200)
    plt.close(fig)

"""E7 - Explainability *with verification*.

For the fold-0 test images, Grad-CAM and Grad-CAM++ maps are computed for the
supervised CE models and for the prototype models (target = logit of the
class, i.e. the negative distance to its prototype). The maps are then
verified quantitatively, without any manual annotation:

  * Deletion / insertion AUC (Petsiuk et al., BMVC 2018): remove (insert) the
    most salient pixels first and track the class probability; compared with
    random and centre-prior maps.
  * Model-randomisation sanity check (Adebayo et al., NeurIPS 2018): the
    maps must change when the last stage of the network is re-initialised
    (low Spearman correlation = the explanation depends on learned weights).
  * Optional pointing game / energy-in-box if the authors provide a few
    bounding boxes (CSV: relpath,x1,y1,x2,y2 in original pixels).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import find_run, log, save_json
from .data import Index, build_or_load_cache, load_split
from .models import ProtoNet, build_classifier, cam_layer
from .tensors import MEM_FMT, ImageStore, gaussian_blur_batch

MODELS = [  # (label, run name, kind, architecture)
    ("CE ResNet-50", "sup-resnet50", "sup", "resnet50"),
    ("CE DenseNet-121", "sup-densenet121", "sup", "densenet121"),
    ("ProtoNet ResNet-50", "protonet-full", "proto", "resnet50"),
    ("Ours ResNet-50", "ours-full", "proto", "resnet50"),
]


class _Hook:
    def __init__(self, layer):
        self.acts = self.grads = None
        self.h = layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        self.acts = o
        if o.requires_grad:
            o.register_hook(self._bwd)

    def _bwd(self, g):
        self.grads = g

    def remove(self):
        self.h.remove()


class Scorer(nn.Module):
    """Maps a normalised image batch to 7 class logits (CE or prototype)."""

    def __init__(self, kind, model, protos=None):
        super().__init__()
        self.kind, self.model = kind, model
        if protos is not None:
            self.register_buffer("valid", ~torch.isnan(protos).any(1))
            self.register_buffer("protos", torch.nan_to_num(protos, nan=0.0))

    def forward(self, x):
        if self.kind == "sup":
            return self.model(x).float()
        lg = self.model.logits(self.model(x).float(), self.protos)
        return lg.masked_fill(~self.valid.unsqueeze(0), -1e4)

    def cam_target(self, arch):
        return cam_layer(self.model if self.kind == "sup" else self.model.backbone, arch)


def load_scorer(ctx, run_name, kind, arch, n_classes):
    d = find_run(ctx, run_name, need="model.pt")
    if d is None:
        return None
    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    if kind == "sup":
        m = build_classifier(arch, ck["n_out"], pretrained=False)
        m.load_state_dict(ck["state_dict"])
        if ck["n_out"] != n_classes:
            return None
        sc = Scorer("sup", m)
    else:
        cfg = ck["cfg"]
        m = ProtoNet(cfg["backbone"], cfg["emb_dim"], cfg["hidden"], False, cfg["metric"], cfg["supcon_head"])
        m.load_state_dict(ck["state_dict"])
        sc = Scorer("proto", m, ck["protos"].float())
    return sc.to(ctx.device).eval()


def compute_cam(scorer, layer, x, targets, method="gradcam"):
    hook = _Hook(layer)
    try:
        scorer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            lg = scorer(x)
            lg.gather(1, targets.view(-1, 1)).sum().backward()
        A, G = hook.acts.detach().float(), hook.grads.detach().float()
    finally:
        hook.remove()
    if method == "gradcam":
        w = G.mean(dim=(2, 3), keepdim=True)
    else:  # Grad-CAM++
        g2, g3 = G ** 2, G ** 3
        alpha = g2 / (2 * g2 + A.sum(dim=(2, 3), keepdim=True) * g3 + 1e-7)
        alpha = torch.where(G != 0, alpha, torch.zeros_like(alpha))
        w = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
    cam = F.relu((w * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    mn = cam.flatten(1).min(1)[0].view(-1, 1, 1)
    mx = cam.flatten(1).max(1)[0].view(-1, 1, 1)
    return ((cam - mn) / (mx - mn + 1e-8)).detach()


def baseline_maps(kind, n, H, W, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "random":
        m = torch.rand(n, 1, 7, 7, generator=g)
        return F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False).squeeze(1).to(device)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    c = torch.exp(-(xx ** 2 + yy ** 2) / (2 * 0.35 ** 2))
    return c.expand(n, H, W).clone().to(device)


@torch.no_grad()
def deletion_insertion(scorer, store, x01, sal, targets, steps=20):
    B, _, H, W = x01.shape
    order = torch.argsort(sal.view(B, -1), dim=1, descending=True)
    blurred = gaussian_blur_batch(x01, torch.full((B,), 8.0, device=x01.device))
    curves = {"deletion": [], "insertion": []}
    for k in range(steps + 1):
        n = int(round(k / steps * H * W))
        mask = torch.zeros(B, H * W, device=x01.device)
        if n > 0:
            mask.scatter_(1, order[:, :n], 1.0)
        mask = mask.view(B, 1, H, W)
        for mode in ("deletion", "insertion"):
            xk = x01 * (1 - mask) + blurred * mask if mode == "deletion" else blurred * (1 - mask) + x01 * mask
            p = torch.softmax(scorer(store.normalize(xk).contiguous(memory_format=MEM_FMT)), 1)
            curves[mode].append(p.gather(1, targets.view(-1, 1)).squeeze(1))
    out = {}
    for mode in curves:
        c = torch.stack(curves[mode], 1)  # [B, steps+1]
        auc = torch.trapezoid(c, dx=1.0 / steps, dim=1)
        out[mode] = (auc.cpu().numpy(), c.cpu().numpy())
    return out


def randomize_last_stage(scorer, arch):
    s2 = copy.deepcopy(scorer)
    layer = s2.cam_target(arch)
    torch.manual_seed(123)
    for m in layer.modules():
        if hasattr(m, "reset_parameters") and m is not layer:
            m.reset_parameters()
    if s2.kind == "proto":
        for m in s2.model.head.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    return s2.eval()


def run_xai(ctx, args):
    from scipy.stats import spearmanr

    index = Index(ctx)
    store = ImageStore(build_or_load_cache(ctx, index), ctx.device, on_gpu=ctx.data_on_gpu)
    split = load_split(ctx, "group", 0)
    C = len(index.classes)
    out_dir = ctx.analysis_dir / "xai"
    out_dir.mkdir(parents=True, exist_ok=True)
    scorers = {}
    for label, run, kind, arch in MODELS:
        sc = load_scorer(ctx, run, kind, arch, C)
        if sc is None:
            log(f"  (skip {label}: no fold-0 checkpoint found for run '{run}')")
            continue
        scorers[label] = (sc, arch)
    if not scorers:
        log("No checkpoints found. Run the sup_main and proto_full plans first.")
        return
    te = np.asarray(split["test"])
    labels = index.labels
    # images correctly classified by every loaded model, up to n per class
    correct = np.ones(len(te), bool)
    with torch.no_grad():
        for label, (sc, _) in scorers.items():
            preds = []
            for s in range(0, len(te), 128):
                preds.append(sc(store.batch(te[s: s + 128])).argmax(1).cpu())
            correct &= torch.cat(preds).numpy() == labels[te]
    n_per = 3 if ctx.smoke else args.n_per_class
    rng = np.random.default_rng(0)
    sel = []
    for c in range(C):
        cand = te[(labels[te] == c) & correct]
        if len(cand) == 0:
            continue
        sel += list(rng.choice(cand, size=min(n_per, len(cand)), replace=False))
    sel = np.asarray(sorted(sel))
    log(f"  explaining {len(sel)} test images (correct for all {len(scorers)} models)")
    import pandas as pd

    pd.DataFrame({"relpath": [index.relpaths[i] for i in sel], "class": [index.classes[labels[i]] for i in sel],
                  "x1": "", "y1": "", "x2": "", "y2": ""}).to_csv(out_dir / "to_annotate_boxes.csv", index=False)
    targets_all = torch.as_tensor(labels[sel], device=ctx.device)
    results, cams_keep = {}, {}
    bs = 8
    for label, (sc, arch) in scorers.items():
        layer = sc.cam_target(arch)
        res = {}
        maps = {"gradcam": [], "gradcam++": []}
        for s in range(0, len(sel), bs):
            x = store.batch(sel[s: s + bs])
            t = targets_all[s: s + bs]
            for meth in maps:
                maps[meth].append(compute_cam(sc, layer, x, t, meth))
        maps = {k: torch.cat(v) for k, v in maps.items()}
        maps["random"] = baseline_maps("random", len(sel), store.size, store.size, ctx.device)
        maps["center"] = baseline_maps("center", len(sel), store.size, store.size, ctx.device)
        for meth, M in maps.items():
            dels, inss, dc, ic = [], [], [], []
            for s in range(0, len(sel), bs):
                r = deletion_insertion(sc, store, store.raw(sel[s: s + bs]), M[s: s + bs], targets_all[s: s + bs],
                                       steps=5 if ctx.smoke else 20)
                dels.append(r["deletion"][0])
                inss.append(r["insertion"][0])
                dc.append(r["deletion"][1])
                ic.append(r["insertion"][1])
            res[meth] = {"deletion_auc": float(np.mean(np.concatenate(dels))),
                         "insertion_auc": float(np.mean(np.concatenate(inss))),
                         "deletion_curve": np.concatenate(dc).mean(0).tolist(),
                         "insertion_curve": np.concatenate(ic).mean(0).tolist()}
        # sanity check: randomise the last stage and compare Grad-CAM maps
        sc_r = randomize_last_stage(sc, arch)
        layer_r = sc_r.cam_target(arch)
        rr = []
        for s in range(0, len(sel), bs):
            m_r = compute_cam(sc_r, layer_r, store.batch(sel[s: s + bs]), targets_all[s: s + bs], "gradcam")
            a = F.avg_pool2d(maps["gradcam"][s: s + bs].unsqueeze(1), 8).flatten(1).cpu().numpy()
            b = F.avg_pool2d(m_r.unsqueeze(1), 8).flatten(1).cpu().numpy()
            for u, v in zip(a, b):
                rho = spearmanr(u, v)[0]
                rr.append(0.0 if np.isnan(rho) else float(rho))
        res["sanity_spearman_vs_randomized"] = {"mean": float(np.mean(rr)), "std": float(np.std(rr))}
        del sc_r
        results[label] = res
        cams_keep[label] = {k: maps[k].cpu().numpy() for k in ("gradcam", "gradcam++")}
        log(f"  {label}: deletion AUC (lower=better) GradCAM {res['gradcam']['deletion_auc']:.3f} / "
            f"random {res['random']['deletion_auc']:.3f}; insertion AUC (higher=better) GradCAM "
            f"{res['gradcam']['insertion_auc']:.3f} / random {res['random']['insertion_auc']:.3f}; "
            f"sanity rho {res['sanity_spearman_vs_randomized']['mean']:.2f}")
    # optional pointing game
    if getattr(args, "boxes", None):
        results["pointing_game"] = pointing_game(index, sel, cams_keep, args.boxes, store.size)
    save_json({"n_images": int(len(sel)), "images": [index.relpaths[i] for i in sel], "results": results},
              out_dir / "xai.json")
    np.savez_compressed(out_dir / "cams.npz", idx=sel, **{f"{lab}|{m}": v.astype(np.float16)
                                                         for lab, d in cams_keep.items() for m, v in d.items()})
    make_xai_figures(out_dir, index, store, sel, cams_keep, results)
    log(f"XAI done -> {out_dir}")


def pointing_game(index, sel, cams, boxes_csv, size):
    import pandas as pd

    df = pd.read_csv(boxes_csv).dropna()
    boxes = {}
    for _, r in df.iterrows():
        boxes.setdefault(r["relpath"], []).append((float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])))
    w = index.df["width"].to_numpy()
    h = index.df["height"].to_numpy()
    out = {}
    for lab, d in cams.items():
        for meth, M in d.items():
            hits, energy = [], []
            for j, i in enumerate(sel):
                bl = boxes.get(index.relpaths[i])
                if not bl:
                    continue
                sx, sy = size / w[i], size / h[i]
                m = M[j]
                yy, xx = np.unravel_index(np.argmax(m), m.shape)
                inside = np.zeros_like(m, bool)
                hit = False
                for (x1, y1, x2, y2) in bl:
                    X1, Y1, X2, Y2 = int(x1 * sx), int(y1 * sy), int(np.ceil(x2 * sx)), int(np.ceil(y2 * sy))
                    inside[max(0, Y1):Y2, max(0, X1):X2] = True
                    hit |= (X1 - 7 <= xx <= X2 + 7) and (Y1 - 7 <= yy <= Y2 + 7)
                hits.append(hit)
                energy.append(float(m[inside].sum() / (m.sum() + 1e-8)))
            if hits:
                out[f"{lab}|{meth}"] = {"n": len(hits), "pointing_accuracy": float(np.mean(hits)),
                                        "energy_in_box": float(np.mean(energy))}
    return out


def make_xai_figures(out_dir, index, store, sel, cams, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = index.labels
    labs = list(cams.keys())
    cols = [(lab, m) for lab in labs for m in ("gradcam", "gradcam++")]
    first = []
    for c in range(len(index.classes)):
        js = [j for j, i in enumerate(sel) if labels[i] == c]
        if js:
            first.append(js[0])
    if first:
        fig, axes = plt.subplots(len(first), 1 + len(cols), figsize=(1.6 * (1 + len(cols)), 1.6 * len(first)))
        axes = np.atleast_2d(axes)
        for r, j in enumerate(first):
            img = store.raw([sel[j]])[0].permute(1, 2, 0).cpu().numpy()
            axes[r, 0].imshow(img)
            axes[r, 0].set_ylabel(index.classes[labels[sel[j]]], fontsize=7)
            for k, (lab, m) in enumerate(cols, start=1):
                axes[r, k].imshow(img)
                axes[r, k].imshow(cams[lab][m][j], cmap="jet", alpha=0.45, vmin=0, vmax=1)
                if r == 0:
                    axes[r, k].set_title(f"{lab}\n{'Grad-CAM' if m == 'gradcam' else 'Grad-CAM++'}", fontsize=6)
            for a in axes[r]:
                a.set_xticks([])
                a.set_yticks([])
        axes[0, 0].set_title("Input", fontsize=6)
        fig.tight_layout()
        fig.savefig(out_dir / "cam_grid.png", dpi=250)
        fig.savefig(out_dir / "cam_grid.pdf")
        plt.close(fig)
    # deletion / insertion curves
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for lab in labs:
        r = results[lab]
        for ax, mode in zip(axes, ("deletion", "insertion")):
            c = r["gradcam"][f"{mode}_curve"]
            ax.plot(np.linspace(0, 1, len(c)), c, label=f"{lab} (Grad-CAM)")
            c = r["random"][f"{mode}_curve"]
            ax.plot(np.linspace(0, 1, len(c)), c, ls=":", lw=1, label=f"{lab} (random map)")
    for ax, mode in zip(axes, ("Deletion (lower AUC = more faithful)", "Insertion (higher AUC = more faithful)")):
        ax.set_title(mode, fontsize=9)
        ax.set_xlabel("Fraction of pixels removed / inserted")
        ax.set_ylabel("Class probability")
    axes[1].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(out_dir / "deletion_insertion.png", dpi=300)
    fig.savefig(out_dir / "deletion_insertion.pdf")
    plt.close(fig)

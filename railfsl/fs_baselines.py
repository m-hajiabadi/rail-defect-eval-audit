"""Training-free baselines on frozen ImageNet features:
nearest class centroid (NC, cosine) and logistic regression (linear probe)."""
from __future__ import annotations

import os

import numpy as np
import torch

from .common import log, save_json
from .engine_common import autocast
from .fewshot_eval import _fit_lr, _l2, cosine_logits, episodes_eval, gfsl_eval
from .metrics import classification_metrics
from .models import build_feature_extractor
from .tensors import MEM_FMT
from .defaults import FROZEN_DEFAULT


_FEATS = {}


@torch.no_grad()
def frozen_features(ctx, index, store, backbone="resnet50") -> torch.Tensor:
    key = (backbone, index.n, store.size)
    if key in _FEATS:
        return _FEATS[key]
    p = ctx.cache_dir / f"frozen_{backbone}_{store.size}_{index.n}.npy"
    if p.exists():
        F_ = np.load(p)
    else:
        log(f"  computing frozen ImageNet {backbone} features for {index.n} images")
        net, _ = build_feature_extractor(backbone, pretrained=True)
        net = net.to(ctx.device).eval().to(memory_format=MEM_FMT)
        out = []
        for x, _ in store.iterate(np.arange(index.n), 256):
            with autocast(ctx.device):
                out.append(net(x).float().cpu())
        F_ = torch.cat(out).numpy()
        tmp = p.with_name(f"{p.stem}_{os.getpid()}_tmp.npy")
        np.save(tmp, F_)
        os.replace(tmp, p)
        del net
    E = torch.as_tensor(F_, device=ctx.device)
    _FEATS[key] = E
    return E


def run_frozen(ctx, index, store, split, cfg, out_dir, fold):
    cfg = {**FROZEN_DEFAULT, **cfg}
    E = frozen_features(ctx, index, store, cfg["backbone"])
    labels, classes = index.labels, index.classes
    C = len(classes)
    novel = index.class_ids(cfg["novel"])
    base = [c for c in range(C) if c not in novel]
    tr, te = np.asarray(split["train"]), np.asarray(split["test"])
    result = {"config": cfg, "fold": fold}
    # full-data classification (7 classes)
    if cfg["method"] == "nc":
        protos = torch.stack([E[torch.as_tensor(tr[labels[tr] == c], device=E.device)].mean(0)
                              if (labels[tr] == c).any() else torch.zeros(E.shape[1], device=E.device)
                              for c in range(C)])
        valid = torch.as_tensor([(labels[tr] == c).any() for c in range(C)], device=E.device)
        lg = cosine_logits(E[torch.as_tensor(te, device=E.device)], protos).masked_fill(~valid.unsqueeze(0), -1e4)
        P = torch.softmax(lg, 1).cpu().numpy()
        y_pred = P.argmax(1)
    else:
        clf = _fit_lr(_l2(E[torch.as_tensor(tr, device=E.device)].cpu().numpy()), labels[tr])
        Pc = clf.predict_proba(_l2(E[torch.as_tensor(te, device=E.device)].cpu().numpy()))
        P = np.zeros((len(te), C), np.float32)
        P[:, clf.classes_] = Pc
        y_pred = P.argmax(1)
    result["test"] = classification_metrics(labels[te], y_pred, C, classes, probs=P)
    np.savez_compressed(out_dir / "preds.npz", idx=te, y_true=labels[te], y_pred=y_pred, probs=P.astype(np.float16))
    if not cfg.get("fewshot", True):  # leakage plan: full-data classification only
        log(f"  frozen-{cfg['method']}: full macro-F1 {result['test']['macro_f1']:.4f}")
        save_json(result, out_dir / "metrics.json")
        return result
    draws = 2 if ctx.smoke else cfg["draws"]
    n_ep = 10 if ctx.smoke else cfg["n_episodes"]
    gf, pred5 = gfsl_eval(E, cosine_logits, index, split, base, novel, cfg["gfsl_K"], draws, cfg.get("seed", 0), te,
                          cfg["method"], keep_pred_K=max(cfg["gfsl_K"]))
    ep = episodes_eval(E, cosine_logits, index, novel, cfg["ep_N"], cfg["ep_K"], cfg["ep_Q"], n_ep,
                       cfg.get("seed", 0), method=cfg["method"])
    result.update(gfsl=gf, episodes=ep)
    if pred5 is not None:
        np.savez_compressed(out_dir / "gfsl_preds.npz", idx=te, y_true=labels[te], y_pred=pred5)
    np.savez_compressed(out_dir / "emb_test.npz", emb=E[torch.as_tensor(te, device=E.device)].cpu().numpy().astype(np.float16),
                        y=labels[te], groups=index.groups[te], idx=te)
    k = str(max(cfg["gfsl_K"]))
    log(f"  frozen-{cfg['method']}: full macro-F1 {result['test']['macro_f1']:.4f} | GFSL K={k} "
        f"macro-F1 {gf[k]['macro_f1']:.4f}")
    save_json(result, out_dir / "metrics.json")
    return result

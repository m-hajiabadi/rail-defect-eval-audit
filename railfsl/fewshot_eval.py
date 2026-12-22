"""Few-shot evaluation on pre-computed embeddings.

* gfsl_eval      - generalized few-shot: base prototypes from all base-class
                   training images + novel prototypes from K shots; the whole
                   (natural, imbalanced) test fold is classified into 7 classes.
* episodes_eval  - classic N-way K-shot episodes on the novel classes only,
                   with support and query drawn from different near-duplicate
                   groups; mean accuracy +- 95% CI.
Both work with any embedding (frozen ImageNet, CE features, ProtoNet).
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F

from .data import EpisodeSampler, sample_kshot
from .metrics import gfsl_metrics, mean_ci95

SUMMARY_KEYS = ("macro_f1", "accuracy", "balanced_accuracy", "base_recall", "novel_recall", "harmonic_mean",
                "novel_to_base_rate", "base_to_novel_rate", "macro_precision", "macro_recall", "mcc")


def cosine_logits(q, p, scale=10.0):
    with torch.autocast(device_type=q.device.type, enabled=False):
        return scale * (F.normalize(q.float(), dim=1) @ F.normalize(p.float(), dim=1).t())


def _masked_logits(logit_fn, q, protos):
    valid = ~torch.isnan(protos).any(1)
    lg = logit_fn(q, torch.nan_to_num(protos, nan=0.0))
    return lg.masked_fill(~valid.unsqueeze(0), -1e4)


def _fit_lr(X, y):
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        clf.fit(X, y)
    return clf


def _l2(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def summarize_draws(per_draw, class_names, novel_ids):
    out = {"n_draws": len(per_draw)}
    for k in SUMMARY_KEYS:
        vals = [d.get(k) for d in per_draw if d.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
        out[k + "_std"] = float(np.std(vals)) if vals else None
    out["per_class_recall"] = {
        c: float(np.mean([d["per_class"][c]["recall"] for d in per_draw])) for c in class_names
        if any(d["per_class"][c]["support"] > 0 for d in per_draw)
    }
    out["k_eff"] = per_draw[0].get("k_eff") if per_draw else None
    return out


def gfsl_eval(E: torch.Tensor, logit_fn, index, split, base_ids, novel_ids, K_list, draws, seed,
              eval_idx, method="nc", keep_pred_K=None):
    labels, groups, classes = index.labels, index.groups, index.classes
    C = len(classes)
    dev = E.device
    train = np.asarray(split["train"])
    eval_idx = np.asarray(eval_idx)
    base_pool = train[np.isin(labels[train], base_ids)]
    lab_t = torch.as_tensor(labels, device=dev)
    base_protos = torch.full((C, E.shape[1]), float("nan"), device=dev)
    for c in base_ids:
        m = base_pool[labels[base_pool] == c]
        if len(m):
            base_protos[c] = E[torch.as_tensor(m, device=dev)].mean(0)
    Eq = E[torch.as_tensor(eval_idx, device=dev)]
    Xb = _l2(E[torch.as_tensor(base_pool, device=dev)].cpu().numpy()) if method == "lr" else None
    results, kept = {}, None
    for K in K_list:
        per_draw = []
        for d in range(draws):
            rng = np.random.default_rng(seed * 100003 + int(K) * 101 + d)
            shots = sample_kshot(labels, train, novel_ids, int(K), rng, groups)
            if method == "nc":
                protos = base_protos.clone()
                for c in novel_ids:
                    if len(shots[c]):
                        protos[c] = E[torch.as_tensor(shots[c], device=dev)].mean(0)
                pred = _masked_logits(logit_fn, Eq, protos).argmax(1).cpu().numpy()
            else:
                s_all = np.concatenate([shots[c] for c in novel_ids if len(shots[c])] or [np.zeros(0, int)])
                Xs = _l2(E[torch.as_tensor(s_all, device=dev)].cpu().numpy()) if len(s_all) else np.zeros((0, Xb.shape[1]))
                clf = _fit_lr(np.concatenate([Xb, Xs]), np.concatenate([labels[base_pool], labels[s_all]]))
                pred = clf.predict(_l2(Eq.cpu().numpy()))
            m = gfsl_metrics(labels[eval_idx], pred, base_ids, novel_ids, C, classes)
            m["k_eff"] = {classes[c]: int(len(shots[c])) for c in novel_ids}
            per_draw.append(m)
            if keep_pred_K is not None and int(K) == int(keep_pred_K) and d == 0:
                kept = pred
        results[str(K)] = summarize_draws(per_draw, classes, novel_ids)
    del lab_t
    return results, kept


def episodes_eval(E: torch.Tensor, logit_fn, index, novel_ids, N, K_list, Q, n_episodes, seed,
                  method="nc", group_disjoint=True, pool_idx=None):
    labels, groups = index.labels, index.groups
    dev = E.device
    pool = np.arange(len(labels)) if pool_idx is None else np.asarray(pool_idx)
    pool = pool[np.isin(labels[pool], novel_ids)]
    out = {}
    for K in K_list:
        sampler = EpisodeSampler(labels, groups, pool, novel_ids, seed=seed * 7919 + int(K), group_disjoint=group_disjoint)
        accs, f1s, shots = [], [], []
        for _ in range(n_episodes):
            s_idx, s_y, q_idx, q_y, cls = sampler.sample(N, int(K), Q)
            if len(q_idx) == 0 or len(set(s_y.tolist())) < 2:
                continue
            n_way = len(cls)
            if method == "nc":
                zs = E[torch.as_tensor(s_idx, device=dev)]
                ys = torch.as_tensor(s_y, device=dev)
                protos = torch.stack([zs[ys == j].mean(0) for j in range(n_way)])
                pred = logit_fn(E[torch.as_tensor(q_idx, device=dev)], protos).argmax(1).cpu().numpy()
            else:
                clf = _fit_lr(_l2(E[torch.as_tensor(s_idx, device=dev)].cpu().numpy()), s_y)
                pred = clf.predict(_l2(E[torch.as_tensor(q_idx, device=dev)].cpu().numpy()))
            accs.append(float((pred == q_y).mean()))
            f1 = []
            for j in range(n_way):
                tp = np.sum((pred == j) & (q_y == j))
                fp = np.sum((pred == j) & (q_y != j))
                fn = np.sum((pred != j) & (q_y == j))
                if tp + fn > 0:
                    f1.append(2 * tp / max(1, 2 * tp + fp + fn))
            f1s.append(float(np.mean(f1)) if f1 else 0.0)
            shots.append(len(s_idx) / n_way)
        r = mean_ci95(accs)
        out[str(K)] = {"acc_mean": r["mean"], "acc_ci95": r["ci95"], "acc_std": r["std"], "n_episodes": r["n"],
                       "macro_f1_mean": float(np.mean(f1s)) if f1s else None,
                       "mean_shots_per_class": float(np.mean(shots)) if shots else None,
                       "group_fallback_rate": sampler.fallbacks / max(1, sampler.calls), "n_way": N, "query_per_class": Q}
    return out

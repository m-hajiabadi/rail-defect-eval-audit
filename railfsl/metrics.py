"""Evaluation metrics (numpy / scikit-learn only)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)


def classification_metrics(y_true, y_pred, n_classes, class_names=None, probs=None) -> dict:
    """Macro metrics are averaged over the classes that occur in y_true
    (a class that has no test image in a fold cannot be scored)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    class_names = class_names or [str(i) for i in range(n_classes)]
    present = sorted(set(y_true.tolist()))
    out = {"n": int(len(y_true)), "classes_present": [class_names[c] for c in present]}
    if len(y_true) == 0:
        return out
    out["accuracy"] = float((y_true == y_pred).mean())
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred)) if len(present) > 1 else out["accuracy"]
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro", zero_division=0)
    out.update(macro_precision=float(p), macro_recall=float(r), macro_f1=float(f))
    _, _, fw, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="weighted", zero_division=0)
    out["weighted_f1"] = float(fw)
    out["mcc"] = float(matthews_corrcoef(y_true, y_pred)) if len(present) > 1 else 0.0
    pc, rc, fc, sc = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0
    )
    out["per_class"] = {
        class_names[c]: {"precision": float(pc[c]), "recall": float(rc[c]), "f1": float(fc[c]), "support": int(sc[c])}
        for c in range(n_classes)
    }
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()
    if probs is not None:
        probs = np.asarray(probs, dtype=np.float64)
        aps = []
        for c in present:
            yt = (y_true == c).astype(int)
            if 0 < yt.sum() < len(yt):
                aps.append(average_precision_score(yt, probs[:, c]))
        out["macro_auprc"] = float(np.mean(aps)) if aps else None
        top2 = np.argsort(-probs, axis=1)[:, :2]
        out["top2_accuracy"] = float(np.mean([t in row for t, row in zip(y_true, top2)]))
    return out


def gfsl_metrics(y_true, y_pred, base_ids, novel_ids, n_classes, class_names) -> dict:
    """Generalized few-shot metrics: recall averaged over base and over novel
    classes and their harmonic mean (H), plus the standard macro metrics."""
    m = classification_metrics(y_true, y_pred, n_classes, class_names)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    def mean_recall(ids):
        rs = [float((y_pred[y_true == c] == c).mean()) for c in ids if (y_true == c).any()]
        return float(np.mean(rs)) if rs else None

    b, n = mean_recall(base_ids), mean_recall(novel_ids)
    m["base_recall"] = b
    m["novel_recall"] = n
    m["harmonic_mean"] = (2 * b * n / (b + n)) if (b is not None and n is not None and (b + n) > 0) else None
    # how often novel images are absorbed by base prototypes, and vice versa
    is_nov_t = np.isin(y_true, novel_ids)
    is_nov_p = np.isin(y_pred, novel_ids)
    m["novel_to_base_rate"] = float((~is_nov_p[is_nov_t]).mean()) if is_nov_t.any() else None
    m["base_to_novel_rate"] = float(is_nov_p[~is_nov_t].mean()) if (~is_nov_t).any() else None
    return m


def mean_ci95(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if len(v) == 0:
        return {"mean": None, "ci95": None, "std": None, "n": 0}
    sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return {"mean": float(v.mean()), "ci95": float(1.96 * sd / np.sqrt(len(v))), "std": sd, "n": int(len(v))}


def group_bootstrap(y_true, y_pred, groups, fn, n_boot=1000, seed=0) -> dict:
    """95% percentile CI of fn(y_true, y_pred) resampling *groups* (not images),
    so that correlated near-duplicate frames are resampled together."""
    rng = np.random.default_rng(seed)
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == g)[0] for g in range(len(ug))]
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[g] for g in pick])
        try:
            stats.append(fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    stats = np.asarray(stats, dtype=np.float64)
    return {
        "estimate": float(fn(y_true, y_pred)),
        "lo": float(np.percentile(stats, 2.5)) if len(stats) else None,
        "hi": float(np.percentile(stats, 97.5)) if len(stats) else None,
    }


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact McNemar test on paired correctness vectors."""
    from scipy.stats import binomtest

    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())  # A right, B wrong
    n10 = int((~a & b).sum())  # A wrong, B right
    n = n01 + n10
    p = float(binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    return {"a_only": n01, "b_only": n10, "p_value": p}


def macro_f1_fn(n_classes):
    def fn(yt, yp):
        present = sorted(set(np.asarray(yt).tolist()))
        return precision_recall_fscore_support(yt, yp, labels=present, average="macro", zero_division=0)[2]

    return fn


def balanced_acc_fn(yt, yp):
    return balanced_accuracy_score(yt, yp)

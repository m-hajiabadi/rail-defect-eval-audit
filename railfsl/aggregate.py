"""Collect every finished run into paper-ready tables (CSV / LaTeX / Markdown),
figures (PNG + PDF) and RESULTS_SUMMARY.md, then zip them into
paper_bundle.zip. Pure numpy/pandas/matplotlib - no GPU needed."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import numpy as np

from .common import env_info, find_run, load_json, log, save_json
from .metrics import classification_metrics, group_bootstrap, macro_f1_fn, mcnemar_exact

FOLDS = (0, 1, 2, 3, 4)
TUNE_FOLDS = (0, 1, 2)

MAIN_ROWS = [  # label, run name, family
    ("VGG-19", "sup-vgg19", "CNN (CE)"),
    ("ResNet-50", "sup-resnet50", "CNN (CE)"),
    ("DenseNet-121", "sup-densenet121", "CNN (CE)"),
    ("EfficientNet-B4", "sup-efficientnet_b4", "CNN (CE)"),
    ("MobileNetV3-L", "sup-mobilenet_v3_large", "CNN (CE)"),
    ("ConvNeXt-T", "sup-convnext_tiny", "CNN (CE)"),
    ("Swin-T", "sup-swin_t", "Transformer (CE)"),
    ("ViT-B/16", "sup-vit_b_16", "Transformer (CE)"),
    ("LR-Net", "sup-lrnet", "Low-res CNN (CE, scratch)"),
    ("YOLOv8s-cls", "yolov8s-cls", "YOLO classification"),
    ("YOLO11s-cls", "yolo11s-cls", "YOLO classification"),
    ("ImageNet features + NC", "frozen-nc", "Training-free"),
    ("ImageNet features + LogReg", "frozen-lr", "Linear probe"),
    ("ProtoNet (λ=0)", "protonet-full", "Metric learning"),
    ("Ours: ProtoNet + SupCon", "ours-full", "Metric learning"),
]

GFSL_ROWS = [
    ("ImageNet features + NC", "frozen-nc"),
    ("ImageNet features + LogReg", "frozen-lr"),
    ("CE on base classes + NC", "ce-base-nc"),
    ("ProtoNet (λ=0)", "protonet-gfsl"),
    ("Ours: ProtoNet + SupCon", "ours-gfsl"),
]


# --------------------------------------------------------------------------- #
# Small table writers (no jinja2 / tabulate dependency)
# --------------------------------------------------------------------------- #
def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def write_table(df, path_stem: Path, caption: str = "", nd=3):
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path_stem.with_suffix(".csv"), index=False)
    cols = list(df.columns)
    rows = [[_fmt(v, nd) for v in r] for r in df.itertuples(index=False)]
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    path_stem.with_suffix(".md").write_text((f"**{caption}**\n\n" if caption else "") + "\n".join(md) + "\n")

    def esc(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("λ", r"$\lambda$") \
            .replace("τ", r"$\tau$").replace("±", r"$\pm$").replace("Δ", r"$\Delta$").replace("≥", r"$\geq$")

    tex = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        tex.append(r"\caption{" + esc(caption) + "}")
    tex += [r"\begin{tabular}{" + "l" * 1 + "c" * (len(cols) - 1) + "}", r"\hline",
            " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
    tex += [" & ".join(esc(v) for v in r) + r" \\" for r in rows]
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    path_stem.with_suffix(".tex").write_text("\n".join(tex) + "\n")
    return "\n".join(md)


def _pm(m, s, nd=3):
    if m is None:
        return "–"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if s is not None else f"{m:.{nd}f}"


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
class Results:
    def __init__(self, ctx):
        import pandas as pd

        self.ctx = ctx
        self.index = pd.read_csv(ctx.index_csv)
        self.meta = load_json(ctx.audit_dir / "audit_meta.json")
        self.classes = list(self.meta["classes"])
        self.groups = self.index["group"].to_numpy()
        self.C = len(self.classes)
        self.train_only = list(self.meta.get("train_only_classes") or [])
        self.tested = [self.classes.index(c) for c in (self.meta.get("evaluable_classes") or self.classes)]

    def untested_note(self):
        if not self.train_only:
            return ""
        return (f". {', '.join(self.train_only)}: a single location each - used for training, never tested "
                "(no unseen location exists)")

    def run_dir(self, run, protocol="group", fold=0, need="metrics.json"):
        return find_run(self.ctx, run, protocol, fold, need=need)

    def metrics(self, run, protocol="group", folds=FOLDS):
        out = {}
        for f in folds:
            d = self.run_dir(run, protocol, f)
            if d is not None:
                out[f] = load_json(d / "metrics.json")
        return out

    def pooled(self, run, protocol="group", folds=FOLDS, file="preds.npz"):
        ys, ps, pr, ids = [], [], [], []
        n = 0
        for f in folds:
            d = self.run_dir(run, protocol, f, need=file)
            if d is None:
                continue
            z = np.load(d / file)
            ys.append(z["y_true"])
            ps.append(z["y_pred"])
            ids.append(z["idx"])
            if "probs" in z:
                pr.append(z["probs"].astype(np.float32))
            n += 1
        if not ys:
            return None
        o = {"y": np.concatenate(ys), "p": np.concatenate(ps), "idx": np.concatenate(ids), "n_folds": n}
        o["probs"] = np.concatenate(pr) if len(pr) == len(ys) else None
        return o


# --------------------------------------------------------------------------- #
# Individual tables
# --------------------------------------------------------------------------- #
def table_dataset(R, T, figs, summary):
    import pandas as pd

    p = R.ctx.audit_dir / "dataset_table.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return write_table(df, T / "T01_dataset", "Dataset composition and near-duplicate groups (audit)")


def table_main(R, T, figs, summary):
    import pandas as pd

    rows, pooled_all = [], {}
    f1fn = macro_f1_fn(R.C)
    for label, run, fam in MAIN_ROWS:
        P = R.pooled(run)
        if P is None:
            continue
        pooled_all[label] = P
        m = classification_metrics(P["y"], P["p"], R.C, R.classes, probs=P["probs"])
        ci = group_bootstrap(P["y"], P["p"], R.groups[P["idx"]], f1fn, n_boot=200 if R.ctx.smoke else 1000)
        per_fold = [v["test"]["macro_f1"] for v in R.metrics(run).values() if "test" in v]
        params = [v.get("n_params") for v in R.metrics(run).values() if v.get("n_params")]
        rows.append({"Model": label, "Family": fam, "Folds": P["n_folds"], "Accuracy": m["accuracy"],
                     "Balanced acc.": m["balanced_accuracy"], "Macro-P": m["macro_precision"],
                     "Macro-R": m["macro_recall"], "Macro-F1": m["macro_f1"],
                     "Macro-F1 95% CI": f"[{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci["lo"] is not None else "–",
                     "Macro-F1 fold mean ± sd": _pm(np.mean(per_fold), np.std(per_fold)) if per_fold else "–",
                     "MCC": m["mcc"], "Macro-AUPRC": m.get("macro_auprc"),
                     "Params (M)": (params[0] / 1e6) if params else None, "_m": m})
    if not rows:
        return None
    # McNemar vs ours
    ref = pooled_all.get("Ours: ProtoNet + SupCon")
    for r in rows:
        P = pooled_all[r["Model"]]
        if ref is not None and r["Model"] != "Ours: ProtoNet + SupCon" and np.array_equal(np.sort(P["idx"]), np.sort(ref["idx"])):
            oa = np.argsort(ref["idx"])
            ob = np.argsort(P["idx"])
            t = mcnemar_exact(ref["y"][oa] == ref["p"][oa], P["y"][ob] == P["p"][ob])
            r["McNemar p (vs Ours)"] = t["p_value"]
        else:
            r["McNemar p (vs Ours)"] = None
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_m"} for r in rows])
    md = write_table(df, T / "T03_main_benchmark",
                     "Leakage-free 5-fold group cross-validation (pooled out-of-fold predictions)" + R.untested_note())
    summary["main"] = df[["Model", "Macro-F1", "Macro-F1 95% CI", "Balanced acc.", "Accuracy"]].to_dict("records")
    # per-class F1
    pc = []
    for r in rows:
        d = {"Model": r["Model"]}
        for c in R.classes:  # classes never tested (single location) are left blank, not 0
            d[c] = r["_m"]["per_class"][c]["f1"] if r["_m"]["per_class"][c]["support"] > 0 else None
        pc.append(d)
    write_table(pd.DataFrame(pc), T / "T04_per_class_f1", "Per-class F1 (pooled out-of-fold predictions)"
                + R.untested_note())
    # confusion matrices for the two key models
    _confusions(R, pooled_all, figs)
    # bar chart
    _bar_main(df, figs)
    return md


def _confusions(R, pooled_all, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in ("ResNet-50", "Ours: ProtoNet + SupCon") if k in pooled_all]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.4))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        P = pooled_all[k]
        cm = np.zeros((R.C, R.C))
        for a, b in zip(P["y"], P["p"]):
            cm[a, b] += 1
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(R.C):
            for j in range(R.C):
                if cm[i, j] > 0:
                    ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(R.C))
        ax.set_yticks(range(R.C))
        ax.set_xticklabels(R.classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(R.classes, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(k, fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "F_confusion_matrices.png", dpi=300)
    fig.savefig(figs / "F_confusion_matrices.pdf")
    plt.close(fig)


def _bar_main(df, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.sort_values("Macro-F1")
    lo, hi = [], []
    for v, ci in zip(d["Macro-F1"], d["Macro-F1 95% CI"]):
        try:
            a, b = [float(t) for t in ci.strip("[]").split(",")]
            lo.append(v - a)
            hi.append(b - v)
        except Exception:
            lo.append(0)
            hi.append(0)
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(d) + 1))
    colors = ["#C44E52" if "Ours" in m else "#4C72B0" for m in d["Model"]]
    ax.barh(d["Model"], d["Macro-F1"], xerr=[lo, hi], color=colors, capsize=2)
    ax.set_xlabel("Macro-F1 (pooled, 95% group-bootstrap CI)")
    ax.set_xlim(max(0, d["Macro-F1"].min() - 0.15), 1.0)
    fig.tight_layout()
    fig.savefig(figs / "F_main_macro_f1.png", dpi=300)
    fig.savefig(figs / "F_main_macro_f1.pdf")
    plt.close(fig)


def table_leakage(R, T, figs, summary):
    import pandas as pd

    rows = []
    for label, run in (("ResNet-50 (CE)", "sup-resnet50"), ("Ours: ProtoNet + SupCon", "ours-full"),
                       ("ImageNet features + LogReg", "frozen-lr")):
        r = {"Model": label}
        ok = False
        for prot in ("random", "group"):
            P = R.pooled(run, prot)
            if P is None:
                continue
            ok = True
            m = classification_metrics(P["y"], P["p"], R.C, R.classes)
            if prot == "random":  # the original protocol tests every class; compare on the same classes too
                r["Macro-F1 (random, all classes)"] = m["macro_f1"]
                sel = np.isin(P["y"], R.tested)
                m = classification_metrics(P["y"][sel], P["p"][sel], R.C, R.classes)
            r[f"Macro-F1 ({prot})"] = m["macro_f1"]
            r[f"Accuracy ({prot})"] = m["accuracy"]
        if ok:
            if "Macro-F1 (random)" in r and "Macro-F1 (group)" in r:
                r["Δ Macro-F1 (random − group)"] = r["Macro-F1 (random)"] - r["Macro-F1 (group)"]
            rows.append(r)
    lk = R.meta.get("leakage", {})
    if not rows and not lk:
        return None
    md = ""
    if rows:
        df = pd.DataFrame(rows)
        md = write_table(df, T / "T02_leakage_random_vs_group",
                         "Effect of near-duplicate leakage: random image-level split vs. group-aware split "
                         "(Macro-F1 (random) and Δ are computed on the classes tested under both protocols)")
        summary["leakage"] = rows
        _bar_leak(df, figs)
    if lk:
        lr = []
        for p, v in lk.items():
            r = {"Protocol": p, "Test images with a near-duplicate in train/val": v["mean"]["test_with_groupmate_in_train"]}
            for k, val in v["mean"].items():
                if k.startswith("test_with_same_video_frame_within_"):
                    g = k.split("within_")[1].split("_")[0]
                    r[f"Test images with a same-video frame ≤{g} frames away in train/val"] = val
            r["Median nearest pHash distance (test→train)"] = v["mean"].get("median_nearest_phash_distance")
            lr.append(r)
        write_table(pd.DataFrame(lr), T / "T02b_leakage_audit", "How much each split protocol leaks (audit)")
        summary["leakage_audit"] = lr
    return md


def _bar_leak(df, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "Macro-F1 (random)" not in df or "Macro-F1 (group)" not in df:
        return
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(x - 0.2, df["Macro-F1 (random)"], 0.4, label="Random image-level split (original protocol)", color="#DD8452")
    ax.bar(x + 0.2, df["Macro-F1 (group)"], 0.4, label="Group-aware split (this work)", color="#4C72B0")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], fontsize=8)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "F_leakage.png", dpi=300)
    fig.savefig(figs / "F_leakage.pdf")
    plt.close(fig)


def table_lovo(R, T, figs, summary):
    """Leave-one-video-out: train on all other videos, test on the held-out video."""
    import pandas as pd

    nv = int(R.meta.get("n_video_folds") or 0)
    if not nv:
        return None
    folds = tuple(range(nv))
    held = R.meta.get("video_folds_held_out") or [str(f) for f in folds]
    short = [str(h).split("_")[0] for h in held]
    f1fn = macro_f1_fn(R.C)
    rows = []
    for label, run in (("ResNet-50 (CE)", "sup-resnet50"), ("Ours: ProtoNet + SupCon", "ours-full"),
                       ("ImageNet features + LogReg", "frozen-lr")):
        P = R.pooled(run, "video", folds)
        if P is None:
            continue
        m = classification_metrics(P["y"], P["p"], R.C, R.classes)
        ci = group_bootstrap(P["y"], P["p"], R.groups[P["idx"]], f1fn, n_boot=200 if R.ctx.smoke else 1000)
        r = {"Model": label, "Videos held out": P["n_folds"], "Macro-F1 (pooled)": m["macro_f1"],
             "95% CI": f"[{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci["lo"] is not None else "–",
             "Balanced acc.": m["balanced_accuracy"], "Accuracy": m["accuracy"]}
        Pg = R.pooled(run, "group")
        r["Macro-F1 (5-fold group split)"] = (classification_metrics(Pg["y"], Pg["p"], R.C, R.classes)["macro_f1"]
                                             if Pg is not None else None)
        for f, mm in R.metrics(run, "video", folds).items():
            if "test" in mm:
                r[f"F1 {short[f]}"] = mm["test"].get("macro_f1")
        rows.append(r)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    summary["lovo"] = rows
    return write_table(df, T / "T18_leave_one_video_out",
                       "Leave-one-video-out: each video in turn is the test set, models are trained on the others "
                       "(per-video columns: macro-F1 over the classes present in that video)" + R.untested_note())


def _gfsl_row(R, run, folds=FOLDS):
    ms = R.metrics(run, folds=folds)
    ms = {f: m for f, m in ms.items() if "gfsl" in m}
    return ms


def table_gfsl(R, T, figs, summary):
    import pandas as pd

    rows, eps, curves = [], [], {}
    # CE fine-tuning with K novel shots (one model per K)
    ce_k = {}
    for k in (1, 3, 5):
        P = R.metrics(f"ce-finetune-K{k}")
        if P:
            ce_k[k] = P
    entries = [(lab, run) for lab, run in GFSL_ROWS]
    for lab, run in entries:
        ms = _gfsl_row(R, run)
        if not ms:
            continue
        Ks = sorted(int(k) for k in next(iter(ms.values()))["gfsl"].keys())
        r = {"Method": lab, "Folds": len(ms)}
        curves[lab] = {}
        for K in Ks:
            vals = {key: [m["gfsl"][str(K)][key] for m in ms.values() if m["gfsl"][str(K)].get(key) is not None]
                    for key in ("macro_f1", "novel_recall", "base_recall", "harmonic_mean")}
            r[f"K={K} Macro-F1"] = _pm(np.mean(vals["macro_f1"]), np.std(vals["macro_f1"])) if vals["macro_f1"] else "–"
            r[f"K={K} Novel recall"] = _pm(np.mean(vals["novel_recall"]), np.std(vals["novel_recall"])) if vals["novel_recall"] else "–"
            r[f"K={K} H"] = _pm(np.mean(vals["harmonic_mean"]), np.std(vals["harmonic_mean"])) if vals["harmonic_mean"] else "–"
            curves[lab][K] = (np.mean(vals["macro_f1"]) if vals["macro_f1"] else np.nan,
                              np.mean(vals["novel_recall"]) if vals["novel_recall"] else np.nan)
        rows.append(r)
        # episodes
        e = {"Method": lab}
        epk = next(iter(ms.values())).get("episodes", {})
        for K in sorted(int(k) for k in epk.keys()):
            a = [m["episodes"][str(K)]["acc_mean"] for m in ms.values() if m["episodes"][str(K)]["acc_mean"] is not None]
            c = [m["episodes"][str(K)]["acc_ci95"] for m in ms.values() if m["episodes"][str(K)]["acc_ci95"] is not None]
            fb = [m["episodes"][str(K)]["group_fallback_rate"] for m in ms.values()]
            e[f"{K}-shot acc."] = f"{np.mean(a):.3f} ± {np.mean(c):.3f}" if a else "–"
            e[f"{K}-shot group fallback"] = float(np.mean(fb)) if fb else None
        eps.append(e)
    if ce_k:
        r = {"Method": "CE fine-tuning (base + K novel shots)", "Folds": len(next(iter(ce_k.values())))}
        curves[r["Method"]] = {}
        novel = R.ctx.novel
        nov_ids = [R.classes.index(c) for c in novel if c in R.classes]
        base_ids = [c for c in range(R.C) if c not in nov_ids]
        from .metrics import gfsl_metrics

        for K, ms in sorted(ce_k.items()):
            vals = {"macro_f1": [], "novel_recall": [], "harmonic_mean": []}
            for f in ms:
                d = R.run_dir(f"ce-finetune-K{K}", "group", f, need="preds.npz")
                if d is None:
                    continue
                z = np.load(d / "preds.npz")
                g = gfsl_metrics(z["y_true"], z["y_pred"], base_ids, nov_ids, R.C, R.classes)
                for key in vals:
                    if g.get(key) is not None:
                        vals[key].append(g[key])
            r[f"K={K} Macro-F1"] = _pm(np.mean(vals["macro_f1"]), np.std(vals["macro_f1"])) if vals["macro_f1"] else "–"
            r[f"K={K} Novel recall"] = _pm(np.mean(vals["novel_recall"]), np.std(vals["novel_recall"])) if vals["novel_recall"] else "–"
            r[f"K={K} H"] = _pm(np.mean(vals["harmonic_mean"]), np.std(vals["harmonic_mean"])) if vals["harmonic_mean"] else "–"
            curves[r["Method"]][K] = (np.mean(vals["macro_f1"]) if vals["macro_f1"] else np.nan,
                                      np.mean(vals["novel_recall"]) if vals["novel_recall"] else np.nan)
        rows.insert(3, r)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    nov = ", ".join(R.ctx.novel)
    md = write_table(df, T / "T05_gfsl", f"Generalized few-shot: base classes fully labelled, novel classes ({nov}) "
                                          "with K labelled images; whole test fold classified into 7 classes "
                                          "(mean ± sd over folds)")
    summary["gfsl"] = rows
    if eps:
        write_table(pd.DataFrame(eps), T / "T06_novel_episodes",
                    f"Novel-class N-way K-shot episodes ({nov}); support/query from different near-duplicate groups "
                    "(mean accuracy ± mean 95% CI over folds)")
        summary["episodes"] = eps
    _plot_gfsl(curves, figs)
    return md


def _plot_gfsl(curves, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for lab, d in curves.items():
        Ks = sorted(d)
        if not Ks:
            continue
        st = dict(lw=2.4, color="#C44E52") if "Ours" in lab else dict(lw=1.3)
        axes[0].plot(Ks, [d[k][0] for k in Ks], marker="o", label=lab, **st)
        axes[1].plot(Ks, [d[k][1] for k in Ks], marker="o", label=lab, **st)
    axes[0].set_ylabel("7-class macro-F1")
    axes[1].set_ylabel("Mean recall of novel (rare) classes")
    for a in axes:
        a.set_xlabel("K labelled images per novel class")
        a.grid(alpha=0.3)
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(figs / "F_gfsl_vs_K.png", dpi=300)
    fig.savefig(figs / "F_gfsl_vs_K.pdf")
    plt.close(fig)


def _summ_gfsl_run(R, run, folds, K="5"):
    ms = _gfsl_row(R, run, folds)
    if not ms:
        return None
    Kk = K if K in next(iter(ms.values()))["gfsl"] else sorted(next(iter(ms.values()))["gfsl"].keys(), key=int)[-1]
    g = [m["gfsl"][Kk] for m in ms.values()]
    e = [m["episodes"].get(Kk) for m in ms.values() if m.get("episodes")]
    v = [m.get("val_gfsl", {}).get("macro_f1") for m in ms.values()]
    f = lambda key, L: float(np.mean([x[key] for x in L if x and x.get(key) is not None])) if any(  # noqa: E731
        x and x.get(key) is not None for x in L) else None
    return {"folds": len(ms), "K": Kk, "val_macro_f1": float(np.mean([x for x in v if x is not None])) if any(
        x is not None for x in v) else None, "test_macro_f1": f("macro_f1", g), "test_H": f("harmonic_mean", g),
        "test_novel_recall": f("novel_recall", g), "episodes_acc": f("acc_mean", e)}


def table_tune(R, T, figs, summary):
    import pandas as pd

    from .plans import TUNE_GRID, _tag

    rows = []
    for la, ta in TUNE_GRID:
        s = _summ_gfsl_run(R, f"proto-gfsl-lam{_tag(la)}-tau{_tag(ta)}", TUNE_FOLDS)
        if s:
            rows.append({"λ": la, "τ": ta if la > 0 else "–", "Folds": s["folds"],
                         "Val GFSL macro-F1 (selection)": s["val_macro_f1"],
                         f"Test GFSL macro-F1 (K={s['K']})": s["test_macro_f1"], "Test H": s["test_H"],
                         f"Test {s['K']}-shot episode acc.": s["episodes_acc"]})
    if not rows:
        return None
    ch = R.ctx.work_dir / "chosen_hparams.json"
    cap = "Sensitivity to the SupCon weight λ and temperature τ (folds 0-2); λ, τ chosen on validation only"
    if ch.exists():
        c = load_json(ch)
        cap += f" → chosen λ={c['lam']}, τ={c['tau']}"
        summary["chosen_hparams"] = c
    summary["tune"] = rows
    return write_table(pd.DataFrame(rows), T / "T07_lambda_tau", cap)


def table_ablation(R, T, figs, summary):
    import pandas as pd

    from .plans import build_plan

    rows = []
    ref = _summ_gfsl_run(R, "ours-gfsl", TUNE_FOLDS)
    if ref:
        rows.append({"Variant": "Ours (full model)", **{k: ref[k] for k in ("test_macro_f1", "test_H",
                                                                            "test_novel_recall", "episodes_acc")}})
    for plan in ("ablation", "ablation_extra"):
        for s in build_plan(R.ctx, plan):
            r = _summ_gfsl_run(R, s["name"], TUNE_FOLDS)
            if r:
                rows.append({"Variant": s["name"].replace("abl-", ""), **{k: r[k] for k in (
                    "test_macro_f1", "test_H", "test_novel_recall", "episodes_acc")}})
    pn = _summ_gfsl_run(R, "protonet-gfsl", TUNE_FOLDS)
    if pn:
        rows.append({"Variant": "no SupCon (λ=0, plain ProtoNet)", **{k: pn[k] for k in (
            "test_macro_f1", "test_H", "test_novel_recall", "episodes_acc")}})
    if len(rows) <= 1:
        return None
    df = pd.DataFrame(rows)
    if ref:
        df["Δ macro-F1 vs Ours"] = df["test_macro_f1"] - ref["test_macro_f1"]
    df = df.rename(columns={"test_macro_f1": "GFSL macro-F1 (K=5)", "test_H": "H (base/novel)",
                            "test_novel_recall": "Novel recall", "episodes_acc": "5-shot episode acc."})
    summary["ablation"] = df.to_dict("records")
    return write_table(df, T / "T08_ablation", "Ablation study (generalized few-shot protocol, folds 0-2)")


def table_imbalance(R, T, figs, summary):
    import pandas as pd

    rows = []
    for lab, run in (("Class-weighted CE (main setting)", "sup-resnet50"), ("Unweighted CE", "imb-ce-unweighted"),
                     ("sqrt class weights", "imb-ce-sqrt-weights"), ("Focal loss (γ=2)", "imb-focal"),
                     ("Class-balanced sampling", "imb-balanced-sampler")):
        P = R.pooled(run, folds=TUNE_FOLDS)
        if P is None:
            continue
        m = classification_metrics(P["y"], P["p"], R.C, R.classes)
        r = {"ResNet-50 training": lab, "Folds": P["n_folds"], "Macro-F1": m["macro_f1"],
             "Balanced acc.": m["balanced_accuracy"]}
        for c in R.ctx.novel:
            if c in m["per_class"]:
                r[f"Recall {c}"] = m["per_class"][c]["recall"] if m["per_class"][c]["support"] > 0 else None
        rows.append(r)
    if len(rows) <= 1:
        return None
    summary["imbalance"] = rows
    return write_table(pd.DataFrame(rows), T / "T09_imbalance", "Class-imbalance handling for the CE baseline (folds 0-2)")


def table_labeleff(R, T, figs, summary):
    import pandas as pd

    rows, cur = [], {"CE fine-tuning (ResNet-50)": {}, "Ours": {}}
    for k in (5, 10, 20, 50):
        for lab, run in (("CE fine-tuning (ResNet-50)", f"le-sup-resnet50-K{k}"), ("Ours", f"le-ours-K{k}")):
            P = R.pooled(run, folds=TUNE_FOLDS)
            if P is None:
                continue
            m = classification_metrics(P["y"], P["p"], R.C, R.classes)
            rows.append({"Labelled images per class": k, "Method": lab, "Folds": P["n_folds"],
                         "Macro-F1": m["macro_f1"], "Balanced acc.": m["balanced_accuracy"]})
            cur[lab][k] = m["macro_f1"]
    if not rows:
        return None
    for lab, run in (("CE fine-tuning (ResNet-50)", "sup-resnet50"), ("Ours", "ours-full")):
        P = R.pooled(run, folds=TUNE_FOLDS)
        if P is not None:
            m = classification_metrics(P["y"], P["p"], R.C, R.classes)
            rows.append({"Labelled images per class": "all", "Method": lab, "Folds": P["n_folds"],
                         "Macro-F1": m["macro_f1"], "Balanced acc.": m["balanced_accuracy"]})
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for lab, d in cur.items():
        if d:
            ks = sorted(d)
            ax.plot(ks, [d[k] for k in ks], marker="o", label=lab, color="#C44E52" if lab == "Ours" else "#4C72B0")
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50])
    ax.set_xticklabels(["5", "10", "20", "50"])
    ax.set_xlabel("Labelled images per class (capped by availability)")
    ax.set_ylabel("Macro-F1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "F_label_efficiency.png", dpi=300)
    fig.savefig(figs / "F_label_efficiency.pdf")
    plt.close(fig)
    summary["label_efficiency"] = rows
    return write_table(pd.DataFrame(rows), T / "T10_label_efficiency", "Label efficiency (folds 0-2)")


ROBUST_MODELS = [("ResNet-50 (CE)", "sup-resnet50"), ("DenseNet-121 (CE)", "sup-densenet121"),
                 ("EfficientNet-B4 (CE)", "sup-efficientnet_b4"), ("ConvNeXt-T (CE)", "sup-convnext_tiny"),
                 ("Swin-T (CE)", "sup-swin_t"), ("MobileNetV3-L (CE)", "sup-mobilenet_v3_large"),
                 ("ProtoNet (λ=0)", "protonet-full"), ("Ours", "ours-full")]


def table_robustness(R, T, figs, summary, fov_mm=355.6):
    import pandas as pd

    from .tensors_meta import CORRUPTIONS_META

    data = {}
    for lab, run in ROBUST_MODELS:
        fl = []
        for f in FOLDS:
            d = R.run_dir(run, "group", f, need="robustness.json")
            if d is not None:
                fl.append(load_json(d / "robustness.json"))
        if fl:
            data[lab] = fl
    if not data:
        return None
    rows, thresh = [], []
    for lab, fl in data.items():
        clean = float(np.mean([x["clean"]["macro_f1"] for x in fl]))
        r = {"Model": lab, "Folds": len(fl), "Clean": clean}
        th = {"Model": lab}
        allv = []
        for kind in fl[0]["corruptions"]:
            lv = fl[0]["corruptions"][kind]["levels"]
            means = [float(np.mean([x["corruptions"][kind]["levels"][i]["macro_f1"] for x in fl])) for i in range(len(lv))]
            r[kind] = float(np.mean(means))
            allv += means
            ok = [lv[i]["value"] for i in range(len(lv)) if means[i] >= 0.95 * clean]
            th[kind] = ok[-1] if ok else "< level 1"
        r["Mean corrupted"] = float(np.mean(allv))
        r["Relative robustness"] = r["Mean corrupted"] / clean if clean > 0 else None
        rows.append(r)
        thresh.append(th)
    df = pd.DataFrame(rows)
    md = write_table(df, T / "T11_robustness", "Macro-F1 under image degradations (mean over 5 severities and folds)")
    write_table(pd.DataFrame(thresh), T / "T11b_quality_thresholds",
                "Most severe tested degradation that keeps macro-F1 ≥ 95% of the clean value")
    # physical interpretation (assumes the image width spans the camera field of view)
    wmed = R.meta.get("image_size_summary", {}).get("width_median")
    phys = []
    if wmed:
        mm_per_px_cache = fov_mm / R.ctx.img_size
        mm_per_px_orig = fov_mm / wmed
        for kind, info in CORRUPTIONS_META.items():
            if kind == "low_resolution":
                for s in info["values"]:
                    phys.append({"Quantity": f"{s}x{s} px input", "mm per pixel": fov_mm / s})
        phys.append({"Quantity": f"original frames (median width {int(wmed)} px)", "mm per pixel": mm_per_px_orig})
        phys.append({"Quantity": f"network input ({R.ctx.img_size} px)", "mm per pixel": mm_per_px_cache})
        for L in CORRUPTIONS_META["motion_blur_h"]["values"]:
            blur_mm = L * mm_per_px_cache
            for exp in (1 / 500, 1 / 1000, 1 / 2000):
                phys.append({"Quantity": f"motion blur {L} px = {blur_mm:.1f} mm; max speed at 1/{int(1 / exp)} s exposure",
                             "mm per pixel": None, "km/h": blur_mm / 1000 / exp * 3.6})
        write_table(pd.DataFrame(phys), T / "T11c_physical_interpretation",
                    f"Physical interpretation (assumes image width = {fov_mm} mm field of view; verify)")
    summary["robustness"] = rows
    summary["quality_thresholds"] = thresh
    _plot_robust(data, figs)
    return md


def _plot_robust(data, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = list(next(iter(data.values()))[0]["corruptions"].keys())
    n = len(kinds)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, kind in zip(axes, kinds):
        for lab, fl in data.items():
            lv = fl[0]["corruptions"][kind]["levels"]
            y = [np.mean([x["corruptions"][kind]["levels"][i]["macro_f1"] for x in fl]) for i in range(len(lv))]
            y = [np.mean([x["clean"]["macro_f1"] for x in fl])] + y
            st = dict(lw=2.2, color="#C44E52") if lab == "Ours" else dict(lw=1)
            ax.plot(range(len(y)), y, marker=".", label=lab, **st)
        p = next(iter(data.values()))[0]["corruptions"][kind]
        ax.set_xticks(range(len(p["levels"]) + 1))
        ax.set_xticklabels(["clean"] + [str(v["value"]) for v in p["levels"]], fontsize=6)
        ax.set_title(f"{kind} ({p['param']})", fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(figs / "F_robustness.png", dpi=300)
    fig.savefig(figs / "F_robustness.pdf")
    plt.close(fig)


def table_mixed(R, T, figs, summary):
    import pandas as pd

    rows = []
    for lab, run in ROBUST_MODELS:
        fl = []
        for f in FOLDS:
            d = R.run_dir(run, "group", f, need="mixed_defects.json")
            if d is not None:
                fl.append(load_json(d / "mixed_defects.json"))
        if fl:
            r = {"Model": lab, "Folds": len(fl)}
            for sp in ("left_right", "top_bottom"):
                r[f"{sp}: top-1 is one of the two"] = float(np.mean([x[sp]["top1_is_one_of_the_two"] for x in fl]))
                r[f"{sp}: top-2 contains both"] = float(np.mean([x[sp]["top2_contains_both"] for x in fl]))
            rows.append(r)
    if not rows:
        return None
    summary["mixed_defects"] = rows
    return write_table(pd.DataFrame(rows), T / "T12_mixed_defects",
                       "Composite images with two defect types (halves of two test images)")


def table_xai(R, T, figs, summary):
    import pandas as pd

    p = R.ctx.analysis_dir / "xai" / "xai.json"
    if not p.exists():
        return None
    x = load_json(p)["results"]
    rows = []
    for lab, r in x.items():
        if lab == "pointing_game":
            continue
        for meth in ("gradcam", "gradcam++", "random", "center"):
            if meth in r:
                rows.append({"Model": lab, "Saliency": {"gradcam": "Grad-CAM", "gradcam++": "Grad-CAM++",
                                                        "random": "Random map", "center": "Centre prior"}[meth],
                             "Deletion AUC ↓": r[meth]["deletion_auc"], "Insertion AUC ↑": r[meth]["insertion_auc"],
                             "Sanity ρ (randomised) ↓": r["sanity_spearman_vs_randomized"]["mean"]
                             if meth == "gradcam" else None})
    summary["xai"] = rows
    md = write_table(pd.DataFrame(rows), T / "T13_xai_faithfulness",
                     "Quantitative verification of saliency maps (fold-0 test images)")
    if "pointing_game" in x and x["pointing_game"]:
        pg = [{"Model|map": k, **v} for k, v in x["pointing_game"].items()]
        write_table(pd.DataFrame(pg), T / "T13b_pointing_game", "Pointing game on annotated defect boxes")
        summary["pointing_game"] = pg
    return md


def table_embed(R, T, figs, summary):
    import pandas as pd

    p = R.ctx.analysis_dir / "embedding" / "embedding_metrics.json"
    if not p.exists():
        return None
    x = load_json(p)
    rows = [{"Embedding": k, "Dim": v["dim"], "Silhouette (cosine) ↑": v.get("silhouette_cosine"),
             "Davies–Bouldin ↓": v.get("davies_bouldin"),
             "1-NN acc. (other groups) ↑": v.get("nn1_accuracy_other_groups")} for k, v in x.items()]
    summary["embedding"] = rows
    return write_table(pd.DataFrame(rows), T / "T14_embedding_quality", "Embedding-space quality (fold-0 test set)")


def table_efficiency(R, T, figs, summary):
    import pandas as pd

    p = R.ctx.analysis_dir / "efficiency" / "efficiency.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    summary["efficiency"] = df.to_dict("records")
    return write_table(df, T / "T15_efficiency", "Model size, compute and latency (224×224 input)", nd=2)


ARCH = [
    ("VGG-19", "16 conv (3×3) + 3 FC (4096-4096-7)", "ImageNet-1k"),
    ("ResNet-50", "conv1 + 16 bottleneck blocks [3,4,6,3] (49 conv) + GAP + FC", "ImageNet-1k"),
    ("DenseNet-121", "4 dense blocks [6,12,24,16], growth 32, 3 transitions + GAP + FC", "ImageNet-1k"),
    ("EfficientNet-B4", "MBConv stages with SE (width 1.4, depth 1.8) + GAP + FC (dropout 0.4)", "ImageNet-1k"),
    ("MobileNetV3-L", "inverted residual blocks with SE/h-swish + 1280-d FC", "ImageNet-1k"),
    ("ConvNeXt-T", "4 stages [3,3,9,3], widths 96-768, 7×7 depthwise conv", "ImageNet-1k"),
    ("Swin-T", "4 stages [2,2,6,2], heads [3,6,12,24], window 7, dim 96", "ImageNet-1k"),
    ("ViT-B/16", "12 transformer layers, dim 768, 12 heads, patch 16", "ImageNet-1k"),
    ("LR-Net", "3 multi-kernel blocks (3/5/7 conv, 24 ch out) + FC 256-128-128-64 (dropout 0.3)", "none (scratch)"),
    ("YOLO11s/YOLOv8s-cls", "Ultralytics backbone + classification head", "ImageNet-1k"),
    ("Ours", "ResNet-50 (GAP, 2048-d) + MLP 2048-512-128 (ReLU); prototypes = class means; "
             "logits = −squared Euclidean distance", "ImageNet-1k"),
]


def table_hparams(R, T, summary):
    import pandas as pd

    from .defaults import PROTO_DEFAULT, SUP_DEFAULT

    ch = load_json(R.ctx.work_dir / "chosen_hparams.json") if (R.ctx.work_dir / "chosen_hparams.json").exists() else {}
    rows = [
        ("Input", f"{R.ctx.img_size}×{R.ctx.img_size} RGB, ImageNet normalisation (all models)"),
        ("Grouping", f"near-duplicate frames (verified phase correlation) + frames of the same video at most "
                     f"{(R.meta.get('temporal_grouping') or {}).get('gap_frames', '–')} frames apart "
                     f"({(R.meta.get('temporal_grouping') or {}).get('gap_choice', '')})"),
        ("Cross-validation", "5-fold StratifiedGroupKFold on these groups; 1/8 of training groups = validation; "
                             "leave-one-video-out as a second protocol"
                             + (f"; {', '.join(R.train_only)} (one location each) are always in training and never "
                                "tested" if R.train_only else "")),
        ("Augmentation (train)", "random resized crop (scale 0.6-1), h/v flip, rotation ±10°, brightness/contrast ±0.2, "
                                 "saturation ±0.1, Gaussian blur p=0.2"),
        ("CE models: optimiser", f"AdamW, lr {SUP_DEFAULT['lr_backbone']} (backbone) / {SUP_DEFAULT['lr_head']} (head), "
                                 f"weight decay {SUP_DEFAULT['weight_decay']}, warm-up {SUP_DEFAULT['warmup_frac']:.0%} + cosine"),
        ("CE models: schedule", f"{SUP_DEFAULT['epochs']} epochs, batch {SUP_DEFAULT['batch_size']}, mixed precision, "
                                f"grad-clip {SUP_DEFAULT['grad_clip']}, class-weighted CE (balanced), best epoch by val macro-F1"),
        ("Ours: embedding", f"MLP {PROTO_DEFAULT['hidden']}-{PROTO_DEFAULT['emb_dim']}, metric {PROTO_DEFAULT['metric']}"),
        ("Ours: episodes", f"{PROTO_DEFAULT['episodes']} episodes, N = all training classes, K={PROTO_DEFAULT['k_shot']}, "
                           f"Q={PROTO_DEFAULT['q_query']} per class, support/query from different near-duplicate groups"),
        ("Ours: loss", f"L_proto + λ·L_SupCon on all episode embeddings; λ={ch.get('lam', PROTO_DEFAULT['lam'])}, "
                       f"τ={ch.get('tau', PROTO_DEFAULT['tau'])} (selected on validation)"),
        ("Ours: optimiser", f"AdamW, lr {PROTO_DEFAULT['lr_backbone']} / {PROTO_DEFAULT['lr_head']}, wd "
                            f"{PROTO_DEFAULT['weight_decay']}, warm-up + cosine, best checkpoint by val macro-F1 "
                            f"(every {PROTO_DEFAULT['val_every']} episodes)"),
        ("GFSL evaluation", f"novel = {', '.join(R.ctx.novel)}; K ∈ {{1,3,5}}; {PROTO_DEFAULT['draws']} random draws of "
                            "the K shots per fold"),
        ("Episodes evaluation", f"{PROTO_DEFAULT['ep_N']}-way, Q={PROTO_DEFAULT['ep_Q']}, {PROTO_DEFAULT['n_episodes']} "
                                "episodes per fold, mean ± 95% CI"),
        ("YOLO-cls", "Ultralytics default recipe, 20 epochs, imgsz 224, batch 32"),
    ]
    df = pd.DataFrame(rows, columns=["Item", "Setting"])
    write_table(df, T / "T16_hyperparameters", "Implementation details and hyper-parameters")
    write_table(pd.DataFrame(ARCH, columns=["Model", "Architecture", "Pre-training"]), T / "T17_architectures",
                "Architectures compared")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run_aggregate(ctx, args):
    R = Results(ctx)
    out = ctx.paper_dir
    T, figs = out / "tables", out / "figures"
    if out.exists():
        shutil.rmtree(out)
    T.mkdir(parents=True)
    figs.mkdir(parents=True)
    summary = {"env": env_info(), "classes": R.classes, "counts": R.meta["counts"], "novel": list(ctx.novel),
               "audit": {k: R.meta.get(k) for k in ("n_groups", "sequence_test", "deep_duplicates",
                                                    "label_conflict_groups", "image_size_summary",
                                                    "temporal_grouping", "train_only_classes", "evaluable_classes",
                                                    "locations_per_class", "videos_per_class", "videos")}}
    sections = []
    for name, fn in (("Dataset", table_dataset), ("Leakage", table_leakage), ("Main benchmark", table_main),
                     ("Leave-one-video-out", table_lovo),
                     ("Generalized few-shot", table_gfsl), ("λ/τ selection", table_tune),
                     ("Ablation", table_ablation), ("Imbalance", table_imbalance),
                     ("Label efficiency", table_labeleff), ("Robustness / data quality", table_robustness),
                     ("Mixed defects", table_mixed), ("XAI verification", table_xai),
                     ("Embedding", table_embed), ("Efficiency", table_efficiency)):
        try:
            md = fn(R, T, figs, summary)
            sections.append((name, md))
        except Exception as ex:
            import traceback

            traceback.print_exc()
            sections.append((name, f"(failed: {ex!r})"))
    try:
        table_hparams(R, T, summary)
    except Exception as ex:
        log(f"hyper-parameter table failed: {ex!r}")
    # copy figures from audit / analyses
    for src in [ctx.audit_dir / "figures", ctx.analysis_dir / "xai", ctx.analysis_dir / "embedding"]:
        if src.exists():
            for f in list(src.glob("*.png")) + list(src.glob("*.pdf")):
                shutil.copy2(f, figs / f.name)
    save_json(summary, out / "results_summary.json")
    from .plans import status as _status  # noqa: F401

    loc = R.meta.get("locations_per_class") or {}
    vids = R.meta.get("videos_per_class") or {}
    lines = ["# Results summary (auto-generated)", "",
             "Classes (images / separate locations / videos): " + ", ".join(
                 f"{c} ({n} / {loc.get(c, '?')} / {vids.get(c, '?')})" for c, n in R.meta["counts"].items()),
             f"Source videos: {len(R.meta.get('videos') or [])}; grouping gap: "
             f"{(R.meta.get('temporal_grouping') or {}).get('gap_frames', '–')} frames",
             f"Classes tested: {', '.join(R.classes[c] for c in R.tested)}"
             + (f"; trained on but never tested (one location each): {', '.join(R.train_only)}" if R.train_only else ""),
             f"Novel (rare) classes for the few-shot protocol: {', '.join(ctx.novel)}", ""]
    for name, md in sections:
        lines += [f"## {name}", "", md if md else "_not available yet (plan not run)_", ""]
    (out / "RESULTS_SUMMARY.md").write_text("\n".join(lines))
    # bundle
    zpath = ctx.work_dir / "paper_bundle.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file():
                z.write(f, Path("paper") / f.relative_to(out))
        for f in [ctx.audit_dir / "audit_meta.json", ctx.audit_dir / "dataset_table.csv",
                  ctx.audit_dir / "fold_composition.csv", ctx.audit_dir / "label_conflicts.csv",
                  ctx.audit_dir / "videos.csv", ctx.work_dir / "chosen_hparams.json"]:
            if f.exists():
                z.write(f, Path("meta") / f.name)
        for f in ctx.analysis_dir.rglob("*.json") if ctx.analysis_dir.exists() else []:
            z.write(f, Path("analysis") / f.relative_to(ctx.analysis_dir))
    log(f"Tables  -> {T}")
    log(f"Figures -> {figs}")
    log(f"Summary -> {out / 'RESULTS_SUMMARY.md'}")
    log(f"Bundle  -> {zpath}   (send this file back for the manuscript revision)")

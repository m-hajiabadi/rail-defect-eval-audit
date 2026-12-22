"""Tests for the parts of railfsl that do not need torch:
episode sampling, K-shot sampling, splits, metrics, and the aggregation of
fake run outputs into tables/figures. Usage:
    python tests/test_numpy_parts.py <work_dir_after_audit>
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railfsl.common import make_ctx, save_json  # noqa: E402
from railfsl.data import EpisodeSampler, sample_kshot  # noqa: E402
from railfsl.metrics import (classification_metrics, gfsl_metrics, group_bootstrap, macro_f1_fn,  # noqa: E402
                             mcnemar_exact)
from railfsl.tensors_meta import CORRUPTIONS  # noqa: E402


def test_sampler(labels, groups):
    pool = np.arange(len(labels))
    classes = sorted(set(labels.tolist()))
    s = EpisodeSampler(labels, groups, pool, classes, seed=0)
    for _ in range(300):
        si, sy, qi, qy, cls = s.sample(7, 5, 10)
        assert len(set(sy.tolist())) == len(cls)
        for j in range(len(cls)):
            sg = set(groups[si[sy == j]].tolist())
            qg = set(groups[qi[qy == j]].tolist())
            if s.by_class[cls[j]] and len(s.by_class[cls[j]]) >= 2:
                assert not (sg & qg), "support/query share a near-duplicate group"
            assert (sy == j).sum() <= 5 and (qy == j).sum() <= 10
            assert set(labels[si[sy == j]].tolist()) == {cls[j]}
    print(f"  sampler OK (fallback rate {s.fallbacks / s.calls:.3f})")


def test_kshot(labels, groups):
    rng = np.random.default_rng(0)
    sh = sample_kshot(labels, np.arange(len(labels)), [0, 2, 3], 5, rng, groups)
    for c, v in sh.items():
        assert len(v) == min(5, (labels == c).sum())
        assert len(set(v.tolist())) == len(v)
    print("  k-shot sampling OK", {c: len(v) for c, v in sh.items()})


def test_splits(work, labels, groups):
    meta = json.load(open(work / "audit" / "audit_meta.json"))
    classes = meta["classes"]
    for prot in meta.get("protocols", ["group", "random"]):
        files = sorted((work / "splits" / prot).glob("fold*.json"))
        to_names = (meta.get("train_only_classes_video_protocol") if prot == "video"
                    else meta.get("train_only_classes")) or []
        to_cls = [classes.index(c) for c in to_names] if prot != "random" else []
        seen = np.zeros(len(labels), int)
        cross = 0
        for p in files:
            d = json.load(open(p))
            tr, va, te = map(np.asarray, (d["train"], d["val"], d["test"]))
            assert len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0 and len(set(tr) & set(va)) == 0
            assert not np.isin(labels[te], to_cls).any(), "a train-only class appears in a test set"
            assert not np.isin(labels[va], to_cls).any(), "a train-only class appears in a validation set"
            if to_cls:
                assert np.isin(np.nonzero(np.isin(labels, to_cls))[0], tr).all(), "train-only images missing from train"
            seen[te] += 1
            cross += len(set(groups[te]) & set(groups[np.concatenate([tr, va])]))
            if prot == "video":
                from railfsl.audit import video_frame

                rel = pd.read_csv(work / "audit" / "index.csv")["relpath"].tolist()
                vt = {video_frame(rel[i])[0] for i in te}
                assert len(vt) == 1 and vt == {d["held_out_video"]}, "a video fold must test exactly one video"
                assert not ({video_frame(rel[i])[0] for i in va if video_frame(rel[i])} & vt), "held-out video in val"
                to_groups = set(groups[np.isin(labels, to_cls)].tolist())  # whole train-only groups stay in train
                assert not ({video_frame(rel[i])[0] for i in tr if video_frame(rel[i])
                             and groups[i] not in to_groups} & vt), "held-out video in train"
        testable = ~np.isin(labels, to_cls)
        if prot != "video":
            assert (seen[testable] <= 1).all() and (seen[~testable] == 0).all()
            if prot == "random" or not to_cls:
                assert (seen == 1).all(), "each image must be tested exactly once"
        if prot in ("group", "video"):
            assert cross == 0, f"a group crosses train/test in the {prot} protocol"
        print(f"  splits[{prot}] OK ({len(files)} folds; train-only classes {to_names}); "
              f"groups shared between test and train: {cross}; tested once: {(seen == 1).mean():.1%}")


def test_metrics():
    y = np.array([0, 0, 1, 1, 2, 2, 2, 3])
    p = np.array([0, 1, 1, 1, 2, 2, 0, 3])
    pr = np.eye(4)[p] * 0.7 + 0.075
    m = classification_metrics(y, p, 5, list("abcde"), probs=np.c_[pr, np.zeros(8)])
    assert abs(m["accuracy"] - 6 / 8) < 1e-9 and "e" not in m["classes_present"]
    g = gfsl_metrics(y, p, [0, 1], [2, 3], 5, list("abcde"))
    assert g["harmonic_mean"] is not None
    gb = group_bootstrap(y, p, np.arange(8), macro_f1_fn(5), n_boot=50)
    mc = mcnemar_exact(y == p, y == y)
    print("  metrics OK", round(m["macro_f1"], 3), gb, mc)


def make_fake_runs(ctx, labels, groups, classes):
    """Write outputs with the same schema as the real engines."""
    rng = np.random.default_rng(0)
    C = len(classes)
    novel = [classes.index(c) for c in ctx.novel]

    def preds_for(te, acc):
        y = labels[te]
        p = np.where(rng.random(len(te)) < acc, y, rng.integers(0, C, len(te)))
        pr = np.full((len(te), C), 0.02)
        pr[np.arange(len(te)), p] = 0.88
        return y, p, pr

    def gfsl_block(acc):
        out = {}
        for K in (1, 3, 5):
            a = acc - 0.1 / K
            out[str(K)] = {"macro_f1": a, "macro_f1_std": 0.02, "novel_recall": a - 0.1, "base_recall": a + 0.05,
                           "harmonic_mean": a - 0.03, "accuracy": a + 0.05, "balanced_accuracy": a,
                           "per_class_recall": {c: a for c in classes}, "k_eff": {classes[c]: K for c in novel}}
        return out

    def episodes_block(acc):
        return {str(K): {"acc_mean": acc - 0.05 / K, "acc_ci95": 0.01, "acc_std": 0.1, "n_episodes": 1000,
                         "macro_f1_mean": acc - 0.06, "mean_shots_per_class": K, "group_fallback_rate": 0.0,
                         "n_way": 3, "query_per_class": 5} for K in (1, 3, 5)}

    def write(plan, run, prot, f, acc, kind="sup", gf=False, extras=()):
        d = ctx.runs_dir / plan / run / f"{prot}_fold{f}"
        d.mkdir(parents=True, exist_ok=True)
        sp = json.load(open(ctx.splits_dir / prot / f"fold{f}.json"))
        te = np.asarray(sp["test"])
        y, p, pr = preds_for(te, acc)
        np.savez_compressed(d / "preds.npz", idx=te, y_true=y, y_pred=p, probs=pr.astype(np.float16))
        m = {"fold": f, "test": classification_metrics(y, p, C, classes, probs=pr), "n_params": 23_500_000}
        if gf:
            m["gfsl"] = gfsl_block(acc)
            m["episodes"] = episodes_block(acc)
            m["val_gfsl"] = {"macro_f1": acc - 0.02, "harmonic_mean": acc - 0.05}
        save_json(m, d / "metrics.json")
        if "robustness" in extras:
            r = {"clean": {"macro_f1": acc, "accuracy": acc, "balanced_accuracy": acc}, "corruptions": {}}
            for k, (pn, sev) in CORRUPTIONS.items():
                r["corruptions"][k] = {"param": pn, "levels": [{"severity": i + 1, "value": v, "macro_f1": acc * (1 - 0.1 * i),
                                                                 "accuracy": acc, "balanced_accuracy": acc}
                                                                for i, v in enumerate(sev)]}
            save_json(r, d / "robustness.json")
        if "mixed" in extras:
            save_json({"left_right": {"top1_is_one_of_the_two": 0.8, "top2_contains_both": 0.4},
                       "top_bottom": {"top1_is_one_of_the_two": 0.7, "top2_contains_both": 0.3}, "n_pairs": 600},
                      d / "mixed_defects.json")
        if "embed" in extras:
            np.savez_compressed(d / "emb_test.npz", emb=rng.normal(size=(len(te), 16)).astype(np.float16), y=y,
                                groups=groups[te], idx=te)

    for f in range(5):
        for run, acc in (("sup-resnet50", 0.9), ("sup-densenet121", 0.91), ("sup-vgg19", 0.85),
                         ("sup-efficientnet_b4", 0.88), ("sup-convnext_tiny", 0.92), ("sup-swin_t", 0.9),
                         ("sup-mobilenet_v3_large", 0.86)):
            write("sup_main", run, "group", f, acc, extras=("robustness", "mixed", "embed"))
        write("proto_full", "ours-full", "group", f, 0.93, extras=("robustness", "mixed", "embed"))
        write("proto_full", "protonet-full", "group", f, 0.92, extras=("robustness",))
        write("yolo", "yolo11s-cls", "group", f, 0.89)
        for run, acc in (("ours-gfsl", 0.8), ("protonet-gfsl", 0.75), ("ce-base-nc", 0.7), ("frozen-nc", 0.5),
                         ("frozen-lr", 0.6)):
            write("gfsl", run, "group", f, acc, gf=True)
        for k in (1, 3, 5):
            write("gfsl", f"ce-finetune-K{k}", "group", f, 0.6 + 0.03 * k)
        write("leakage", "sup-resnet50", "random", f, 0.99)
        write("leakage", "ours-full", "random", f, 0.995)
    from railfsl.plans import TUNE_GRID, _tag, build_plan, video_folds
    for f in video_folds(ctx):
        write("lovo", "sup-resnet50", "video", f, 0.8)
        write("lovo", "ours-full", "video", f, 0.82)
        write("lovo", "frozen-lr", "video", f, 0.6)
    for f in range(3):
        for la, ta in TUNE_GRID:
            write("tune", f"proto-gfsl-lam{_tag(la)}-tau{_tag(ta)}", "group", f, 0.75 + 0.05 * la - 0.02 * ta, gf=True)
        for s in build_plan(ctx, "ablation"):
            write("ablation", s["name"], "group", f, 0.76, gf=True)
        for run in ("imb-ce-unweighted", "imb-focal"):
            write("imbalance", run, "group", f, 0.85)
        for k in (5, 10, 20, 50):
            write("labeleff", f"le-sup-resnet50-K{k}", "group", f, 0.4 + 0.008 * k)
            write("labeleff", f"le-ours-K{k}", "group", f, 0.5 + 0.007 * k)
    # analyses
    (ctx.analysis_dir / "xai").mkdir(parents=True, exist_ok=True)
    cur = list(np.linspace(1, 0.1, 21))
    save_json({"n_images": 10, "images": [], "results": {
        "CE ResNet-50": {m: {"deletion_auc": 0.3, "insertion_auc": 0.6, "deletion_curve": cur, "insertion_curve": cur[::-1]}
                         for m in ("gradcam", "gradcam++", "random", "center")} | {"sanity_spearman_vs_randomized": {"mean": 0.1, "std": 0.05}}}},
              ctx.analysis_dir / "xai" / "xai.json")
    (ctx.analysis_dir / "embedding").mkdir(parents=True, exist_ok=True)
    save_json({"Ours": {"n": 100, "dim": 128, "silhouette_cosine": 0.4, "davies_bouldin": 1.2,
                        "nn1_accuracy_other_groups": 0.9}}, ctx.analysis_dir / "embedding" / "embedding_metrics.json")
    (ctx.analysis_dir / "efficiency").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": "ResNet-50", "params_M": 23.5, "GFLOPs": 8.2, "cpu_latency_ms_b1": 50}]).to_csv(
        ctx.analysis_dir / "efficiency" / "efficiency.csv", index=False)
    save_json({"lam": 0.5, "tau": 0.1, "table": [], "supcon_helps_on_validation": True}, ctx.work_dir / "chosen_hparams.json")


if __name__ == "__main__":
    work = Path(sys.argv[1])
    data = sys.argv[2]
    idx = pd.read_csv(work / "audit" / "index.csv")
    labels, groups = idx["label"].to_numpy(), idx["group"].to_numpy()
    classes = json.load(open(work / "audit" / "audit_meta.json"))["classes"]
    print("tests:")
    test_sampler(labels, groups)
    test_kshot(labels, groups)
    test_splits(work, labels, groups)
    test_metrics()
    ctx = make_ctx(Namespace(data_dir=data, work_dir=str(work), cache_dir=None, img_size=224,
                             novel="auto", smoke=False))
    make_fake_runs(ctx, labels, groups, classes)
    print("fake runs written")

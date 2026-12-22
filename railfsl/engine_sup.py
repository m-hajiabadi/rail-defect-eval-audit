"""Supervised (cross-entropy) training of torchvision classifiers and LR-Net.

One recipe for every architecture (AdamW, warm-up + cosine schedule,
mixed precision, identical augmentation, best epoch chosen on the
*validation* split - never on the test fold)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from .common import log, save_json
from .data import sample_kshot
from .engine_common import (ClassifierPredictor, autocast, make_scaler, optimizer_step, predict, run_extras,
                            state_to_cpu, warmup_cosine)
from .fewshot_eval import cosine_logits, episodes_eval, gfsl_eval
from .losses import FocalLoss, class_weights
from .metrics import classification_metrics
from .models import build_classifier, count_params, head_module
from .tensors import AUG_PRESETS, MEM_FMT
from .defaults import SUP_DEFAULT



def _train_indices(cfg, index, split, fold):
    """Training indices, possibly restricted to classes / K-shot subsets."""
    labels, groups = index.labels, index.groups
    tr = np.asarray(split["train"])
    if cfg.get("train_classes"):
        ids = index.class_ids(cfg["train_classes"])
        tr = tr[np.isin(labels[tr], ids)]
    if cfg.get("novel_kshot"):  # GFSL baseline: all base images + K shots of each novel class
        novel = index.class_ids(cfg["novel"])
        rng = np.random.default_rng(cfg.get("seed", 0) * 100003 + int(cfg["novel_kshot"]) * 101)  # same as draw 0
        shots = sample_kshot(labels, tr, novel, int(cfg["novel_kshot"]), rng, groups)
        base_part = tr[~np.isin(labels[tr], novel)]
        tr = np.concatenate([base_part] + [shots[c] for c in novel])
    if cfg.get("kshot"):  # label-efficiency: K images per class
        rng = np.random.default_rng(1000 + fold * 31 + int(cfg["kshot"]))
        shots = sample_kshot(labels, tr, sorted(set(labels[tr].tolist())), int(cfg["kshot"]), rng, groups)
        tr = np.concatenate(list(shots.values()))
    return np.asarray(tr, dtype=np.int64)


def run_sup(ctx, index, store, split, cfg, out_dir, fold):
    cfg = {**SUP_DEFAULT, **cfg}
    dev = ctx.device
    t0 = time.time()
    labels, classes = index.labels, index.classes
    C = len(classes)
    tr = _train_indices(cfg, index, split, fold)
    out_classes = sorted(set(labels[tr].tolist())) if cfg.get("train_classes") else list(range(C))
    remap = -np.ones(C, dtype=np.int64)
    remap[out_classes] = np.arange(len(out_classes))
    model = build_classifier(cfg["model"], len(out_classes), cfg["pretrained"]).to(dev)
    model = model.to(memory_format=MEM_FMT)
    head = head_module(model, cfg["model"])
    head_ids = {id(p) for p in head.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    lr_b = cfg["lr_head"] if cfg["model"] == "lrnet" or not cfg["pretrained"] else cfg["lr_backbone"]
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": lr_b},
                             {"params": list(head.parameters()), "lr": cfg["lr_head"]}],
                            weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    steps_per_epoch = max(1, len(tr) // bs) if len(tr) >= bs else 1
    epochs = int(cfg["epochs"])
    if cfg.get("min_steps"):
        epochs = max(epochs, int(math.ceil(cfg["min_steps"] / steps_per_epoch)))
    max_steps_epoch = 3 if ctx.smoke else None
    if ctx.smoke:
        epochs = 1
    total = epochs * (min(steps_per_epoch, max_steps_epoch) if max_steps_epoch else steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total, cfg["warmup_frac"]))
    scaler = make_scaler(dev)
    # loss
    tr_lab = remap[labels[tr]]
    w = torch.tensor(class_weights(tr_lab, len(out_classes), "sqrt" if cfg["loss"] == "sqrt_wce" else "balanced"),
                     dtype=torch.float32, device=dev)
    if cfg["loss"] in ("wce", "sqrt_wce"):
        crit = nn.CrossEntropyLoss(weight=w)
    elif cfg["loss"] == "focal":
        crit = FocalLoss(2.0)
    elif cfg["loss"] == "focal_w":
        crit = FocalLoss(2.0, weight=w)
    else:
        crit = nn.CrossEntropyLoss()
    aug = AUG_PRESETS[cfg["aug"]]
    rng = np.random.default_rng(cfg.get("seed", 0) + fold)
    remap_t = torch.as_tensor(remap, device=dev)
    val_idx = np.asarray(split["val"])
    val_idx = val_idx[np.isin(labels[val_idx], out_classes)]
    best = {"score": -1.0, "epoch": -1, "state": None}
    hist = []
    # LR-Net keeps ~455 channels at full 224x224 resolution in its first block -> small evaluation batches
    pred_obj = ClassifierPredictor(model, C, out_classes, head, dev, eval_bs=16 if cfg["model"] == "lrnet" else 256)
    log(f"  train={len(tr)} val={len(val_idx)} test={len(split['test'])} epochs={epochs} steps/epoch={steps_per_epoch}")
    for ep in range(1, epochs + 1):
        model.train()
        if cfg["sampler"] == "balanced":
            cnt = np.bincount(tr_lab, minlength=len(out_classes)).astype(float)
            p = 1.0 / cnt[tr_lab]
            ep_idx = rng.choice(tr, size=len(tr), replace=True, p=p / p.sum())
            it = store.iterate(ep_idx, bs, shuffle=False, aug=aug, drop_last=len(tr) >= bs)
        else:
            it = store.iterate(tr, bs, shuffle=True, aug=aug, drop_last=len(tr) >= bs, rng=rng)
        run_loss, n_b = 0.0, 0
        for step, (x, b) in enumerate(it):
            if max_steps_epoch and step >= max_steps_epoch:
                break
            y = remap_t[torch.as_tensor(labels[b], device=dev)]
            with autocast(dev):
                out = model(x)
            loss = crit(out.float(), y)
            optimizer_step(loss, model, opt, scaler, sched, cfg["grad_clip"])
            run_loss += float(loss.detach())
            n_b += 1
        rec = {"epoch": ep, "train_loss": run_loss / max(1, n_b), "lr": opt.param_groups[-1]["lr"]}
        if len(val_idx):
            P = predict(pred_obj, store, val_idx, dev)
            vm = classification_metrics(labels[val_idx], P.argmax(1), C, classes)
            rec.update(val_macro_f1=vm["macro_f1"], val_accuracy=vm["accuracy"])
            score = vm["macro_f1"]
        else:
            score = ep  # no validation data: keep the last epoch
        hist.append(rec)
        if score >= best["score"]:
            best = {"score": score, "epoch": ep, "state": state_to_cpu(model)}
        log(f"  ep {ep:3d}/{epochs} loss {rec['train_loss']:.4f}" +
            (f" val-F1 {rec['val_macro_f1']:.4f}" if "val_macro_f1" in rec else ""))
    model.load_state_dict(best["state"])
    train_time = time.time() - t0

    import pandas as pd

    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
    result = {"config": cfg, "fold": fold, "n_train": int(len(tr)), "best_epoch": best["epoch"],
              "best_val": best["score"], "train_time_s": train_time, "n_params": count_params(model),
              "out_classes": [classes[c] for c in out_classes]}
    test_idx = np.asarray(split["test"])
    if cfg.get("post") != "features_only":
        P = predict(pred_obj, store, test_idx, dev)
        y_pred = P.argmax(1)
        result["test"] = classification_metrics(labels[test_idx], y_pred, C, classes, probs=P)
        np.savez_compressed(out_dir / "preds.npz", idx=test_idx, y_true=labels[test_idx], y_pred=y_pred,
                            probs=P.astype(np.float16))
        log(f"  TEST macro-F1 {result['test']['macro_f1']:.4f} | acc {result['test']['accuracy']:.4f} | "
            f"bal-acc {result['test']['balanced_accuracy']:.4f}")
    if cfg.get("post") in ("gfsl", "features_only"):
        # CE features + nearest-centroid few-shot evaluation (Chen et al. 2019 "Baseline")
        result.update(_post_gfsl(ctx, index, store, split, cfg, pred_obj, fold, out_dir))
    if fold in tuple(cfg["extras_folds"]) and cfg["extras"]:
        run_extras(pred_obj, store, split, index, dev, out_dir, cfg["extras"], ctx.smoke)
    if fold in tuple(cfg["ckpt_folds"]):
        torch.save({"state_dict": model.state_dict(), "model": cfg["model"], "n_out": len(out_classes),
                    "out_classes": out_classes}, out_dir / "model.pt")
    pred_obj.close()
    save_json(result, out_dir / "metrics.json")
    del model, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
    return result


@torch.no_grad()
def _post_gfsl(ctx, index, store, split, cfg, pred_obj, fold, out_dir):
    dev = ctx.device
    allidx = np.arange(index.n)
    _, feats = predict(pred_obj, store, allidx, dev, want_feats=True)
    E = torch.as_tensor(feats, device=dev)
    novel = index.class_ids(cfg["novel"])
    base = [c for c in range(len(index.classes)) if c not in novel]
    draws = 2 if ctx.smoke else cfg["draws"]
    gf, pred5 = gfsl_eval(E, cosine_logits, index, split, base, novel, cfg["gfsl_K"], draws, cfg.get("seed", 0),
                          split["test"], "nc", keep_pred_K=max(cfg["gfsl_K"]))
    ep = episodes_eval(E, cosine_logits, index, novel, cfg["ep_N"], cfg["ep_K"], cfg["ep_Q"],
                       10 if ctx.smoke else cfg["n_episodes"], cfg.get("seed", 0))
    if pred5 is not None:
        np.savez_compressed(out_dir / "gfsl_preds.npz", idx=split["test"], y_true=index.labels[split["test"]],
                            y_pred=pred5)
    np.savez_compressed(out_dir / "emb_test.npz", emb=feats[split["test"]].astype(np.float16),
                        y=index.labels[split["test"]], groups=index.groups[split["test"]], idx=split["test"])
    return {"gfsl": gf, "episodes": ep}

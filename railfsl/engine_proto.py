"""Episodic training of the prototypical network with an auxiliary supervised
contrastive loss (the proposed method), plus all its ablation switches.

    L = w_cls * L_proto(query | prototypes of support)  +  lam * L_SupCon(z, y; tau)

Modes
  full      train on all 7 classes; test = prototypes from all training images
  gfsl      train on base classes only; evaluate generalized few-shot (base +
            K-shot novel prototypes) and novel-only N-way K-shot episodes
  labeleff  train/test with only K labelled images per class (label efficiency)
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .common import log, save_json
from .data import EpisodeSampler, sample_kshot
from .engine_common import (ProtoPredictor, autocast, embed_all, make_scaler, optimizer_step, predict,
                            prototypes_from, run_extras, state_to_cpu, warmup_cosine)
from .fewshot_eval import episodes_eval, gfsl_eval
from .losses import supcon_loss
from .metrics import classification_metrics
from .models import ProtoNet, count_params
from .tensors import AUG_PRESETS, MEM_FMT
from .defaults import PROTO_DEFAULT



def _pools(cfg, index, split, fold):
    labels, groups = index.labels, index.groups
    C = len(index.classes)
    novel = index.class_ids(cfg["novel"])
    tr = np.asarray(split["train"])
    if cfg["mode"] == "gfsl":
        train_classes = [c for c in range(C) if c not in novel]
    else:
        train_classes = list(range(C))
    tr = tr[np.isin(labels[tr], train_classes)]
    if cfg["mode"] == "labeleff":
        rng = np.random.default_rng(1000 + fold * 31 + int(cfg["kshot"]))  # same subset as the CE baseline
        shots = sample_kshot(labels, tr, sorted(set(labels[tr].tolist())), int(cfg["kshot"]), rng, groups)
        tr = np.concatenate(list(shots.values()))
    present = sorted(set(labels[tr].tolist()))
    return tr, present, novel


def run_proto(ctx, index, store, split, cfg, out_dir, fold):
    cfg = {**PROTO_DEFAULT, **cfg}
    dev = ctx.device
    t0 = time.time()
    labels, groups, classes = index.labels, index.groups, index.classes
    C = len(classes)
    tr, train_classes, novel = _pools(cfg, index, split, fold)
    base = [c for c in range(C) if c not in novel]
    model = ProtoNet(cfg["backbone"], cfg["emb_dim"], cfg["hidden"], cfg["pretrained"], cfg["metric"],
                     cfg["supcon_head"]).to(dev).to(memory_format=MEM_FMT)
    head_ids = {id(p) for p in model.head_parameters()}
    bb = [p for p in model.parameters() if id(p) not in head_ids]
    lr_b = cfg["lr_backbone"] if cfg["pretrained"] else cfg["lr_head"]
    groups_opt = [{"params": bb, "lr": lr_b}]
    if model.head_parameters():  # empty when the projection head is ablated (emb_dim=0)
        groups_opt.append({"params": model.head_parameters(), "lr": cfg["lr_head"]})
    opt = torch.optim.AdamW(groups_opt, weight_decay=cfg["weight_decay"])
    E_total = 6 if ctx.smoke else int(cfg["episodes"])
    val_every = 3 if ctx.smoke else int(cfg["val_every"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(E_total, cfg["warmup_frac"]))
    scaler = make_scaler(dev)
    aug = AUG_PRESETS[cfg["aug"]]
    sampler = EpisodeSampler(labels, groups, tr, train_classes, seed=cfg.get("seed", 0) * 7 + fold,
                             group_disjoint=cfg["group_disjoint"])
    n_way = cfg["n_way"] or len(train_classes)
    k_shot, q_query = int(cfg["k_shot"]), int(cfg["q_query"])
    if cfg["mode"] == "labeleff":  # K labelled images per class: split them into support/query
        k_shot = max(1, int(cfg["kshot"]) // 2)
        q_query = max(1, int(cfg["kshot"]) - k_shot)
    val_idx = np.asarray(split["val"])
    val_idx = val_idx[np.isin(labels[val_idx], train_classes)]
    lab_t = torch.as_tensor(labels, device=dev)
    best = {"score": -1.0, "episode": 0, "state": None}
    hist, run = [], {"loss": 0.0, "cls": 0.0, "con": 0.0, "acc": 0.0, "n": 0}
    log(f"  mode={cfg['mode']} train-pool={len(tr)} classes={[classes[c] for c in train_classes]} "
        f"episodes={E_total} {n_way}-way {k_shot}-shot {q_query}-query lam={cfg['lam']} tau={cfg['tau']}")
    for ep in range(1, E_total + 1):
        model.train()
        s_idx, s_y, q_idx, q_y, _ = sampler.sample(n_way, k_shot, q_query)
        if len(q_idx) == 0:
            continue
        x = store.batch(np.concatenate([s_idx, q_idx]), aug)
        with autocast(dev):
            z = model(x)
        z = z.float()
        ns = len(s_idx)
        zs, zq = z[:ns], z[ns:]
        ys = torch.as_tensor(s_y, device=dev)
        yq = torch.as_tensor(q_y, device=dev)
        nw = int(ys.max().item()) + 1
        protos = torch.stack([zs[ys == j].mean(0) for j in range(nw)])
        logits = model.logits(zq, protos)
        l_cls = F.cross_entropy(logits, yq)
        loss = cfg["w_cls"] * l_cls
        l_con = torch.zeros((), device=dev)
        if cfg["lam"] > 0:
            zc, yc = (z, torch.cat([ys, yq])) if cfg["scope"] == "all" else (zs, ys)
            if model.proj is not None:
                zc = model.proj(zc)
            l_con = supcon_loss(zc, yc, cfg["tau"])
            loss = loss + cfg["lam"] * l_con
        optimizer_step(loss, model, opt, scaler, sched, cfg["grad_clip"])
        run["loss"] += float(loss.detach())
        run["cls"] += float(l_cls.detach())
        run["con"] += float(l_con.detach())
        run["acc"] += float((logits.argmax(1) == yq).float().mean())
        run["n"] += 1
        if ep % val_every == 0 or ep == E_total:
            rec = {"episode": ep, **{k: run[k] / max(1, run["n"]) for k in ("loss", "cls", "con", "acc")},
                   "lr": opt.param_groups[-1]["lr"]}
            run = {"loss": 0.0, "cls": 0.0, "con": 0.0, "acc": 0.0, "n": 0}
            score = ep
            if len(val_idx):
                Etr = embed_all(model, store, tr, dev)
                protos_full = prototypes_from(Etr, lab_t[torch.as_tensor(tr, device=dev)], C)
                P = predict(ProtoPredictor(model, protos_full), store, val_idx, dev)
                vm = classification_metrics(labels[val_idx], P.argmax(1), C, classes)
                rec["val_macro_f1"] = vm["macro_f1"]
                score = vm["macro_f1"]
            hist.append(rec)
            if score >= best["score"]:
                best = {"score": score, "episode": ep, "state": state_to_cpu(model)}
            log(f"  ep {ep:5d}/{E_total} loss {rec['loss']:.4f} (proto {rec['cls']:.4f}, supcon {rec['con']:.4f}) "
                f"train-acc {rec['acc']:.3f}" + (f" val-F1 {rec['val_macro_f1']:.4f}" if "val_macro_f1" in rec else ""))
    model.load_state_dict(best["state"])
    train_time = time.time() - t0

    import pandas as pd

    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
    result = {"config": cfg, "fold": fold, "n_train_pool": int(len(tr)), "best_episode": best["episode"],
              "best_val": best["score"], "train_time_s": train_time, "n_params": count_params(model),
              "episode_group_fallback_rate": sampler.fallbacks / max(1, sampler.calls)}
    E = embed_all(model, store, np.arange(index.n), dev)
    test_idx = np.asarray(split["test"])
    logit_fn = model.logits

    if cfg["mode"] in ("full", "labeleff"):
        protos = prototypes_from(E[torch.as_tensor(tr, device=dev)], lab_t[torch.as_tensor(tr, device=dev)], C)
        pred_obj = ProtoPredictor(model, protos)
        P = predict(pred_obj, store, test_idx, dev)
        y_pred = P.argmax(1)
        result["test"] = classification_metrics(labels[test_idx], y_pred, C, classes, probs=P)
        np.savez_compressed(out_dir / "preds.npz", idx=test_idx, y_true=labels[test_idx], y_pred=y_pred,
                            probs=P.astype(np.float16))
        log(f"  TEST macro-F1 {result['test']['macro_f1']:.4f} | acc {result['test']['accuracy']:.4f} | "
            f"bal-acc {result['test']['balanced_accuracy']:.4f}")
        if fold in tuple(cfg["extras_folds"]) and cfg["extras"]:
            run_extras(pred_obj, store, split, index, dev, out_dir, cfg["extras"], ctx.smoke)
        if fold in tuple(cfg["ckpt_folds"]):
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "protos": protos.cpu()}, out_dir / "model.pt")

    if cfg["mode"] == "gfsl":
        draws = 2 if ctx.smoke else cfg["draws"]
        n_ep = 10 if ctx.smoke else cfg["n_episodes"]
        with torch.no_grad():
            gf, pred5 = gfsl_eval(E, logit_fn, index, split, base, novel, cfg["gfsl_K"], draws, cfg.get("seed", 0),
                                  test_idx, "nc", keep_pred_K=max(cfg["gfsl_K"]))
            # validation GFSL score (used only for hyper-parameter selection)
            vg, _ = gfsl_eval(E, logit_fn, index, split, base, novel, [5], max(2, draws // 2), cfg.get("seed", 0) + 99,
                              np.asarray(split["val"]), "nc")
            ep_res = episodes_eval(E, logit_fn, index, novel, cfg["ep_N"], cfg["ep_K"], cfg["ep_Q"], n_ep,
                                   cfg.get("seed", 0), group_disjoint=True)
        result.update(gfsl=gf, val_gfsl=vg["5"], episodes=ep_res)
        if pred5 is not None:
            np.savez_compressed(out_dir / "gfsl_preds.npz", idx=test_idx, y_true=labels[test_idx], y_pred=pred5)
        k5 = str(max(cfg["gfsl_K"]))
        log(f"  GFSL K={k5}: macro-F1 {gf[k5]['macro_f1']:.4f} | novel recall {gf[k5]['novel_recall']} | "
            f"H {gf[k5]['harmonic_mean']}")
        if fold in tuple(cfg["ckpt_folds"]):
            torch.save({"state_dict": model.state_dict(), "cfg": cfg}, out_dir / "model.pt")
        np.savez_compressed(out_dir / "emb_test.npz", emb=E[torch.as_tensor(test_idx, device=dev)].cpu().numpy().astype(np.float16),
                            y=labels[test_idx], groups=groups[test_idx], idx=test_idx)

    if cfg["mode"] == "full" and "embed" not in cfg["extras"]:
        np.savez_compressed(out_dir / "emb_test.npz", emb=E[torch.as_tensor(test_idx, device=dev)].cpu().numpy().astype(np.float16),
                            y=labels[test_idx], groups=groups[test_idx], idx=test_idx)
    save_json(result, out_dir / "metrics.json")
    del model, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
    return result

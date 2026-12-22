"""Training utilities shared by the supervised and prototypical engines:
AMP, LR schedule, predictors, prediction loops and the inline extra
evaluations (robustness/data-quality, mixed-defect test, embedding export)."""
from __future__ import annotations

import math
import os
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn

from .common import log, save_json
from .metrics import classification_metrics
from .tensors import CORRUPTIONS, MEM_FMT, ImageStore, apply_corruption, make_composites


# --------------------------------------------------------------------------- #
# AMP / optimisation helpers
# --------------------------------------------------------------------------- #
AMP = os.environ.get("RAIL_AMP", "1") != "0"  # set RAIL_AMP=0 to train in fp32


def autocast(device: str):
    if device == "cuda" and AMP:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_scaler(device: str):
    enabled = device == "cuda" and AMP
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def warmup_cosine(total_steps: int, warmup_frac: float = 0.05, min_factor: float = 0.01):
    w = max(1, int(round(warmup_frac * total_steps)))

    def f(step):
        if step < w:
            return (step + 1) / w
        prog = min(1.0, (step - w) / max(1, total_steps - w))
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * prog))

    return f


def optimizer_step(loss, model, opt, scaler, sched, clip):
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    if clip and clip > 0:
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)
    scaler.update()
    if sched is not None:
        sched.step()


def state_to_cpu(model: nn.Module) -> dict:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


# --------------------------------------------------------------------------- #
# Predictors: a common interface over classifiers and prototype models
# --------------------------------------------------------------------------- #
class ClassifierPredictor:
    """Wraps a classifier whose outputs correspond to `out_classes` (global ids)."""

    def __init__(self, model, n_classes, out_classes, head: nn.Module, device, eval_bs: int = 256):
        self.model, self.n_classes, self.device = model, n_classes, device
        self.eval_bs = eval_bs
        oc = [int(c) for c in out_classes]
        self.identity = oc == list(range(n_classes))
        self.out_classes = torch.as_tensor(oc, dtype=torch.long)
        self._feat = None
        self._hook = head.register_forward_hook(self._grab)

    def _grab(self, module, inp, out):
        self._feat = inp[0]

    def forward(self, x):
        out = self.model(x).float()
        if not self.identity:
            full = torch.full((out.shape[0], self.n_classes), -1e4, device=out.device)
            full[:, self.out_classes.to(out.device)] = out
            out = full
        return out, self._feat.float()

    def logits(self, x):
        return self.forward(x)[0]

    def close(self):
        self._hook.remove()


class ProtoPredictor:
    """Prototype classifier: protos is a [n_classes, d] tensor; rows of classes
    without any support image are NaN and receive a -inf-like logit."""

    def __init__(self, model, protos: torch.Tensor, eval_bs: int = 256):
        self.model = model
        self.eval_bs = eval_bs
        self.valid = ~torch.isnan(protos).any(1)
        self.protos = torch.nan_to_num(protos, nan=0.0)

    def forward(self, x):
        z = self.model(x).float()
        out = self.model.logits(z, self.protos)
        return out.masked_fill(~self.valid.to(out.device).unsqueeze(0), -1e4), z

    def logits(self, x):
        return self.forward(x)[0]

    def close(self):
        pass


def _is_oom(e: Exception) -> bool:
    return "out of memory" in str(e).lower()


def _batched(fn, n, bs, holder=None):
    """Run fn(start, stop) over [0, n) in chunks; on CUDA out-of-memory halve the
    chunk size and retry (the reduced size is remembered on `holder`)."""
    out, s = [], 0
    while s < n:
        try:
            out.append(fn(s, min(n, s + bs)))
            s += bs
        except RuntimeError as e:
            if not _is_oom(e) or bs <= 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            if holder is not None:
                holder.eval_bs = bs
            log(f"  (out of GPU memory - evaluation batch size reduced to {bs})")
    return out


@torch.no_grad()
def predict(predictor, store: ImageStore, idx, device, bs=None, corruption=None, seed=0, want_feats=False):
    """Returns probs [n, C] (numpy float32) and optionally features."""
    predictor.model.eval()
    idx = np.asarray(idx)
    bs = bs or getattr(predictor, "eval_bs", 256)

    def step(a, b):
        sel = idx[a:b]
        if corruption is None:
            x = store.batch(sel)
        else:
            x01 = apply_corruption(store.raw(sel), corruption[0], corruption[1], seed=seed + a)
            x = store.normalize(x01).contiguous(memory_format=MEM_FMT)
        with autocast(device):
            lg, f = predictor.forward(x)
        return torch.softmax(lg.float(), 1).cpu(), (f.float().cpu() if want_feats else None)

    res = _batched(step, len(idx), bs, predictor)
    P = torch.cat([r[0] for r in res]).numpy().astype(np.float32) if res else np.zeros((0, 1), np.float32)
    if want_feats:
        return P, torch.cat([r[1] for r in res]).numpy()
    return P


@torch.no_grad()
def embed_all(model, store: ImageStore, idx, device, bs=256) -> torch.Tensor:
    model.eval()
    idx = np.asarray(idx)

    def step(a, b):
        with autocast(device):
            return model(store.batch(idx[a:b])).float()

    out = _batched(step, len(idx), getattr(model, "eval_bs", bs), model)
    return torch.cat(out) if out else torch.zeros(0, 1, device=device)


def prototypes_from(emb: torch.Tensor, labels_t: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Class means; NaN rows for classes without examples."""
    d = emb.shape[1]
    protos = torch.full((n_classes, d), float("nan"), device=emb.device)
    for c in range(n_classes):
        m = labels_t == c
        if m.any():
            protos[c] = emb[m].mean(0)
    return protos


# --------------------------------------------------------------------------- #
# Inline extra evaluations
# --------------------------------------------------------------------------- #
def robustness_eval(predictor, store, test_idx, labels, n_classes, class_names, device, out_dir, smoke=False):
    res = {"clean": {}, "corruptions": {}}
    P = predict(predictor, store, test_idx, device)
    m = classification_metrics(labels[test_idx], P.argmax(1), n_classes, class_names)
    res["clean"] = {k: m[k] for k in ("macro_f1", "accuracy", "balanced_accuracy")}
    kinds = list(CORRUPTIONS.items())
    if smoke:
        kinds = kinds[:2]
    for kind, (pname, sevs) in kinds:
        res["corruptions"][kind] = {"param": pname, "levels": []}
        for lvl, v in enumerate(sevs[:2] if smoke else sevs, start=1):
            P = predict(predictor, store, test_idx, device, corruption=(kind, v), seed=1000 * lvl)
            m = classification_metrics(labels[test_idx], P.argmax(1), n_classes, class_names)
            res["corruptions"][kind]["levels"].append(
                {"severity": lvl, "value": v, **{k: m[k] for k in ("macro_f1", "accuracy", "balanced_accuracy")}})
    save_json(res, out_dir / "robustness.json")
    return res


@torch.no_grad()
def mixed_defect_eval(predictor, store, test_idx, labels, device, out_dir, n_pairs=600, seed=0):
    """Composite images made of two halves with different defect classes.
    Reports how often the model's top-2 classes recover both defects."""
    rng = np.random.default_rng(seed)
    test_idx = np.asarray(test_idx)
    if len(np.unique(labels[test_idx])) < 2:
        return None
    a_list, b_list = [], []
    while len(a_list) < n_pairs:
        a, b = rng.choice(test_idx, 2, replace=False)
        if labels[a] != labels[b]:
            a_list.append(a)
            b_list.append(b)
    a_arr, b_arr = np.asarray(a_list), np.asarray(b_list)
    out = {}
    for split_name, vertical in (("left_right", True), ("top_bottom", False)):
        def step(a, b, vertical=vertical):
            x = make_composites(store, a_arr[a:b], b_arr[a:b], vertical_split=vertical)
            with autocast(device):
                return torch.softmax(predictor.logits(x).float(), 1).cpu()

        P = torch.cat(_batched(step, n_pairs, min(128, getattr(predictor, "eval_bs", 128)), predictor)).numpy()
        top2 = np.argsort(-P, 1)[:, :2]
        ya, yb = labels[a_arr], labels[b_arr]
        both = np.mean([(ya[i] in top2[i]) and (yb[i] in top2[i]) for i in range(n_pairs)])
        one = np.mean([top2[i, 0] in (ya[i], yb[i]) for i in range(n_pairs)])
        out[split_name] = {"top1_is_one_of_the_two": float(one), "top2_contains_both": float(both)}
    # chance level for top2_contains_both with C classes and uniform guessing
    out["n_pairs"] = n_pairs
    save_json(out, out_dir / "mixed_defects.json")
    return out


def export_embeddings(predictor, store, idx, labels, groups, device, out_dir, name="emb_test.npz"):
    P, F_ = predict(predictor, store, idx, device, want_feats=True)
    np.savez_compressed(out_dir / name, emb=F_.astype(np.float16), y=labels[idx], groups=groups[idx],
                        idx=np.asarray(idx), probs=P.astype(np.float16))


def run_extras(predictor, store, split, index, device, out_dir, extras, smoke=False):
    labels, groups = index.labels, index.groups
    C, names = len(index.classes), index.classes
    if "robustness" in extras:
        log("  extra: robustness / data-quality evaluation")
        robustness_eval(predictor, store, split["test"], labels, C, names, device, out_dir, smoke)
    if "mixed" in extras:
        log("  extra: mixed-defect composite test")
        mixed_defect_eval(predictor, store, split["test"], labels, device, out_dir, n_pairs=40 if smoke else 600)
    if "embed" in extras:
        export_embeddings(predictor, store, split["test"], labels, groups, device, out_dir)

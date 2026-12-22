"""YOLO classification baselines (Ultralytics YOLOv8-cls / YOLO11-cls).

The dataset has image-level labels only (no bounding boxes), so detection
models cannot be trained on it; the classification variants of the YOLO
families are the closest fair comparison. Ultralytics' own training recipe
(augmentation, optimiser) is used unchanged."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np

from .common import log, save_json
from .metrics import classification_metrics
from .defaults import YOLO_DEFAULT



def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_yolo_tree(index, split, root: Path):
    """ImageFolder-style tree: root/{train,val}/<class>/<file>. Every class gets
    at least one validation image (borrowed from train if the split has none;
    validation is only used by Ultralytics to pick the best epoch)."""
    labels, classes = index.labels, index.classes
    if root.exists():
        shutil.rmtree(root)
    tr, va = list(split["train"]), list(split["val"])
    for c in range(len(classes)):
        if not any(labels[i] == c for i in va):
            cand = [i for i in tr if labels[i] == c]
            if cand:
                va.append(cand[0])
    for role, ids in (("train", tr), ("val", va)):
        for c in classes:
            (root / role / c).mkdir(parents=True, exist_ok=True)
        for i in ids:
            src = index.root / index.relpaths[i]
            _link(src, root / role / classes[labels[i]] / f"{i:05d}_{src.name}")
    return root


def run_yolo(ctx, index, store, split, cfg, out_dir, fold):
    cfg = {**YOLO_DEFAULT, **cfg}
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError("ultralytics is not installed - run `pip install ultralytics` first") from e
    t0 = time.time()
    data_root = build_yolo_tree(index, split, ctx.work_dir / "yolo_data" / f"{out_dir.parent.name}_{out_dir.name}")
    model = YOLO(cfg["weights"])
    epochs = 1 if ctx.smoke else cfg["epochs"]
    model.train(data=str(data_root), epochs=epochs, imgsz=cfg["imgsz"], batch=cfg["batch"], seed=cfg["seed"],
                project=str(out_dir / "ultralytics"), name="train", exist_ok=True, plots=False, verbose=False,
                workers=2)
    best = getattr(getattr(model, "trainer", None), "best", None)
    if not best or not Path(best).exists():
        cands = sorted((out_dir / "ultralytics").rglob("best.pt"))
        best = cands[-1] if cands else None
    m = YOLO(str(best)) if best else model
    names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    col = {int(k): index.classes.index(v) for k, v in names.items()}
    te = np.asarray(split["test"])
    paths = index.paths(te)
    P = np.zeros((len(te), len(index.classes)), np.float32)
    row = 0
    for s in range(0, len(paths), 64):
        for r in m.predict(paths[s: s + 64], imgsz=cfg["imgsz"], verbose=False):
            pr = r.probs.data.cpu().numpy()
            for k, v in enumerate(pr):
                P[row, col[k]] = v
            row += 1
    y_pred = P.argmax(1)
    labels = index.labels
    res = {"config": cfg, "fold": fold, "train_time_s": time.time() - t0, "best_weights": str(best),
           "test": classification_metrics(labels[te], y_pred, len(index.classes), index.classes, probs=P)}
    try:
        res["n_params"] = int(sum(p.numel() for p in m.model.parameters()))
    except Exception:
        pass
    np.savez_compressed(out_dir / "preds.npz", idx=te, y_true=labels[te], y_pred=y_pred, probs=P.astype(np.float16))
    log(f"  TEST macro-F1 {res['test']['macro_f1']:.4f} | acc {res['test']['accuracy']:.4f}")
    save_json(res, out_dir / "metrics.json")
    shutil.rmtree(data_root, ignore_errors=True)
    shutil.rmtree(out_dir / "ultralytics", ignore_errors=True)  # weights not needed after evaluation
    return res

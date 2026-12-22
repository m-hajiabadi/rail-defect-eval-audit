"""Dataset indexing, image cache, split loading and episode sampling.

This module is numpy/PIL only (no torch) so that the audit can run anywhere.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .common import IMAGE_EXTS, Ctx, load_json, log, natural_key


# --------------------------------------------------------------------------- #
# Dataset discovery
# --------------------------------------------------------------------------- #
def _class_dirs(root: Path):
    if not root.is_dir():
        return []
    out = []
    for e in sorted(os.scandir(root), key=lambda e: e.name):
        if e.is_dir():
            has_img = any(Path(f).suffix.lower() in IMAGE_EXTS for f in os.listdir(e.path))
            if has_img:
                out.append(e.name)
    return out


def resolve_data_root(data_dir: Path) -> Path:
    """Accept either the folder that contains the class folders or a parent of it."""
    p = Path(data_dir)
    for _ in range(3):
        if len(_class_dirs(p)) >= 2:
            return p
        subs = [d for d in p.iterdir() if d.is_dir() and not d.name.startswith((".", "__"))] if p.is_dir() else []
        if len(subs) == 1:
            p = subs[0]
            continue
        cand = [d for d in subs if "railway" in d.name.lower()]
        if cand:
            p = cand[0]
            continue
        break
    raise FileNotFoundError(
        f"Could not find class folders (Cracks/, Flakings/, ...) under {data_dir}. "
        "Pass --data_dir pointing to 'Railway Track Surface Faults Dataset'."
    )


def scan_dataset(data_dir: Path):
    """Return (records, class_names). Class order = sorted folder names (same as torchvision ImageFolder)."""
    root = resolve_data_root(data_dir)
    classes = _class_dirs(root)
    records = []
    for ci, c in enumerate(classes):
        files = [f for f in os.listdir(root / c) if Path(f).suffix.lower() in IMAGE_EXTS]
        for f in sorted(files, key=natural_key):
            records.append({"relpath": f"{c}/{f}", "label": ci, "class_name": c})
    return root, records, classes


# --------------------------------------------------------------------------- #
# Index produced by the audit
# --------------------------------------------------------------------------- #
class Index:
    """Lightweight container for the audited index (one row per image)."""

    def __init__(self, ctx: Ctx):
        import pandas as pd

        if not ctx.index_csv.exists():
            raise FileNotFoundError(f"{ctx.index_csv} not found - run `python -m railfsl audit` first.")
        df = pd.read_csv(ctx.index_csv)
        meta = load_json(ctx.audit_dir / "audit_meta.json")
        self.df = df
        self.root = Path(meta["data_root"]) if Path(meta["data_root"]).exists() else resolve_data_root(ctx.data_dir)
        self.classes = list(meta["classes"])
        self.relpaths = df["relpath"].tolist()
        self.labels = df["label"].to_numpy().astype(np.int64)
        self.groups = df["group"].to_numpy().astype(np.int64)
        self.n = len(df)
        self.ctx = ctx

    def class_ids(self, names):
        return [self.classes.index(n) for n in names]

    def paths(self, idx=None):
        idx = range(self.n) if idx is None else idx
        return [str(self.root / self.relpaths[i]) for i in idx]


def load_split(ctx: Ctx, protocol: str, fold: int) -> dict:
    p = ctx.splits_dir / protocol / f"fold{fold}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run `python -m railfsl audit` first.")
    d = load_json(p)
    return {k: np.asarray(d[k], dtype=np.int64) for k in ("train", "val", "test")}


# --------------------------------------------------------------------------- #
# Image cache (uint8, N x 3 x S x S)
# --------------------------------------------------------------------------- #
def _load_resized(path: str, size: int) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def cache_path(ctx: Ctx, size: int) -> Path:
    return ctx.cache_dir / f"images_{size}.npy"


def build_or_load_cache(ctx: Ctx, index: Index, size: int | None = None) -> np.ndarray:
    size = size or ctx.img_size
    p = cache_path(ctx, size)
    sig = hashlib.md5("\n".join(index.relpaths).encode()).hexdigest()
    sig_p = p.with_suffix(".sig")
    if p.exists() and sig_p.exists() and sig_p.read_text().strip() == sig:
        arr = np.load(p, mmap_mode=None)
        if arr.shape[0] == index.n:
            return arr
    log(f"Building image cache {p.name} for {index.n} images (one-off) ...")
    paths = index.paths()
    arr = np.zeros((index.n, 3, size, size), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 2) * 2)) as ex:
        for i, a in enumerate(ex.map(lambda q: _load_resized(q, size), paths, chunksize=32)):
            arr[i] = a
    tmp = p.with_name(f"{p.stem}_{os.getpid()}_tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, p)
    sig_p.write_text(sig)
    log(f"Cache saved ({arr.nbytes / 1e6:.0f} MB).")
    return arr


# --------------------------------------------------------------------------- #
# Episode sampler (group-aware)
# --------------------------------------------------------------------------- #
class EpisodeSampler:
    """N-way K-shot episode sampler that keeps support and query images in
    *different near-duplicate groups* (so an episode can never be solved by
    matching two frames of the same video segment).

    Classes with too few images get an adaptive shot/query count; if a class
    has a single group the sampler falls back to image-disjoint sampling and
    counts the event in ``self.fallbacks``.
    """

    def __init__(self, labels, groups, pool_idx, classes, seed=0, group_disjoint=True):
        self.rng = np.random.default_rng(seed)
        self.group_disjoint = group_disjoint
        pool_idx = np.asarray(pool_idx, dtype=np.int64)
        self.by_class = {}
        for c in classes:
            sel = pool_idx[labels[pool_idx] == c]
            if len(sel) == 0:
                continue
            g = {}
            for i in sel:
                g.setdefault(int(groups[i]), []).append(int(i))
            self.by_class[int(c)] = g
        self.classes = sorted(self.by_class)
        self.fallbacks = 0
        self.calls = 0

    def n_images(self, c):
        return sum(len(v) for v in self.by_class[c].values())

    def split_class(self, c, k, q):
        """Return (support_idx, query_idx) for class c."""
        self.calls += 1
        groups = list(self.by_class[c].keys())
        self.rng.shuffle(groups)
        n_total = self.n_images(c)
        if n_total <= 1:
            only = [i for g in groups for i in self.by_class[c][g]]
            return only, []
        k_eff = max(1, min(k, n_total - 1))
        support, used = [], set()
        if self.group_disjoint and len(groups) >= 2:
            for g in groups[:-1]:  # always leave at least one group for the query set
                if len(support) >= k_eff:
                    break
                imgs = list(self.by_class[c][g])
                self.rng.shuffle(imgs)
                support += imgs[: k_eff - len(support)]
                used.add(g)
            rest = [i for g in groups if g not in used for i in self.by_class[c][g]]
        else:
            if self.group_disjoint:
                self.fallbacks += 1
            allimg = [i for g in groups for i in self.by_class[c][g]]
            self.rng.shuffle(allimg)
            support, rest = allimg[:k_eff], allimg[k_eff:]
        if q is None:
            query = rest
        else:
            q_eff = min(q, len(rest))
            query = list(self.rng.choice(rest, size=q_eff, replace=False)) if q_eff > 0 else []
        return support, query

    def sample(self, n_way, k, q, classes=None):
        pool = self.classes if classes is None else [c for c in classes if c in self.by_class]
        n_way = min(n_way, len(pool))
        cls = list(self.rng.choice(pool, size=n_way, replace=False))
        s_idx, s_y, q_idx, q_y = [], [], [], []
        for j, c in enumerate(cls):
            s, qq = self.split_class(int(c), k, q)
            s_idx += s
            s_y += [j] * len(s)
            q_idx += qq
            q_y += [j] * len(qq)
        return (np.asarray(s_idx, np.int64), np.asarray(s_y, np.int64),
                np.asarray(q_idx, np.int64), np.asarray(q_y, np.int64), [int(c) for c in cls])


def sample_kshot(labels, pool_idx, classes, k, rng, groups=None):
    """Pick k images per class from pool (fewer if not available).
    If groups are given, spread the shots over as many groups as possible."""
    out = {}
    pool_idx = np.asarray(pool_idx)
    for c in classes:
        sel = pool_idx[labels[pool_idx] == c]
        if len(sel) == 0:
            out[int(c)] = np.asarray([], np.int64)
            continue
        if groups is None:
            out[int(c)] = rng.choice(sel, size=min(k, len(sel)), replace=False)
            continue
        by_g = {}
        for i in sel:
            by_g.setdefault(int(groups[i]), []).append(int(i))
        gl = list(by_g.values())
        rng.shuffle(gl)
        for v in gl:
            rng.shuffle(v)
        picked = []
        r = 0
        while len(picked) < min(k, len(sel)):
            for v in gl:
                if r < len(v) and len(picked) < k:
                    picked.append(v[r])
            r += 1
        out[int(c)] = np.asarray(picked, np.int64)
    return out

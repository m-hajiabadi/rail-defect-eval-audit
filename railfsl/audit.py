"""E1 - Dataset audit and leakage-free cross-validation splits.

The images are frames extracted from inspection-vehicle video, so neighbouring
frames show overlapping stretches of rail and many images are near-duplicates.
A random image-level split therefore places views of the same rail location in
both the training and the test set. This module

  1. indexes the dataset (class counts, image sizes),
  2. links near-duplicate images into groups: candidate pairs (similar
     perceptual hashes, neighbouring file numbers, nearest neighbours of a
     shift-invariant spectral descriptor, optionally ImageNet features) are
     *verified* by phase correlation of high-pass 128x128 thumbnails; a pair is
     linked when the correlation peak exceeds a data-driven threshold (99.9th
     percentile of random different-class pairs x 1.25, at least --pc_min).
     On a synthetic video-like dataset this recovers the true frame sequences
     with no sequence split across groups,
     Frames of the same video (file names <video>_<frame>) closer than a gap
     G are linked as well; G is read off the decay of similarity with frame
     distance (where same-video pairs become as dissimilar as unrelated images),
  3. builds 5-fold StratifiedGroupKFold splits (protocol "group"), leave-one-
     video-out splits (protocol "video") and naive image-level StratifiedKFold
     splits (protocol "random", i.e. the original paper's protocol). Classes
     found at a single location cannot be tested on an unseen location: they
     are always in training and never tested; the rarest classes found at
     >= 2 locations become the few-shot novel classes,
  4. quantifies how much the random protocol leaks,
  5. writes tables and figures for the paper.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .common import Ctx, log, natural_key, save_json
from .data import scan_dataset

_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
THUMB = 128


def popcount64(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.uint8)
    b = x.view(np.uint8).reshape(x.shape + (8,))
    return _LUT[b].sum(-1).astype(np.uint8)


def _bits_to_u64(bits: np.ndarray) -> np.uint64:
    v = 0
    for b in bits.astype(np.uint8).tolist():
        v = (v << 1) | b
    return np.uint64(v)


def _tukey(n, alpha=0.25):
    from scipy.signal.windows import tukey

    w = tukey(n, alpha)
    return np.outer(w, w)


_WIN = None


def image_features(path: str):
    """pHash, dHash, size, bytes, phase-only spectrum and a shift-invariant
    spectral descriptor of a high-pass 128x128 thumbnail."""
    global _WIN
    from PIL import Image
    from scipy.fft import dctn
    from scipy.ndimage import gaussian_filter

    if _WIN is None:
        _WIN = _tukey(THUMB)
    with Image.open(path) as im:
        w, h = im.size
        g = im.convert("L")
        a = np.asarray(g.resize((32, 32), Image.LANCZOS), dtype=np.float64)
        d = dctn(a, norm="ortho")[:8, :8].flatten()
        ph = _bits_to_u64(d > np.median(d[1:]))
        b = np.asarray(g.resize((9, 8), Image.LANCZOS), dtype=np.int16)
        dh = _bits_to_u64((b[:, 1:] > b[:, :-1]).flatten())
        t = np.asarray(g.resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float64)
    hp = t - gaussian_filter(t, 2.0)
    hp = (hp - hp.mean()) / (hp.std() + 1e-6)
    F = np.fft.fft2(hp * _WIN)
    P = (F / (np.abs(F) + 1e-6)).astype(np.complex64)
    mag = np.log1p(np.abs(np.fft.fftshift(F)))
    c = THUMB // 2
    desc = mag[c - 16: c + 16, c - 16: c + 16].flatten().astype(np.float32)  # low/mid frequencies
    return ph, dh, w, h, os.path.getsize(path), P, desc


def pc_peak(P: np.ndarray, pairs) -> np.ndarray:
    """Phase-correlation peak (0..1) for each (i, j) pair."""
    out = np.zeros(len(pairs), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        out[k] = np.fft.ifft2(P[i] * np.conj(P[j])).real.max()
    return out


def hamming_matrix(h: np.ndarray, chunk: int = 256) -> np.ndarray:
    n = len(h)
    out = np.zeros((n, n), dtype=np.uint8)
    for s in range(0, n, chunk):
        out[s: s + chunk] = popcount64(h[s: s + chunk, None] ^ h[None, :])
    return out


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self):
        roots = np.array([self.find(i) for i in range(len(self.p))])
        _, lab = np.unique(roots, return_inverse=True)
        return lab


def _last_int(name: str):
    m = re.findall(r"(\d+)", Path(name).stem)
    return int(m[-1]) if m else None


def _pairs_upper(mask: np.ndarray):
    iu = np.triu_indices(len(mask), k=1)
    sel = mask[iu]
    return list(zip(iu[0][sel].tolist(), iu[1][sel].tolist()))


_VIDEO_RE = re.compile(r"^(.*?\.(?:mov|mp4|avi|mkv|m4v|mts|wmv)_\d+)[_\- ]+(\d+)", re.I)


def video_frame(relpath: str):
    """'Cracks/7.MOV_20201228114152_10038.JPEG' -> ('7.MOV_20201228114152', 10038);
    '1.MOV_20201221091849_8387-49TCA...' -> ('1.MOV_20201221091849', 8387) (suffixes after the frame
    number are ignored); other names: last number = frame, the rest = video; None if no number."""
    stem = Path(relpath).stem
    m = _VIDEO_RE.match(stem)
    if m:
        return m.group(1), int(m.group(2))
    m = re.match(r"^(.*\D)(\d+)$", stem)
    if not m:
        return None
    key = m.group(1).rstrip("_- .")
    return (key, int(m.group(2))) if key else None


def temporal_pairs(records, gap):
    """Link frames of the same video (any class) whose frame numbers differ by <= gap."""
    by_vid = {}
    for i, r in enumerate(records):
        vf = video_frame(r["relpath"])
        if vf:
            by_vid.setdefault(vf[0], []).append((vf[1], i))
    pairs = []
    for lst in by_vid.values():
        lst.sort()
        for (fa, ia), (fb, ib) in zip(lst[:-1], lst[1:]):
            if fb - fa <= gap:
                pairs.append((min(ia, ib), max(ia, ib)))
    return pairs, len(by_vid)


def temporal_leakage(folds, records, gaps=(10, 30)):
    """Share of test images that have a frame of the SAME video within g frames in train/val.
    Independent of how groups were formed (a direct check of the split)."""
    vf = [video_frame(r["relpath"]) for r in records]
    out = {}
    for g in gaps:
        vals = []
        for f in folds:
            trv = f["train"] + f["val"]
            by_vid = {}
            for i in trv:
                if vf[i]:
                    by_vid.setdefault(vf[i][0], []).append(vf[i][1])
            arr = {k: np.sort(v) for k, v in by_vid.items()}
            hit = 0
            for i in f["test"]:
                if not vf[i] or vf[i][0] not in arr:
                    continue
                a = arr[vf[i][0]]
                k = np.searchsorted(a, vf[i][1])
                near = [a[j] for j in (k - 1, k) if 0 <= j < len(a)]
                hit += any(abs(x - vf[i][1]) <= g for x in near)
            vals.append(hit / max(1, len(f["test"])))
        out[f"test_with_same_video_frame_within_{g}_in_train"] = float(np.mean(vals))
    return out


GAP_GRID = (1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200)


def overlap_vs_gap(P, vfs, thr, rng, gaps=GAP_GRID, max_pairs=1500):
    """Share of same-video frame pairs exactly g frames apart whose phase-correlation peak exceeds
    the overlap threshold, i.e. how far apart two frames must be before they stop showing the
    same stretch of rail. (A lower bound: the visual check misses some true overlaps.)"""
    pos = {(v[0], v[1]): i for i, v in enumerate(vfs) if v}
    out = []
    for g in gaps:
        pairs = [(i, pos[(k, f + g)]) for (k, f), i in pos.items() if (k, f + g) in pos]
        if len(pairs) > max_pairs:
            pairs = [pairs[s] for s in rng.choice(len(pairs), max_pairs, replace=False)]
        if not pairs:
            out.append({"gap": g, "n_pairs": 0, "frac_overlap": None, "median_peak": None})
            continue
        v = pc_peak(P, pairs)
        out.append({"gap": g, "n_pairs": len(pairs), "frac_overlap": float((v >= thr).mean()),
                    "median_peak": float(np.median(v))})
    return out


def camera_motion(P, vfs, thr, rng, gaps=(1, 2, 3), max_pairs=2000):
    """How far the view moves between frames, from the *location* of the phase-correlation peak of
    same-video pairs 1-3 frames apart that clearly overlap. Returns the median displacement per frame
    as a fraction of the image along the direction of travel, and the frame distance at which two
    views would no longer share any rail (1 / that fraction). Only overlapping pairs can be measured,
    so slow segments are over-represented and the distance errs on the long (safe) side."""
    pos = {(v[0], v[1]): i for i, v in enumerate(vfs) if v}
    per_frame, axis_votes = [], [0, 0]
    for g in gaps:
        pairs = [(i, pos[(k, f + g)]) for (k, f), i in pos.items() if (k, f + g) in pos]
        if len(pairs) > max_pairs:
            pairs = [pairs[s] for s in rng.choice(len(pairs), max_pairs, replace=False)]
        for i, j in pairs:
            r = np.fft.ifft2(P[i] * np.conj(P[j])).real
            k = int(r.argmax())
            if r.flat[k] < thr:
                continue
            dy, dx = np.unravel_index(k, r.shape)
            dy = dy - r.shape[0] if dy > r.shape[0] // 2 else dy
            dx = dx - r.shape[1] if dx > r.shape[1] // 2 else dx
            axis_votes[int(abs(dx) > abs(dy))] += 1
            per_frame.append(max(abs(dy), abs(dx)) / g / r.shape[0])
    if len(per_frame) < 30:
        return {"n_pairs": len(per_frame), "note": "too few clearly overlapping same-video pairs"}
    frac = float(np.median(per_frame))
    return {"n_pairs": len(per_frame), "median_shift_fraction_per_frame": frac,
            "direction": "vertical" if axis_votes[0] >= axis_votes[1] else "horizontal",
            "zero_overlap_gap": (float(1.0 / frac) if frac > 0 else None),
            "share_of_pairs_not_moving": float(np.mean(np.asarray(per_frame) == 0))}


def choose_temporal_gap(curve, null_diff, frac=0.1, lo=10, hi=100, min_pairs=50):
    """Grouping gap from the decay of similarity with frame distance.

    The thresholded overlap test only fires for strong overlap (on synthetic sliding-camera
    frames it stops at ~80% shared content), but the *median* phase-correlation peak of
    same-video pairs falls smoothly with the shared area and reaches the level of unrelated
    images exactly where the views stop overlapping. The gap is the first measured distance
    (>= lo) at which the median has fallen to within `frac` of its range above the long-distance
    floor, there and at the next distance. Returns (gap, reason)."""
    pts = [c for c in curve if c["n_pairs"] >= min_pairs and c["median_peak"] is not None]
    if len(pts) < 4 or pts[-1]["gap"] < 3 * lo:
        return lo, f"too few same-video frame pairs {3 * lo}+ frames apart to measure the decay; default"
    meds = np.array([p["median_peak"] for p in pts])
    floor = float(np.median(meds[-3:]))
    if floor > float(np.quantile(null_diff, 0.99)):
        return hi, (f"similarity still above the level of unrelated images at {pts[-1]['gap']} frames "
                    f"(camera slow or stationary); capped at {hi}")
    level = floor + frac * (meds.max() - floor)
    for k, p in enumerate(pts):
        if p["gap"] < lo:
            continue
        nxt = pts[k + 1]["median_peak"] if k + 1 < len(pts) else -1
        if p["median_peak"] <= level and nxt <= level:
            g = min(p["gap"], hi)
            return g, (f"median similarity back to the unrelated-image level at {p['gap']} frames"
                       + (f"; capped at {hi}" if p["gap"] > hi else ""))
    return hi, f"similarity does not decay to the floor within {pts[-1]['gap']} frames; capped at {hi}"


def video_table(vfs, labels, classes, gap):
    """One row per video: frames, frame range, number of separate runs, frames per class."""
    by_vid = {}
    for i, v in enumerate(vfs):
        if v:
            by_vid.setdefault(v[0], []).append((v[1], int(labels[i])))
    rows = []
    for k in sorted(by_vid, key=natural_key):
        lst = sorted(by_vid[k])
        fr = np.array([f for f, _ in lst])
        d = np.diff(fr)
        cnt = np.bincount([c for _, c in lst], minlength=len(classes))
        rows.append({"video": k, "frames": len(lst), "first_frame": int(fr.min()), "last_frame": int(fr.max()),
                     "median_gap": float(np.median(d)) if len(d) else None,
                     f"runs_(gap>{gap})": int(1 + (d > gap).sum()),
                     **{classes[c]: int(cnt[c]) for c in range(len(classes))}})
    return rows


def adjacent_pairs(records, seq_gap):
    pairs = []
    by_class = {}
    for i, r in enumerate(records):
        by_class.setdefault(r["label"], []).append(i)
    for idx in by_class.values():
        idx = sorted(idx, key=lambda i: natural_key(records[i]["relpath"]))
        nums = [_last_int(records[i]["relpath"]) for i in idx]
        for a, b, na, nb in zip(idx[:-1], idx[1:], nums[:-1], nums[1:]):
            if na is not None and nb is not None and 0 < nb - na <= seq_gap:
                pairs.append((min(a, b), max(a, b)))
    return pairs


def knn_pairs(X: np.ndarray, k: int):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    nc = int(min(64, Xs.shape[0] - 1, Xs.shape[1]))
    Z = PCA(n_components=nc, random_state=0).fit_transform(Xs) if nc >= 2 else Xs
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(Z)), metric="cosine").fit(Z)
    _, ind = nn.kneighbors(Z)
    pairs = set()
    for i, row in enumerate(ind):
        for j in row[1:]:
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def deep_pairs(ctx: Ctx, records, k: int):
    """Mutual k-NN pairs in ImageNet ResNet-50 feature space (candidates only)."""
    import torch
    from torchvision import models

    from .data import build_or_load_cache, resolve_data_root
    from .tensors import MEM_FMT, ImageStore

    class _Idx:
        def __init__(self, root, relpaths):
            self.root, self.relpaths, self.n = root, relpaths, len(relpaths)

        def paths(self, idx=None):
            return [str(self.root / p) for p in self.relpaths]

    arr = build_or_load_cache(ctx, _Idx(resolve_data_root(ctx.data_dir), [r["relpath"] for r in records]), ctx.img_size)
    store = ImageStore(arr, ctx.device, on_gpu=ctx.data_on_gpu)
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.to(ctx.device).eval().to(memory_format=MEM_FMT)
    feats = []
    with torch.no_grad():
        for x, _ in store.iterate(np.arange(store.n), 128):
            if ctx.device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    f = net(x)
            else:
                f = net(x)
            feats.append(torch.nn.functional.normalize(f.float(), dim=1))
    f = torch.cat(feats)
    sim = f @ f.t()
    sim.fill_diagonal_(-1)
    topi = sim.topk(min(k, len(records) - 1), dim=1).indices.cpu().numpy()
    nn_sets = [set(r.tolist()) for r in topi]
    pairs = sorted({(min(i, int(j)), max(i, int(j))) for i in range(len(records)) for j in topi[i] if i in nn_sets[int(j)]})
    del net, store
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pairs


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def make_splits(labels, groups, protocol, n_folds=5, seed=0, val_frac=0.125, train_only=None, videos=None):
    """protocol 'group': StratifiedGroupKFold over near-duplicate groups; 'video': leave one video
    out; 'random': image-level StratifiedKFold (the original protocol). For 'group'/'video',
    images with train_only=True (whole groups of classes found at a single location) are put in
    the training set of every fold and never in validation or test."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

    labels = np.asarray(labels)
    groups = np.asarray(groups)
    n = len(labels)
    to = np.zeros(n, bool) if (train_only is None or protocol == "random") else np.asarray(train_only, bool)
    pool, always = np.nonzero(~to)[0], np.nonzero(to)[0]
    folds = []
    if protocol == "group":
        it = ((pool[a], pool[b]) for a, b in StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
              .split(np.zeros(len(pool)), labels[pool], groups[pool]))
    elif protocol == "video":
        vids = np.asarray(videos)

        def _lovo():
            for v in sorted(set(vids[pool].tolist()) - {-1}):
                te = pool[vids[pool] == v]
                if len(te) < 20:  # a stray file or tiny clip is not a meaningful test set; it stays in training
                    continue
                # images of other videos that are near-duplicates of the held-out video are left out
                yield pool[(vids[pool] != v) & ~np.isin(groups[pool], np.unique(groups[te]))], te

        it = _lovo()
    else:
        it = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(n), labels)
    for f, (trval, test) in enumerate(it):
        if protocol in ("group", "video"):
            n_inner = max(2, int(round(1.0 / val_frac)))
            inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + 100 + f)
            tr_rel, va_rel = next(inner.split(np.zeros(len(trval)), labels[trval], groups[trval]))
            train, val = list(trval[tr_rel]), list(trval[va_rel])
            # every class with >= 3 groups available gets at least one validation group
            for c in np.unique(labels):
                if (labels[np.asarray(val, dtype=int)] == c).any():
                    continue
                tr_arr = np.asarray(train)
                cg = tr_arr[labels[tr_arr] == c]
                ug, cnt = np.unique(groups[cg], return_counts=True)
                if len(ug) >= 3:
                    g = ug[np.argmin(cnt)]
                    val += [i for i in train if groups[i] == g]
                    train = [i for i in train if groups[i] != g]
            train += always.tolist()
        else:
            inner = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed + 100 + f)
            tr_rel, va_rel = next(inner.split(np.zeros(len(trval)), labels[trval]))
            train, val = list(trval[tr_rel]), list(trval[va_rel])
        folds.append({"train": sorted(int(i) for i in train), "val": sorted(int(i) for i in val),
                      "test": sorted(int(i) for i in test)})
    return folds


def leakage_stats(folds, groups, D):
    out = []
    for f in folds:
        trv = np.asarray(f["train"] + f["val"])
        te = np.asarray(f["test"])
        g_tr = set(groups[trv].tolist())
        out.append({"test_with_groupmate_in_train": float(np.mean([groups[i] in g_tr for i in te])),
                    "median_nearest_phash_distance": float(np.median(D[np.ix_(te, trv)].min(axis=1)))})
    keys = out[0].keys()
    return {"per_fold": out, "mean": {k: float(np.mean([o[k] for o in out])) for k in keys}}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _thumb(path, s=160):
    """Thumbnail of width s that keeps the aspect ratio."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        return np.asarray(im.convert("RGB").resize((s, max(1, round(s * h / w))), Image.BILINEAR))


def make_figures(out_dir: Path, root: Path, records, classes, labels, groups, pc_info, rng):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(labels, minlength=len(classes))
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    order = np.argsort(-counts)
    bars = ax.bar([classes[i] for i in order], counts[order], color="#4C72B0")
    ax.set_yscale("log")
    ax.set_ylabel("Images (log scale)")
    for b_, v in zip(bars, counts[order]):
        ax.text(b_.get_x() + b_.get_width() / 2, v * 1.08, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_title("Class distribution")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=300)
    fig.savefig(out_dir / "class_distribution.pdf")
    plt.close(fig)

    ncol = 5
    fig, axes = plt.subplots(len(classes), ncol, figsize=(ncol * 1.6, len(classes) * 1.25))
    axes = np.atleast_2d(axes)
    for c in range(len(classes)):
        idx = np.nonzero(labels == c)[0]
        seen, pick = set(), []
        for i in rng.permutation(idx):
            if groups[i] not in seen:
                pick.append(i)
                seen.add(groups[i])
            if len(pick) == ncol:
                break
        for j in range(ncol):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(pick):
                ax.imshow(_thumb(root / records[pick[j]]["relpath"]))
            if j == 0:
                ax.set_title(f"{classes[c]} (n={counts[c]})", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(out_dir / "samples_per_class.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.linspace(0, 1, 51)
    for key, lab in (("null_same_class", "random pairs, same class"), ("null_diff_class", "random pairs, different class"),
                     ("adjacent", "neighbouring file numbers"), ("knn", "spectral nearest neighbours")):
        v = pc_info.get(key)
        if v is not None and len(v):
            ax.hist(v, bins=bins, density=True, alpha=0.5, label=lab)
    ax.axvline(pc_info["thr"], color="k", ls="--", lw=1, label=f"threshold {pc_info['thr']:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("Phase-correlation peak of high-pass thumbnails")
    ax.set_ylabel("Density (log)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "overlap_scores.png", dpi=300)
    fig.savefig(out_dir / "overlap_scores.pdf")
    plt.close(fig)

    ug, cnt = np.unique(groups, return_counts=True)
    top = [g for g in ug[np.argsort(-cnt)][:6] if cnt[ug == g][0] > 1]
    if top:
        nr = len(top)
        row_h = 1.25
        fig, axes = plt.subplots(nr, 8, figsize=(8 * 1.3, nr * row_h + 0.2))
        axes = np.atleast_2d(axes)
        # fixed layout (tight_layout would shrink the thumbnails to make room for the long row titles)
        fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.3 / (nr * row_h + 0.2), bottom=0.03,
                            wspace=0.04, hspace=0.75)
        def _order(i):  # temporal order (video, frame), whatever the class folder
            v = video_frame(records[i]["relpath"])
            return (0, natural_key(v[0]), v[1]) if v else (1, natural_key(records[i]["relpath"]), 0)

        for r, g in enumerate(top):
            mem = sorted(np.nonzero(groups == g)[0], key=_order)
            show = [mem[k] for k in np.unique(np.linspace(0, len(mem) - 1, 8).round().astype(int))]
            vfs = [video_frame(records[i]["relpath"]) for i in mem]
            span = (f", frames {min(v[1] for v in vfs if v)}-{max(v[1] for v in vfs if v)}"
                    if all(vfs) and len({v[0] for v in vfs}) == 1 else "")
            cls = "+".join(classes[c] for c in np.unique(labels[mem]))
            for j in range(8):
                ax = axes[r, j]
                ax.axis("off")
                if j < len(show):
                    i = show[j]
                    ax.imshow(_thumb(root / records[i]["relpath"]))
                    v = video_frame(records[i]["relpath"])
                    ax.text(0.5, -0.03, f"{classes[labels[i]]} {v[1]}" if v else Path(records[i]["relpath"]).stem[-14:],
                            transform=ax.transAxes, ha="center", va="top", fontsize=5.5)
            axes[r, 0].text(0, 1.05, f"group {g}: {len(mem)} images, {cls}{span} (8 frames, evenly spaced)",
                            transform=axes[r, 0].transAxes, ha="left", va="bottom", fontsize=7)
        fig.savefig(out_dir / "largest_groups.png", dpi=200)
        plt.close(fig)


def make_rare_clips(out_dir: Path, root, records, classes, labels, groups, vfs, max_locations=3, n_show=8):
    """For classes found at <= max_locations locations: n_show *consecutive* frames of each location,
    to show what a 'location' looks like (overlap between neighbouring frames, the defect itself)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for c, name in enumerate(classes):
        idx = np.nonzero(labels == c)[0]
        ug = np.unique(groups[idx])
        if len(ug) > max_locations:
            continue
        for k, g in enumerate(ug, start=1):
            mem = [i for i in idx if groups[i] == g]
            mem.sort(key=lambda i: (vfs[i][1] if vfs[i] else 0, records[i]["relpath"]))
            rows.append((name, len(ug), k, mem))
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), n_show, figsize=(n_show * 1.3, len(rows) * 1.25 + 0.2))
    axes = np.atleast_2d(axes)
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.3 / (len(rows) * 1.25 + 0.2), bottom=0.03,
                        wspace=0.04, hspace=0.75)
    for r, (name, n_loc, k_loc, mem) in enumerate(rows):
        for j in range(n_show):
            ax = axes[r, j]
            ax.axis("off")
            if j < len(mem):
                i = mem[j]
                ax.imshow(_thumb(root / records[i]["relpath"]))
                ax.text(0.5, -0.03, f"frame {vfs[i][1]}" if vfs[i] else Path(records[i]["relpath"]).stem[-14:],
                        transform=ax.transAxes, ha="center", va="top", fontsize=5.5)
        fr = [vfs[i][1] for i in mem if vfs[i]]
        vid = vfs[mem[0]][0] if vfs[mem[0]] else "?"
        axes[r, 0].text(0, 1.05, f"{name}: location {k_loc} of {n_loc}, "
                                 f"{len(mem)} images, {vid} frames {min(fr) if fr else '?'}-{max(fr) if fr else '?'} "
                                 f"(first {min(n_show, len(mem))} consecutive)",
                        transform=axes[r, 0].transAxes, ha="left", va="bottom", fontsize=7)
    fig.savefig(out_dir / "rare_class_clips.png", dpi=200)
    plt.close(fig)


def make_video_figures(out_dir: Path, vfs, labels, classes, curve, gap, null_rate, train_only, novel, null_diff_all):
    """(1) timeline of every video: which frames exist and their class; (2) visual overlap vs frame gap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    vids = sorted({v[0] for v in vfs if v}, key=natural_key)
    if vids:
        cmap = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(vids) + 1.4))
        for c, name in enumerate(classes):
            for r, k in enumerate(vids):
                pos = [v[1] for v, y in zip(vfs, labels) if v and v[0] == k and y == c]
                if pos:
                    ax.eventplot(pos, lineoffsets=r, linelengths=0.8, linewidths=0.6, colors=[cmap(c % 10)])
            tag = " (train only)" if name in train_only else (" (novel)" if name in novel else "")
            ax.plot([], [], color=cmap(c % 10), lw=4, label=f"{name}{tag}")
        ax.set_yticks(range(len(vids)))
        ax.set_yticklabels(vids, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Frame number")
        ax.set_title("Where each image comes from: one row per source video, one tick per image", fontsize=9)
        ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "video_timeline.png", dpi=300)
        fig.savefig(out_dir / "video_timeline.pdf")
        plt.close(fig)
    pts = [c for c in curve if c["n_pairs"] >= 20 and c["frac_overlap"] is not None]
    if pts:
        g_ = [p["gap"] for p in pts]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        ax = axes[0]
        ax.plot(g_, [p["median_peak"] for p in pts], "o-", color="#4C72B0", label="same-video frame pairs (median)")
        ax.axhspan(float(np.quantile(null_diff_all, 0.25)), float(np.quantile(null_diff_all, 0.75)), color="grey",
                   alpha=0.25, label="unrelated images (IQR)")
        ax.set_ylabel("Phase-correlation peak")
        ax = axes[1]
        ax.plot(g_, [100 * p["frac_overlap"] for p in pts], "o-", color="#4C72B0", label="same-video frame pairs")
        ax.axhline(100 * null_rate, color="grey", ls=":", lw=1, label="random same-class pairs")
        ax.set_ylabel("Pairs above the overlap threshold (%)")
        for ax in axes:
            if gap:
                ax.axvline(gap, color="#C44E52", ls="--", lw=1, label=f"grouping gap = {gap} frames")
            ax.set_xscale("log")
            ax.set_xlabel("Distance between the two frames (frames)")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "overlap_vs_frame_gap.png", dpi=300)
        fig.savefig(out_dir / "overlap_vs_frame_gap.pdf")
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def run_audit(ctx: Ctx, args):
    import pandas as pd
    from scipy.stats import mannwhitneyu

    if (ctx.splits_dir / "group" / "fold0.json").exists() and ctx.index_csv.exists() and not getattr(args, "force", False):
        log(f"Audit already done ({ctx.audit_dir}); keeping the existing splits so finished runs stay valid. "
            "Use `audit --force` to redo it (then delete the runs/ folder).")
        return None
    rng = np.random.default_rng(args.seed)
    root, records, classes = scan_dataset(ctx.data_dir)
    if ctx.novel_arg.strip().lower() != "auto":
        missing = [c for c in ctx.novel_arg.split(",") if c.strip() and c.strip() not in classes]
        if missing:
            raise SystemExit(f"Novel class(es) {missing} not found among the folders {classes}. "
                             f"Pass --novel with the exact folder names, or --novel auto.")
    if ctx.smoke:  # evenly spaced frames of each class, so the subset still spans several videos/locations
        keep = []
        for c in range(len(classes)):
            idx = [i for i, r in enumerate(records) if r["label"] == c]
            if len(idx) > args.smoke_max_per_class:
                idx = [idx[k] for k in np.unique(np.linspace(0, len(idx) - 1, args.smoke_max_per_class).round().astype(int))]
            keep += idx
        records = [records[i] for i in keep]
    labels = np.array([r["label"] for r in records])
    n = len(records)
    log(f"Dataset root: {root}")
    log(f"{n} images, classes: " + ", ".join(f"{c}={int((labels == i).sum())}" for i, c in enumerate(classes)))
    log("Example file names: " + ", ".join(r["relpath"] for r in records[:3]))

    paths = [str(root / r["relpath"]) for r in records]
    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 2) * 2)) as ex:
        res = list(ex.map(image_features, paths, chunksize=16))
    ph = np.array([r[0] for r in res], dtype=np.uint64)
    dh = np.array([r[1] for r in res], dtype=np.uint64)
    widths = np.array([r[2] for r in res])
    heights = np.array([r[3] for r in res])
    nbytes = np.array([r[4] for r in res])
    P = np.stack([r[5] for r in res])
    desc = np.stack([r[6] for r in res])
    del res
    log("Pairwise perceptual-hash distances ...")
    D = hamming_matrix(ph)
    Dd = hamming_matrix(dh)

    # --- data-driven overlap threshold from random *different-class* pairs ---
    # (same-class random pairs are not used as the null: they may come from the
    #  same video segment and genuinely overlap)
    m = min(20000, n * 10)
    a, b = rng.integers(0, n, m), rng.integers(0, n, m)
    keep = a != b
    a, b = a[keep], b[keep]
    same = labels[a] == labels[b]
    null_diff = pc_peak(P, list(zip(a[~same].tolist(), b[~same].tolist())))
    null_same = pc_peak(P, list(zip(a[same][:5000].tolist(), b[same][:5000].tolist())))
    if len(null_diff) < 100:  # (degenerate datasets with one dominant class)
        null_diff = np.concatenate([null_diff, null_same])
    pc_thr = float(max(args.pc_min, 1.25 * np.quantile(null_diff, 0.999))) if args.pc_thr is None else float(args.pc_thr)
    log(f"Overlap threshold (phase correlation): {pc_thr:.3f} "
        f"(random different-class pairs: median {np.median(null_diff):.3f}, 99.9% {np.quantile(null_diff, 0.999):.3f}; "
        f"random same-class pairs above threshold: {(null_same >= pc_thr).mean():.2%})")

    uf = UnionFind(n)
    sources = {}
    # near-identical frames by hashing (reported; linked only after verification below)
    sources["hash_near_identical_pairs"] = len(_pairs_upper((D <= args.hash_thr) & (Dd <= args.hash_thr + 4)))
    # candidate pairs, all verified by phase correlation
    hash_c = _pairs_upper(D <= args.hash_thr + 6)
    if len(hash_c) > args.max_hash_candidates:  # rail images can collide in low-frequency hashes
        dist = np.array([D[i, j] for i, j in hash_c])
        keep_i = np.argsort(dist, kind="stable")[: args.max_hash_candidates]
        hash_c = [hash_c[k] for k in sorted(keep_i)]
    cand = {"hash": hash_c,
            "adjacent": adjacent_pairs(records, args.seq_gap),
            "knn": knn_pairs(desc, args.knn_k)}
    deep_info = {"used": False}
    if args.deep_dups != "off":
        try:
            cand["deep"] = deep_pairs(ctx, records, args.deep_k)
            deep_info = {"used": True, "n_candidates": len(cand["deep"])}
        except Exception as ex:
            deep_info = {"used": False, "note": f"deep candidate search skipped: {ex!r}"}
            log(deep_info["note"])
    pc_vals = {}
    for src, pairs in cand.items():
        if not pairs:
            sources[f"overlap_{src}"] = 0
            continue
        v = pc_peak(P, pairs)
        pc_vals[src] = v
        ok = [p for p, s in zip(pairs, v) if s >= pc_thr]
        for i, j in ok:
            uf.union(i, j)
        sources[f"overlap_{src}"] = len(ok)
        log(f"  candidates from {src:10s}: {len(pairs):6d} pairs, {len(ok):5d} verified overlaps")
    # temporal links: frames of the same video within --temporal_gap frames (catches overlaps that the
    # visual check misses because of motion blur or small overlap)
    groups_visual = uf.labels()
    n_groups_visual = int(groups_visual.max() + 1)
    vfs_all = [video_frame(r["relpath"]) for r in records]
    n_parsed = sum(v is not None for v in vfs_all)
    has_video = n_parsed >= 0.8 * n
    null_rate = float((null_same >= pc_thr).mean())
    curve, gap_reason = [], "file names carry no video/frame numbers"
    tg = str(args.temporal_gap).strip().lower()
    if has_video:
        # how far apart must two frames of the same video be before they stop overlapping?
        curve = overlap_vs_gap(P, vfs_all, pc_thr, rng)
        ok = [c for c in curve if c["n_pairs"] >= 20 and c["frac_overlap"] is not None]
        log(f"  same-video frame pairs by distance in frames (median similarity / % above overlap threshold; "
            f"unrelated images: median {np.median(null_diff):.3f}): "
            + " | ".join(f"{c['gap']}: {c['median_peak']:.3f}/{c['frac_overlap']:.0%}" for c in ok))
    motion = {}
    if has_video:
        try:
            motion = camera_motion(P, vfs_all, pc_thr, rng)
            if "median_shift_fraction_per_frame" in motion:
                z = motion["zero_overlap_gap"]
                log(f"  camera motion: the view moves {motion['median_shift_fraction_per_frame']:.1%} of the image "
                    f"({motion['direction']}) per frame (median of {motion['n_pairs']} overlapping pairs) -> frames "
                    f"more than ~{z:.0f} apart share no rail" if z else
                    "  camera motion: most overlapping pairs show no movement (stationary camera)")
            else:
                log(f"  camera motion: {motion.get('note')}")
        except Exception as ex:  # diagnostic only - never fatal
            motion = {"note": f"failed: {ex!r}"}
    if tg == "auto":
        G, gap_reason = choose_temporal_gap(curve, null_diff) if has_video else (0, gap_reason)
        if has_video and "median_shift_fraction_per_frame" in motion:
            z = motion["zero_overlap_gap"]
            g_motion = 100 if z is None else int(min(100, np.ceil(z)))
            if g_motion > G:
                G, gap_reason = g_motion, f"camera-motion estimate: no shared rail beyond ~{g_motion} frames"
            else:
                gap_reason += f"; camera motion: no shared rail beyond ~{z:.0f} frames"
    else:
        G, gap_reason = int(tg), "set with --temporal_gap"
    temporal_info = {"parsed_fraction": n_parsed / n, "gap_frames": G, "gap_choice": gap_reason, "used": False,
                     "n_groups_image_comparison_only": n_groups_visual, "overlap_vs_gap": curve,
                     "random_same_class_overlap_rate": null_rate, "camera_motion": motion,
                     "unparsed_files": [records[i]["relpath"] for i, v in enumerate(vfs_all) if v is None][:20]}
    if has_video and n_parsed < n:
        log(f"  {n - n_parsed} file name(s) without a video/frame pattern (kept, never held out by video): "
            + ", ".join(temporal_info["unparsed_files"][:5]))
    vt = []
    if has_video:
        vt = video_table(vfs_all, labels, classes, max(G, 1))
        log(f"  source videos: {len(vt)} | " + " | ".join(
            f"{r['video']}: {r['frames']} frames ({r['first_frame']}-{r['last_frame']}), {r[f'runs_(gap>{max(G, 1)})']} runs"
            for r in vt))
    if G > 0 and has_video:
        tp, n_vid = temporal_pairs(records, G)
        for i, j in tp:
            uf.union(i, j)
        cross = sum(labels[i] != labels[j] for i, j in tp)
        temporal_info.update(used=True, n_videos=n_vid, n_links=len(tp), cross_class_links=int(cross))
        log(f"  temporal links (same video, <= {G} frames apart; {gap_reason}): {len(tp)} pairs from {n_vid} videos; "
            f"{cross} link frames with different labels")
    elif G > 0:
        log(f"  temporal links skipped: only {n_parsed}/{n} file names contain a video key and frame number")
    groups = uf.labels()
    log(f"  groups: {n_groups_visual} from image comparison alone -> {int(groups.max() + 1)} final")
    gs = np.bincount(groups)
    big = []
    for g in np.argsort(-gs)[:5]:
        mm = np.nonzero(groups == g)[0]
        comp = ", ".join(f"{classes[c]} {k}" for c, k in zip(*np.unique(labels[mm], return_counts=True)))
        vk = {vfs_all[i][0] for i in mm if vfs_all[i]}
        big.append(f"{len(mm)} imgs ({comp}; {len(vk)} video{'s' if len(vk) != 1 else ''})")
    log("  largest groups: " + " | ".join(big))

    # sequence statistics (do neighbouring file numbers overlap?)
    seq_info = {"n_adjacent_pairs": len(cand["adjacent"]), "seq_gap": args.seq_gap}
    if len(cand["adjacent"]) >= 20:
        v = pc_vals["adjacent"]
        seq_info.update(fraction_overlapping=float((v >= pc_thr).mean()), median_peak=float(np.median(v)),
                        p_value_vs_random=float(mannwhitneyu(v, null_diff, alternative="greater").pvalue))
        log(f"  {seq_info['fraction_overlapping']:.1%} of neighbouring-number frame pairs overlap "
            f"(p={seq_info['p_value_vs_random']:.1e} vs random pairs)")
    else:
        seq_info["note"] = "file names carry no usable frame numbers"

    # safety: a single group must not swallow a large part of a class
    worst, multi = {}, {}
    for c in range(len(classes)):
        mc = labels == c
        if mc.sum() >= 20:
            _, cnt = np.unique(groups[mc], return_counts=True)
            worst[classes[c]] = float(cnt.max() / mc.sum())
            if len(cnt) > 1:  # single-location classes are handled below (train only)
                multi[classes[c]] = worst[classes[c]]
    if multi and max(multi.values()) > args.max_group_frac:
        log(f"WARNING: one group holds {max(multi.values()):.0%} of a class. The split stays valid (no leakage) "
            "but that class will be tested in few folds. Check largest_groups.png and overlap_vs_frame_gap.png.")

    conflicts = []
    for g in np.unique(groups):
        mm = np.nonzero(groups == g)[0]
        if len(set(labels[mm].tolist())) > 1:
            conflicts.append({"group": int(g), "files": [records[i]["relpath"] for i in mm]})

    # classes found at a single location (one group) cannot be tested on an unseen location:
    # they stay in training (so models still know them) and are never tested
    C = len(classes)
    counts = np.bincount(labels, minlength=C)
    n_loc = np.array([len(np.unique(groups[labels == c])) for c in range(C)])
    vid_names = sorted({v[0] for v in vfs_all if v}, key=natural_key) if has_video else []
    vid_id = np.array([vid_names.index(v[0]) if v else -1 for v in vfs_all]) if has_video else None
    n_vid_c = np.array([len(set(vid_id[labels == c].tolist()) - {-1}) for c in range(C)]) if has_video else None
    to_cls = [c for c in range(C) if n_loc[c] < args.min_test_groups]
    to_cls_video = [c for c in range(C) if has_video and n_vid_c[c] < 2]

    def to_mask(cls_list):
        bad_groups = set(groups[np.isin(labels, cls_list)].tolist())
        return np.isin(groups, list(bad_groups))

    evaluable = [c for c in range(C) if c not in to_cls]
    ev_sorted = sorted(evaluable, key=lambda c: (counts[c], classes[c]))
    k_nov = max(1, min(3, len(evaluable) - 2))
    novel_auto = [classes[c] for c in ev_sorted[:k_nov]] if len(evaluable) >= 2 else []
    if to_cls:
        log("  classes found at a single location (kept in training, never tested - no unseen location exists): "
            + ", ".join(f"{classes[c]} ({counts[c]} images, 1 location"
                        + (f", {n_vid_c[c]} video)" if has_video else ")") for c in to_cls))
    log(f"  classes tested: {', '.join(classes[c] for c in evaluable)}")
    if novel_auto:
        log(f"  few-shot novel classes (auto: the rarest classes found at >= {args.min_test_groups} locations): "
            f"{', '.join(novel_auto)}; base classes: {', '.join(c for c in classes if c not in novel_auto)}")

    split_info, folds_all = {}, {}
    protocols = ["group", "random"] + (["video"] if has_video and len(vid_names) >= 3 else [])
    tgaps = sorted({10, 30, 100} | ({G} if G > 0 else set()))
    for protocol in protocols:
        mask = to_mask(to_cls_video if protocol == "video" else to_cls)
        folds = make_splits(labels, groups, protocol, args.n_folds, args.seed, args.val_frac,
                            train_only=mask, videos=vid_id)
        folds_all[protocol] = folds
        old = ctx.splits_dir / protocol
        if old.exists():  # remove stale folds (the number of video folds can change)
            for p in old.glob("fold*.json"):
                p.unlink()
        for f, d in enumerate(folds):
            extra = {"held_out_video": vid_names[int(vid_id[d["test"][0]])]} if protocol == "video" and d["test"] else {}
            save_json({**d, "protocol": protocol, "fold": f, **extra}, ctx.splits_dir / protocol / f"fold{f}.json")
        split_info[protocol] = leakage_stats(folds, groups, D)
        msg = (f"[{protocol:6s}] test images with a near-duplicate in train/val: "
               f"{split_info[protocol]['mean']['test_with_groupmate_in_train']:.1%}")
        if has_video:
            tl = temporal_leakage(folds, records, gaps=tgaps)
            split_info[protocol]["mean"].update(tl)
            msg += " | same-video frame in train within " + ", ".join(
                f"{k.split('within_')[1].split('_')[0]} frames: {v:.1%}" for k, v in tl.items())
        if protocol == "video":
            msg += f" | {len(folds)} folds (one per video)"
        log(msg)

    gsize = np.bincount(groups)
    df = pd.DataFrame({"idx": np.arange(n), "relpath": [r["relpath"] for r in records], "label": labels,
                       "class_name": [classes[c] for c in labels], "width": widths, "height": heights,
                       "bytes": nbytes, "phash": [f"{int(v):016x}" for v in ph], "group": groups,
                       "group_size": gsize[groups]})
    ctx.audit_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(ctx.index_csv, index=False)
    rows = []
    for c, name in enumerate(classes):
        mc = labels == c
        ug, cnt = np.unique(groups[mc], return_counts=True)
        vk = {vfs_all[i][0] for i in np.nonzero(mc)[0] if vfs_all[i]}
        rows.append({"class": name, "images": int(mc.sum()), "share_%": round(100 * mc.mean(), 2),
                     "videos": int(len(vk)) if has_video else None,
                     "groups_image_comparison_only": int(len(np.unique(groups_visual[mc]))),
                     "groups (distinct locations)": int(len(ug)), "largest_group": int(cnt.max()),
                     "role": ("train only" if c in to_cls else ("novel" if name in novel_auto else "base")),
                     "images_in_multi_image_groups_%": round(100 * cnt[cnt > 1].sum() / mc.sum(), 1),
                     "width_range": f"{widths[mc].min()}-{widths[mc].max()}",
                     "height_range": f"{heights[mc].min()}-{heights[mc].max()}"})
    tab = pd.DataFrame(rows)
    tab.to_csv(ctx.audit_dir / "dataset_table.csv", index=False)
    if vt:
        pd.DataFrame(vt).to_csv(ctx.audit_dir / "videos.csv", index=False)
    comp = []
    for protocol, folds in folds_all.items():
        for f, d in enumerate(folds):
            for role in ("train", "val", "test"):
                cnts = np.bincount(labels[np.asarray(d[role], dtype=int)], minlength=len(classes))
                comp.append({"protocol": protocol, "fold": f, "role": role,
                             **{classes[c]: int(cnts[c]) for c in range(len(classes))}, "total": int(cnts.sum())})
    pd.DataFrame(comp).to_csv(ctx.audit_dir / "fold_composition.csv", index=False)
    if conflicts:
        pd.DataFrame([{"group": c["group"], "files": " | ".join(c["files"])} for c in conflicts]).to_csv(
            ctx.audit_dir / "label_conflicts.csv", index=False)

    meta = {
        "data_root": str(root), "classes": classes, "n_images": n,
        "random_same_class_pairs_overlapping": float((null_same >= pc_thr).mean()),
        "counts": {classes[c]: int((labels == c).sum()) for c in range(len(classes))},
        "hash_thr": args.hash_thr, "overlap_threshold": pc_thr, "edges_by_source": sources,
        "sequence_test": seq_info, "deep_duplicates": deep_info, "temporal_grouping": temporal_info,
        "n_groups": int(groups.max() + 1), "largest_group_fraction_of_class": worst,
        "label_conflict_groups": len(conflicts),
        "image_size_summary": {"width_median": float(np.median(widths)), "height_median": float(np.median(heights)),
                               "unique_sizes": int(len(set(zip(widths.tolist(), heights.tolist()))))},
        "leakage": split_info, "n_folds": args.n_folds, "val_frac": args.val_frac, "seed": args.seed,
        "smoke": ctx.smoke,
        "locations_per_class": {classes[c]: int(n_loc[c]) for c in range(C)},
        "videos_per_class": {classes[c]: int(n_vid_c[c]) for c in range(C)} if has_video else None,
        "train_only_classes": [classes[c] for c in to_cls],
        "train_only_classes_video_protocol": [classes[c] for c in to_cls_video],
        "evaluable_classes": [classes[c] for c in evaluable],
        "novel_auto": novel_auto, "min_test_groups": args.min_test_groups,
        "videos": vid_names, "n_video_folds": len(folds_all.get("video", [])),
        "video_folds_held_out": [vid_names[int(vid_id[d["test"][0]])] if d["test"] else None
                                 for d in folds_all.get("video", [])],
        "protocols": list(folds_all),
    }
    save_json(meta, ctx.audit_dir / "audit_meta.json")
    pc_info = {"thr": pc_thr, "null_same_class": null_same, "null_diff_class": null_diff,
               "adjacent": pc_vals.get("adjacent"), "knn": pc_vals.get("knn")}
    make_figures(ctx.audit_dir / "figures", root, records, classes, labels, groups, pc_info, rng)
    make_video_figures(ctx.audit_dir / "figures", vfs_all, labels, classes, curve, G, null_rate,
                       [classes[c] for c in to_cls], novel_auto, null_diff)
    try:
        make_rare_clips(ctx.audit_dir / "figures", root, records, classes, labels, groups, vfs_all)
    except Exception as ex:  # figure only - never fatal
        log(f"  rare-class clip figure skipped: {ex!r}")
    log("Per-class summary:\n" + tab.to_string(index=False))
    log(f"Audit done -> {ctx.audit_dir}")
    if conflicts:
        log(f"NOTE: {len(conflicts)} near-duplicate groups contain more than one class "
            "(label_conflicts.csv) - inspect them; they may be labelling errors or false matches.")
    return meta

"""Shared helpers: paths, seeding, JSON I/O, logging, environment info."""
from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Rare classes used as "novel" categories in the generalized few-shot protocol.
# "auto" (default): chosen by the audit - the rarest classes that occur at >= 2 separate
# locations, so that support and query images can come from different locations.
# DEFAULT_NOVEL is only a placeholder used before the audit exists.
DEFAULT_NOVEL = ("Cracks", "Grooves", "Joints")
_WARNED = set()


# --------------------------------------------------------------------------- #
# Context (paths + global switches)
# --------------------------------------------------------------------------- #
@dataclass
class Ctx:
    data_dir: Path
    work_dir: Path
    cache_dir: Path
    img_size: int = 224
    smoke: bool = False
    device: str = "cuda"
    data_on_gpu: bool = True
    novel_arg: str = "auto"
    extra: dict = field(default_factory=dict)

    @property
    def novel(self) -> tuple:
        """Novel classes: --novel if given and valid, otherwise the audit's choice."""
        meta = {}
        p = self.audit_dir / "audit_meta.json"
        if p.exists():
            try:
                meta = load_json(p)
            except Exception:
                meta = {}
        auto = tuple(meta.get("novel_auto") or ())
        arg = (self.novel_arg or "auto").strip()
        if arg.lower() != "auto":
            explicit = tuple(s.strip() for s in arg.split(",") if s.strip())
            bad = [c for c in explicit if c in set(meta.get("train_only_classes", ()))]
            if not bad:
                return explicit
            key = (str(p), explicit)
            if key not in _WARNED:
                _WARNED.add(key)
                log(f"NOTE: --novel {','.join(explicit)} ignored: {', '.join(bad)} occur(s) at a single location, so "
                    f"support and query images cannot come from different locations. Using the audit's choice: "
                    f"{', '.join(auto) or 'none'}.")
        return auto or DEFAULT_NOVEL

    @property
    def audit_dir(self) -> Path:
        return self.work_dir / "audit"

    @property
    def splits_dir(self) -> Path:
        return self.work_dir / "splits"

    @property
    def runs_dir(self) -> Path:
        return self.work_dir / "runs"

    @property
    def analysis_dir(self) -> Path:
        return self.work_dir / "analysis"

    @property
    def paper_dir(self) -> Path:
        return self.work_dir / "paper"

    @property
    def index_csv(self) -> Path:
        return self.audit_dir / "index.csv"


def make_ctx(args) -> Ctx:
    data_dir = Path(args.data_dir).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    if getattr(args, "smoke", False):
        work_dir = work_dir / "_smoke"
    cache_dir = Path(args.cache_dir).expanduser().resolve() if getattr(args, "cache_dir", None) else work_dir / "cache"
    novel_arg = str(getattr(args, "novel", None) or "auto")
    dev = "cpu"
    try:
        import torch  # noqa: F401

        if torch.cuda.is_available() and not getattr(args, "cpu", False):
            dev = "cuda"
    except Exception:  # torch not installed (audit can still run)
        dev = "cpu"
    ctx = Ctx(
        data_dir=data_dir,
        work_dir=work_dir,
        cache_dir=cache_dir,
        img_size=int(getattr(args, "img_size", 224)),
        smoke=bool(getattr(args, "smoke", False)),
        device=dev,
        data_on_gpu=not bool(getattr(args, "data_on_cpu", False)),
        novel_arg=novel_arg,
    )
    for d in (ctx.work_dir, ctx.cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    return ctx


# --------------------------------------------------------------------------- #
# Logging / timing
# --------------------------------------------------------------------------- #
def log(*msg):
    print(time.strftime("[%H:%M:%S]"), *msg, flush=True)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def fmt(self) -> str:
        return fmt_seconds(self.elapsed())


def fmt_seconds(s: float) -> str:
    s = int(round(s))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #
def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# JSON helpers (numpy-safe)
# --------------------------------------------------------------------------- #
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def _clean_nan(o):
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {str(k): _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    return o


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(_clean_nan(json.loads(json.dumps(obj, default=_json_default))), f, indent=2)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Environment info (for the reproducibility table)
# --------------------------------------------------------------------------- #
def env_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch
        import torchvision

        info.update(
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        )
    except Exception:
        pass
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except Exception:
        pass
    return info


def natural_key(s: str):
    """Sort key that orders 'img2' before 'img10'."""
    import re

    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# --------------------------------------------------------------------------- #
# Locating finished runs (canonical plan first, then any plan, e.g. 'smoke')
# --------------------------------------------------------------------------- #
CANONICAL_PLAN = {
    "sup-": "sup_main", "ours-full": "proto_full", "protonet-full": "proto_full", "yolo": "yolo",
    "ours-gfsl": "gfsl", "protonet-gfsl": "gfsl", "ce-base": "gfsl", "ce-finetune": "gfsl", "frozen-": "gfsl",
    "abl-": "ablation", "imb-": "imbalance", "le-": "labeleff", "proto-gfsl-": "tune",
}


def find_run(ctx: "Ctx", run_name: str, protocol: str = "group", fold: int = 0, plan: str | None = None,
             need: str = "metrics.json"):
    """Return the run directory containing `need`, or None."""
    sub = f"{protocol}_fold{fold}"
    plans = []
    if plan:
        plans.append(plan)
    for pre, pl in CANONICAL_PLAN.items():
        if run_name.startswith(pre):
            plans.append(pl)
    if protocol == "random":
        plans.insert(0, "leakage")
    if ctx.runs_dir.exists():
        plans += sorted(p.name for p in ctx.runs_dir.iterdir() if p.is_dir())
    seen = set()
    for pl in plans:
        if pl in seen:
            continue
        seen.add(pl)
        d = ctx.runs_dir / pl / run_name / sub
        if (d / need).exists():
            return d
    return None

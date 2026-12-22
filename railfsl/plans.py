"""Experiment registry ("plans") and a resumable runner.

Every run writes   <work>/runs/<plan>/<run-name>/<protocol>_fold<k>/metrics.json
and is skipped next time if that file exists, so a Colab disconnect only
costs the run that was in progress. Identical configurations that already
finished in another plan are re-used instead of re-trained.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from .common import Ctx, fmt_seconds, load_json, log, save_json, set_seed

ALL_FOLDS = (0, 1, 2, 3, 4)
TUNE_FOLDS = (0, 1, 2)
DEFAULT_LAM, DEFAULT_TAU = 0.5, 0.1
TUNE_GRID = [(0.0, 0.1), (0.1, 0.1), (0.5, 0.1), (1.0, 0.1), (0.1, 0.3), (0.5, 0.3), (1.0, 0.3)]

SUP_MODELS = {
    # name: extras computed inline on every fold, folds whose checkpoint is kept (for Grad-CAM)
    "resnet50": (("robustness", "mixed", "embed"), (0,)),
    "densenet121": (("robustness", "mixed"), (0,)),
    "vgg19": ((), ()),
    "efficientnet_b4": (("robustness",), ()),
    "convnext_tiny": (("robustness", "mixed"), ()),
    "swin_t": (("robustness",), ()),
    "mobilenet_v3_large": (("robustness",), ()),
}


def chosen_hparams(ctx: Ctx) -> dict:
    p = ctx.work_dir / "chosen_hparams.json"
    if p.exists():
        d = load_json(p)
        return {"lam": d["lam"], "tau": d["tau"], "source": "validation (chosen_hparams.json)"}
    return {"lam": DEFAULT_LAM, "tau": DEFAULT_TAU, "source": "default (run `select` after the tune plan)"}


def _tag(x):
    return str(x).replace(".", "p")


def video_folds(ctx: Ctx) -> tuple:
    """Folds of the leave-one-video-out protocol (one per source video; empty if unavailable)."""
    p = ctx.audit_dir / "audit_meta.json"
    try:
        return tuple(range(int(load_json(p).get("n_video_folds") or 0))) if p.exists() else ()
    except Exception:
        return ()


def build_plan(ctx: Ctx, name: str):
    """Return a list of run specs: dict(name, cfg, protocol, folds)."""
    hp = chosen_hparams(ctx)
    lam, tau = hp["lam"], hp["tau"]
    ours = dict(kind="proto", lam=lam, tau=tau)
    R = []

    def add(run_name, cfg, protocol="group", folds=ALL_FOLDS):
        R.append({"name": run_name, "cfg": cfg, "protocol": protocol, "folds": tuple(folds)})

    if name == "tune":
        for la, ta in TUNE_GRID:
            add(f"proto-gfsl-lam{_tag(la)}-tau{_tag(ta)}", dict(kind="proto", mode="gfsl", lam=la, tau=ta), folds=TUNE_FOLDS)
    elif name == "sup_main":
        for m, (extras, ck) in SUP_MODELS.items():
            add(f"sup-{m}", dict(kind="sup", model=m, extras=extras, ckpt_folds=ck))
    elif name == "proto_full":
        add("ours-full", dict(ours, mode="full", extras=("robustness", "mixed", "embed"), ckpt_folds=(0,)))
        add("protonet-full", dict(kind="proto", mode="full", lam=0.0, tau=0.1, extras=("robustness", "mixed", "embed"),
                                  ckpt_folds=(0,)))
    elif name == "yolo":
        add("yolo11s-cls", dict(kind="yolo", weights="yolo11s-cls.pt"))
        add("yolov8s-cls", dict(kind="yolo", weights="yolov8s-cls.pt"))
    elif name == "gfsl":
        add("ours-gfsl", dict(ours, mode="gfsl"))
        add("protonet-gfsl", dict(kind="proto", mode="gfsl", lam=0.0, tau=0.1))  # tau unused when lam=0
        add("ce-base-nc", dict(kind="sup", model="resnet50", train_classes="__base__", post="features_only"))
        for k in (1, 3, 5):
            add(f"ce-finetune-K{k}", dict(kind="sup", model="resnet50", novel_kshot=k))
        add("frozen-nc", dict(kind="frozen", method="nc"))
        add("frozen-lr", dict(kind="frozen", method="lr", draws=5))
    elif name == "leakage":
        add("sup-resnet50", dict(kind="sup", model="resnet50"), protocol="random")
        add("ours-full", dict(ours, mode="full"), protocol="random")
        add("frozen-lr", dict(kind="frozen", method="lr", fewshot=False), protocol="random")
    elif name == "lovo":  # leave one video out: generalisation to an unseen recording
        vf = video_folds(ctx)
        if vf:
            add("sup-resnet50", dict(kind="sup", model="resnet50"), protocol="video", folds=vf)
            add("ours-full", dict(ours, mode="full"), protocol="video", folds=vf)
            add("frozen-lr", dict(kind="frozen", method="lr", fewshot=False), protocol="video", folds=vf)
    elif name == "ablation":
        g = dict(ours, mode="gfsl")
        add("abl-backbone-resnet18", dict(g, backbone="resnet18"), folds=TUNE_FOLDS)
        add("abl-backbone-densenet121", dict(g, backbone="densenet121"), folds=TUNE_FOLDS)
        add("abl-backbone-convnext_tiny", dict(g, backbone="convnext_tiny"), folds=TUNE_FOLDS)
        add("abl-metric-cosine", dict(g, metric="cosine"), folds=TUNE_FOLDS)
        add("abl-no-pretraining", dict(g, pretrained=False), folds=TUNE_FOLDS)
        add("abl-aug-none", dict(g, aug="none"), folds=TUNE_FOLDS)
        add("abl-supcon-support-only", dict(g, scope="support"), folds=TUNE_FOLDS)
        add("abl-supcon-only", dict(g, w_cls=0.0, lam=1.0), folds=TUNE_FOLDS)
        add("abl-episodes-not-group-disjoint", dict(g, group_disjoint=False), folds=TUNE_FOLDS)
    elif name == "ablation_extra":
        g = dict(ours, mode="gfsl")
        add("abl-emb64", dict(g, emb_dim=64), folds=TUNE_FOLDS)
        add("abl-emb256", dict(g, emb_dim=256), folds=TUNE_FOLDS)
        add("abl-no-projection-head", dict(g, emb_dim=0), folds=TUNE_FOLDS)
        add("abl-metric-euclidean", dict(g, metric="euclidean"), folds=TUNE_FOLDS)
        add("abl-aug-strong", dict(g, aug="strong"), folds=TUNE_FOLDS)
        add("abl-supcon-separate-head", dict(g, supcon_head=True), folds=TUNE_FOLDS)
        add("abl-episodes-4000", dict(g, episodes=4000), folds=TUNE_FOLDS)
    elif name == "imbalance":
        add("imb-ce-unweighted", dict(kind="sup", model="resnet50", loss="ce"), folds=TUNE_FOLDS)
        add("imb-ce-sqrt-weights", dict(kind="sup", model="resnet50", loss="sqrt_wce"), folds=TUNE_FOLDS)
        add("imb-focal", dict(kind="sup", model="resnet50", loss="focal"), folds=TUNE_FOLDS)
        add("imb-balanced-sampler", dict(kind="sup", model="resnet50", loss="ce", sampler="balanced"), folds=TUNE_FOLDS)
    elif name == "labeleff":
        for k in (5, 10, 20, 50):
            add(f"le-sup-resnet50-K{k}", dict(kind="sup", model="resnet50", kshot=k, min_steps=300), folds=TUNE_FOLDS)
            add(f"le-ours-K{k}", dict(ours, mode="labeleff", kshot=k, episodes=1000, val_every=100), folds=TUNE_FOLDS)
    elif name == "sup_extra":
        add("sup-vit_b_16", dict(kind="sup", model="vit_b_16"))
        add("sup-lrnet", dict(kind="sup", model="lrnet", pretrained=False, epochs=40, batch_size=16, lr_head=1e-3))
    elif name == "smoke":
        f0 = (0,)
        add("sup-resnet50", dict(kind="sup", model="resnet50", extras=("robustness", "mixed", "embed"), ckpt_folds=(0,)), folds=f0)
        add("sup-lrnet", dict(kind="sup", model="lrnet", pretrained=False, batch_size=8), folds=f0)
        add("ours-full", dict(ours, mode="full", extras=("robustness", "mixed", "embed"), ckpt_folds=(0,)), folds=f0)
        add("protonet-full", dict(kind="proto", mode="full", lam=0.0, tau=0.1, ckpt_folds=(0,)), folds=f0)
        add("ours-gfsl", dict(ours, mode="gfsl", supcon_head=True, metric="cosine"), folds=f0)
        add("ce-base-nc", dict(kind="sup", model="resnet50", train_classes="__base__", post="features_only"), folds=f0)
        add("ce-finetune-K1", dict(kind="sup", model="resnet50", novel_kshot=1, loss="focal_w", sampler="balanced"), folds=f0)
        add("frozen-lr", dict(kind="frozen", method="lr"), folds=f0)
        add("frozen-nc", dict(kind="frozen", method="nc"), folds=f0)
        add("le-ours-K5", dict(ours, mode="labeleff", kshot=5), folds=f0)
        add("le-sup-resnet50-K5", dict(kind="sup", model="resnet50", kshot=5, min_steps=2), folds=f0)
        add("ours-full", dict(ours, mode="full"), protocol="random", folds=f0)
        if video_folds(ctx):
            add("sup-resnet50", dict(kind="sup", model="resnet50"), protocol="video", folds=f0)
        add("yolo11s-cls", dict(kind="yolo", weights="yolo11s-cls.pt"), folds=f0)
    else:
        raise ValueError(f"unknown plan '{name}'. Available: {', '.join(PLAN_NAMES)}")
    return R


PLAN_NAMES = ["tune", "sup_main", "proto_full", "yolo", "gfsl", "leakage", "lovo", "ablation", "ablation_extra",
              "imbalance", "labeleff", "sup_extra", "smoke"]


def _cfg_hash(cfg: dict, protocol: str, fold: int) -> str:
    keep = {k: v for k, v in cfg.items() if k not in ("extras_folds",)}
    s = json.dumps({"cfg": keep, "protocol": protocol, "fold": fold}, sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()


class Registry:
    """hash -> run dir of finished runs. Re-read and written under a file lock,
    so two plan processes (e.g. one per GPU) can share it safely."""

    def __init__(self, ctx: Ctx):
        self.path = ctx.runs_dir / "_registry.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _locked(self):
        import contextlib

        @contextlib.contextmanager
        def cm():
            try:
                import fcntl
            except ImportError:  # non-POSIX
                yield
                return
            with open(self.path.with_suffix(".lock"), "w") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)

        return cm()

    def _load(self):
        try:
            return load_json(self.path) if self.path.exists() else {}
        except Exception:
            return {}

    def find(self, h):
        p = self._load().get(h)
        return Path(p) if p and (Path(p) / "metrics.json").exists() else None

    def add(self, h, out_dir):
        with self._locked():
            d = self._load()
            d[h] = str(out_dir)
            save_json(d, self.path)


EST_MIN = {"sup": 8, "proto": 12, "yolo": 10, "frozen": 6}  # conservative minutes per run before timings exist


def _deadline():
    import os

    v = os.environ.get("RAIL_DEADLINE")
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _resolve_cfg(ctx, cfg):
    cfg = dict(cfg)
    cfg["novel"] = list(ctx.novel)
    if cfg.get("train_classes") == "__base__":
        cfg["train_classes"] = "__base__"
    return cfg


def run_plan(ctx: Ctx, name: str, folds=None, only=None, force=False, dry=False, stop_on_error=False):
    from .data import Index, build_or_load_cache, load_split

    specs = build_plan(ctx, name)
    if only:
        keys = [s.strip() for s in only.split(",") if s.strip()]
        specs = [s for s in specs if any(k in s["name"] for k in keys)]
    jobs = []
    for s in specs:
        fl = s["folds"] if folds is None else tuple(f for f in folds if f in s["folds"] or ctx.smoke)
        for f in fl:
            out = ctx.runs_dir / name / s["name"] / f"{s['protocol']}_fold{f}"
            jobs.append((s, f, out))
    hp = chosen_hparams(ctx)
    log(f"Plan '{name}': {len(jobs)} runs | SupCon lam={hp['lam']} tau={hp['tau']} [{hp['source']}]")
    if dry:
        for s, f, out in jobs:
            st = "done" if (out / "metrics.json").exists() else ("FAILED" if (out / "error.txt").exists() else "todo")
            print(f"  [{st:6s}] {s['name']:40s} {s['protocol']}_fold{f}")
        return
    index = Index(ctx)
    store = None
    reg = Registry(ctx)
    done_t, n_done, n_skip, failed = [], 0, 0, []
    deadline = _deadline()
    stopped = False
    for j, (s, f, out) in enumerate(jobs, 1):
        if (out / "metrics.json").exists() and not force:
            n_skip += 1
            continue
        if deadline is not None:
            est = (np.mean(done_t) if done_t else 60 * EST_MIN.get(s["cfg"].get("kind", "sup"), 10)) * 1.2
            if time.time() + est > deadline:
                log(f"Time budget reached: not starting '{s['name']}' fold {f} (needs ~{fmt_seconds(est)}). "
                    "Re-run the same command in the next session to continue.")
                stopped = True
                break
        cfg = _resolve_cfg(ctx, s["cfg"])
        if cfg.get("train_classes") == "__base__":
            cfg["train_classes"] = [c for c in index.classes if c not in ctx.novel]
        h = _cfg_hash(cfg, s["protocol"], f)
        prev = reg.find(h)
        if prev is not None and not force and prev != out:
            log(f"[{j}/{len(jobs)}] {s['name']} fold {f}: identical run found in {prev.parent.parent.name} - reusing")
            if out.exists():
                shutil.rmtree(out)
            shutil.copytree(prev, out, ignore=shutil.ignore_patterns("model.pt", "ultralytics"))
            n_done += 1
            continue
        out.mkdir(parents=True, exist_ok=True)
        if (out / "error.txt").exists():
            (out / "error.txt").unlink()
        save_json({"cfg": cfg, "protocol": s["protocol"], "fold": f, "plan": name}, out / "config.json")
        log(f"[{j}/{len(jobs)}] {name} :: {s['name']} :: {s['protocol']} fold {f}")
        t0 = time.time()
        try:
            split = load_split(ctx, s["protocol"], f)
            set_seed(int(cfg.get("seed", 0)) + 17 * f)
            kind = cfg["kind"]
            if kind != "yolo" and store is None:
                from .tensors import ImageStore

                store = ImageStore(build_or_load_cache(ctx, index), ctx.device, on_gpu=ctx.data_on_gpu)
            if kind == "sup":
                from .engine_sup import run_sup

                run_sup(ctx, index, store, split, cfg, out, f)
            elif kind == "proto":
                from .engine_proto import run_proto

                run_proto(ctx, index, store, split, cfg, out, f)
            elif kind == "frozen":
                from .fs_baselines import run_frozen

                run_frozen(ctx, index, store, split, cfg, out, f)
            elif kind == "yolo":
                from .yolo import run_yolo

                run_yolo(ctx, index, store, split, cfg, out, f)
            else:
                raise ValueError(kind)
            reg.add(h, out)
            n_done += 1
            dt = time.time() - t0
            done_t.append(dt)
            remaining = sum(1 for (_, _, o) in jobs[j:] if not (o / "metrics.json").exists())
            log(f"  finished in {fmt_seconds(dt)}; ~{fmt_seconds(np.mean(done_t) * remaining)} left in this plan "
                f"({remaining} runs)")
        except Exception as ex:
            failed.append(f"{s['name']} fold {f}")
            (out / "error.txt").write_text(traceback.format_exc())
            log(f"  ERROR: {ex!r} (traceback in {out / 'error.txt'})")
            if stop_on_error or ctx.smoke:
                traceback.print_exc()
                if stop_on_error:
                    raise
    log(f"Plan '{name}' {'paused (time budget)' if stopped else 'finished'}: {n_done} run, {n_skip} already done, "
        f"{len(failed)} failed.")
    if failed:
        log("Failed runs: " + "; ".join(failed) + "  -> re-run the same command to retry them.")
    return failed


def select_hparams(ctx: Ctx):
    """Pick (lam, tau) for the proposed method from the *validation* GFSL score
    of the tune plan (folds 0-2). Test results are never used."""
    rows = []
    for la, ta in TUNE_GRID:
        name = f"proto-gfsl-lam{_tag(la)}-tau{_tag(ta)}"
        vals, hs = [], []
        for f in TUNE_FOLDS if not ctx.smoke else (0,):
            p = ctx.runs_dir / "tune" / name / f"group_fold{f}" / "metrics.json"
            if p.exists():
                m = load_json(p)
                vals.append(m.get("val_gfsl", {}).get("macro_f1"))
                hs.append(m.get("val_gfsl", {}).get("harmonic_mean"))
        vals = [v for v in vals if v is not None]
        hs = [v for v in hs if v is not None]
        rows.append({"lam": la, "tau": ta, "n_folds": len(vals),
                     "val_macro_f1": float(np.mean(vals)) if vals else None,
                     "val_H": float(np.mean(hs)) if hs else None})
    cand = [r for r in rows if r["lam"] > 0 and r["val_macro_f1"] is not None]
    if not cand:
        log("No finished tune runs found - run `python -m railfsl plan tune` first.")
        return None
    best = max(cand, key=lambda r: (r["val_macro_f1"], r["val_H"] or 0))
    base = [r for r in rows if r["lam"] == 0 and r["val_macro_f1"] is not None]
    out = {"lam": best["lam"], "tau": best["tau"], "criterion": "mean validation GFSL macro-F1 (K=5), folds 0-2",
           "table": rows,
           "protonet_val_macro_f1": base[0]["val_macro_f1"] if base else None,
           "supcon_helps_on_validation": (best["val_macro_f1"] > base[0]["val_macro_f1"]) if base else None}
    save_json(out, ctx.work_dir / "chosen_hparams.json")
    log("Validation table (tune plan):")
    for r in rows:
        log(f"  lam={r['lam']:<4} tau={r['tau']:<4} val macro-F1={r['val_macro_f1']} H={r['val_H']} (folds={r['n_folds']})")
    log(f"Chosen: lam={best['lam']} tau={best['tau']}  (saved to chosen_hparams.json)")
    if out["supcon_helps_on_validation"] is False:
        log("NOTE: plain ProtoNet (lam=0) scored higher on validation than every SupCon setting. Keep going - the "
            "test results decide - but see the roadmap's decision point on how to frame the contribution.")
    return out


def status(ctx: Ctx):
    for name in PLAN_NAMES:
        if name == "smoke":
            continue
        try:
            specs = build_plan(ctx, name)
        except Exception:
            continue
        tot = done = fail = 0
        for s in specs:
            for f in s["folds"]:
                out = ctx.runs_dir / name / s["name"] / f"{s['protocol']}_fold{f}"
                tot += 1
                done += (out / "metrics.json").exists()
                fail += (out / "error.txt").exists() and not (out / "metrics.json").exists()
        print(f"  {name:15s} {done:3d}/{tot:<3d} done" + (f"  ({fail} failed)" if fail else ""))

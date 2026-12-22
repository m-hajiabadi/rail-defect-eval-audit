"""Command-line interface.

    python -m railfsl <command> [options]

Commands (run them in this order - see README.md):
    audit        dataset audit, near-duplicate groups, leakage-free splits     (E1)
    smoke        ~15-min end-to-end test of every code path on a tiny budget
    plan NAME    run an experiment plan (resumable). NAME is one of:
                 tune, sup_main, proto_full, yolo, gfsl, leakage, lovo, ablation,
                 ablation_extra, imbalance, labeleff, sup_extra
    select       choose SupCon (lambda, tau) from the validation results of `plan tune`
    xai          Grad-CAM / Grad-CAM++ with deletion-insertion + sanity checks  (E7)
    xai_extra    LayerCAM / Score-CAM / GradientSHAP on the same images, same verification  (E7b)
    embed        t-SNE + cluster-quality metrics of the embedding spaces       (E8)
    efficiency   parameters, FLOPs, latency                                    (E9)
    aggregate    all tables, figures, RESULTS_SUMMARY.md and paper_bundle.zip
    status       progress of every plan
    queue        run all plans unattended within a time budget, on 1+ GPUs (Kaggle)

Paths default to the environment variables RAIL_DATA and RAIL_WORK.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

# less fragmentation of GPU memory between models of very different sizes (must be set before torch loads)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from . import __version__
from .common import DEFAULT_NOVEL, Timer, env_info, log, make_ctx, save_json


def _common(p):
    p.add_argument("--data_dir", default=os.environ.get("RAIL_DATA", "Railway Track Surface Faults Dataset"),
                   help="folder that contains Cracks/, Flakings/, ... (or its parent)")
    p.add_argument("--work_dir", default=os.environ.get("RAIL_WORK", "rail_work"),
                   help="where splits, runs, tables and figures are written (use Google Drive on Colab)")
    p.add_argument("--cache_dir", default=os.environ.get("RAIL_CACHE"),
                   help="where the uint8 image cache is stored (default: <work_dir>/cache)")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--novel", default=os.environ.get("RAIL_NOVEL", "auto"),
                   help="comma-separated rare classes used as novel (exact folder names), or 'auto' (default): the "
                        "audit picks the rarest classes that occur at >= 2 separate locations")
    p.add_argument("--smoke", action="store_true", help="tiny budgets, separate work dir (<work_dir>/_smoke)")
    p.add_argument("--cpu", action="store_true", help="force CPU (very slow; for debugging only)")
    p.add_argument("--data_on_cpu", action="store_true", help="keep the image cache in CPU RAM instead of GPU")


def _audit_args(p):
    p.add_argument("--hash_thr", type=int, default=8, help="pHash/dHash Hamming distance for near-identical frames")
    p.add_argument("--pc_thr", type=float, default=None,
                   help="phase-correlation threshold for overlapping frames (default: data-driven)")
    p.add_argument("--pc_min", type=float, default=0.08, help="lower bound of the data-driven threshold")
    p.add_argument("--seq_gap", type=int, default=3, help="max gap between file numbers treated as neighbours")
    p.add_argument("--temporal_gap", default="auto",
                   help="group frames of the same video at most this many frames apart (0 = off). 'auto': the "
                        "smallest frame gap at which measured visual overlap falls below 1%% (10-100)")
    p.add_argument("--min_test_groups", type=int, default=2,
                   help="classes found at fewer separate locations are kept in training only (never tested)")
    p.add_argument("--knn_k", type=int, default=5, help="spectral nearest neighbours checked per image")
    p.add_argument("--max_hash_candidates", type=int, default=300000)
    p.add_argument("--deep_dups", choices=["auto", "on", "off"], default="auto",
                   help="also check ImageNet-feature mutual nearest neighbours (needs torch)")
    p.add_argument("--deep_k", type=int, default=5)
    p.add_argument("--max_group_frac", type=float, default=0.5)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--val_frac", type=float, default=0.125)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke_max_per_class", type=int, default=40)
    p.add_argument("--force", action="store_true", help="redo the audit even if splits exist")


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="python -m railfsl", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"railfsl {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit")
    _common(p)
    _audit_args(p)
    p = sub.add_parser("smoke")
    _common(p)
    _audit_args(p)
    p.add_argument("--skip_yolo", action="store_true")
    p = sub.add_parser("plan")
    _common(p)
    p.add_argument("name")
    p.add_argument("--folds", default=None, help="e.g. 0,1,2 (default: the plan's folds)")
    p.add_argument("--only", default=None, help="comma-separated substrings of run names to run")
    p.add_argument("--force", action="store_true", help="re-run even if results exist")
    p.add_argument("--dry", action="store_true", help="only list the runs and their status")
    p.add_argument("--stop_on_error", action="store_true")
    for name in ("select", "embed", "aggregate", "status"):
        _common(sub.add_parser(name))
    p = sub.add_parser("xai")
    _common(p)
    p.add_argument("--n_per_class", type=int, default=25)
    p.add_argument("--boxes", default=None, help="optional CSV relpath,x1,y1,x2,y2 for the pointing game")
    p = sub.add_parser("xai_extra")
    _common(p)
    p.add_argument("--n_samples", type=int, default=50, help="GradientSHAP samples per image")
    p.add_argument("--topk", type=int, default=128, help="Score-CAM: number of activation channels used")
    p.add_argument("--limit", type=int, default=0, help="explain only this many images (quick test); 0 = all")
    p = sub.add_parser("efficiency")
    _common(p)
    p.add_argument("--models", default=None)
    p = sub.add_parser("queue")
    _common(p)
    p.add_argument("--hours", type=float, default=None, help="time budget for this session (Kaggle: 11)")
    p.add_argument("--gpus", default=None, help="e.g. 0,1 to run two plans at a time (default: all visible GPUs)")
    p.add_argument("--plans", default=None, help="comma-separated plans (default: the core plans in order)")
    p.add_argument("--optional", action="store_true", help="also run labeleff, ablation_extra, sup_extra")
    p.add_argument("--no_analyses", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "smoke":
        args.smoke = True
    ctx = make_ctx(args)
    t = Timer()
    log(f"railfsl {__version__} {args.cmd} | data={ctx.data_dir} | work={ctx.work_dir} | device={ctx.device}")
    if args.cmd == "audit":
        from .audit import run_audit

        run_audit(ctx, args)
    elif args.cmd == "plan":
        from .plans import run_plan

        folds = tuple(int(f) for f in args.folds.split(",")) if args.folds else None
        failed = run_plan(ctx, args.name, folds, args.only, args.force, args.dry, args.stop_on_error)
        if failed:
            sys.exit(1)
    elif args.cmd == "select":
        from .plans import select_hparams

        select_hparams(ctx)
    elif args.cmd == "xai":
        from .xai import run_xai

        run_xai(ctx, args)
    elif args.cmd == "xai_extra":
        from .xai_extra import run_xai_extra

        run_xai_extra(ctx, args)
    elif args.cmd == "embed":
        from .analysis import run_embed

        run_embed(ctx, args)
    elif args.cmd == "efficiency":
        from .analysis import run_efficiency

        run_efficiency(ctx, args)
    elif args.cmd == "aggregate":
        from .aggregate import run_aggregate

        run_aggregate(ctx, args)
    elif args.cmd == "status":
        from .plans import status

        status(ctx)
    elif args.cmd == "queue":
        from .orchestrate import run_queue

        run_queue(ctx, args)
    elif args.cmd == "smoke":
        bad = run_smoke(ctx, args)
        log(f"done in {t.fmt()}")
        if bad:
            sys.exit(1)
        return
    log(f"done in {t.fmt()}")


def run_smoke(ctx, args):
    """Exercise every code path with tiny budgets (separate work dir)."""
    from .aggregate import run_aggregate
    from .analysis import run_efficiency, run_embed
    from .audit import run_audit
    from .plans import run_plan, select_hparams

    def run_xai(c, a):
        from .xai import run_xai as _x

        return _x(c, a)

    # always start from scratch: leftovers of an earlier smoke test (older code) would be "already done"
    import shutil

    if ctx.work_dir.name == "_smoke" and ctx.work_dir.exists():
        shutil.rmtree(ctx.work_dir)
        log(f"removed the previous smoke-test folder {ctx.work_dir}")
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    ctx.cache_dir.mkdir(parents=True, exist_ok=True)
    args.force = True
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        log("NOTE: ultralytics is not installed - the YOLO step will fail. Run `pip install ultralytics` "
            "(notebook cell 2) or add --skip_yolo.")
    save_json(env_info(), ctx.work_dir / "env.json")
    steps = []

    def step(name, fn):
        log(f"===== SMOKE: {name} =====")
        try:
            r = fn()
            ok = not (isinstance(r, list) and r)
            steps.append((name, "OK" if ok else f"FAILED runs: {r}"))
        except Exception as ex:
            import traceback

            traceback.print_exc()
            steps.append((name, f"ERROR {ex!r}"))

    args.deep_dups = "on"
    step("audit", lambda: run_audit(ctx, args))
    step("plan tune (2 configs)", lambda: run_plan(ctx, "tune", (0,), "lam0p0-tau0p1,lam0p5-tau0p1"))
    step("select", lambda: select_hparams(ctx))
    only = None if not args.skip_yolo else ",".join(
        n for n in ("sup-", "ours", "protonet", "ce-", "frozen", "le-"))
    step("plan smoke (all run types)", lambda: run_plan(ctx, "smoke", None, only))
    args.n_per_class, args.boxes = 3, None
    step("xai", lambda: run_xai(ctx, args))

    def run_xai_extra(c, a):
        from .xai_extra import run_xai_extra as _xe

        a.n_samples, a.topk, a.limit = 8, 16, 0
        return _xe(c, a)

    step("xai_extra", lambda: run_xai_extra(ctx, args))
    step("embed", lambda: run_embed(ctx, args))
    args.models = None
    step("efficiency", lambda: run_efficiency(ctx, args))
    step("aggregate", lambda: run_aggregate(ctx, args))
    log("===== SMOKE TEST SUMMARY =====")
    for n, s in steps:
        log(f"  {n:32s} {s}")
    bad = [n for n, s in steps if s != "OK"]
    if bad:
        log("Some steps failed - copy the traceback(s) above (or the error.txt files under "
            f"{ctx.runs_dir}) and send them for a fix.")
    else:
        log("All steps passed. You can start the real runs (see README.md, step 3).")
    return bad


if __name__ == "__main__":
    main()

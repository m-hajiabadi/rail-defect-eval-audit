"""Run the whole experiment queue unattended (Kaggle / Colab), within a time
budget, on one or several GPUs.

    python -m railfsl queue --hours 11            # P100 / single GPU
    python -m railfsl queue --hours 11 --gpus 0,1 # Kaggle "GPU T4 x2": two plans at a time

* Plans that use the chosen SupCon (lambda, tau) wait until `tune` + `select`
  are done; plans that do not (supervised baselines, YOLO, imbalance) start
  immediately on a free GPU.
* No new run is started if it would not finish before the budget ends; the
  next session continues where this one stopped (finished runs are skipped).
* When every plan is complete, the analyses (xai, embed, efficiency) run, and
  `aggregate` always runs at the end so partial tables are available.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

from .common import Ctx, fmt_seconds, log

CORE = ["tune", "sup_main", "proto_full", "gfsl", "leakage", "yolo", "ablation", "imbalance", "lovo"]
OPTIONAL = ["labeleff", "ablation_extra", "sup_extra"]
NEEDS_SELECT = {"proto_full", "gfsl", "leakage", "lovo", "ablation", "ablation_extra", "labeleff"}


def _base_args(args):
    out = ["--data_dir", str(args.data_dir), "--work_dir", str(args.work_dir), "--img_size", str(args.img_size),
           "--novel", args.novel]
    if args.cache_dir:
        out += ["--cache_dir", str(args.cache_dir)]
    if args.data_on_cpu:
        out.append("--data_on_cpu")
    return out


def _run(cmd, gpu, env_extra, tag, log_path):
    env = dict(os.environ, **env_extra)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as lf:
        lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)} (gpu {gpu}) =====\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            print(f"[{tag}] {line}", end="", flush=True)
        return p.wait()


def run_queue(ctx: Ctx, args):
    from .plans import chosen_hparams, select_hparams, status

    plans = [p.strip() for p in args.plans.split(",")] if args.plans else CORE + (OPTIONAL if args.optional else [])
    if args.gpus:
        gpus = [g.strip() for g in args.gpus.split(",")]
    else:
        try:
            import torch

            n = torch.cuda.device_count()
        except Exception:
            n = 0
        gpus = [str(i) for i in range(n)] or [None]
    deadline = time.time() + args.hours * 3600 if args.hours else None
    env_extra = {"RAIL_DEADLINE": str(deadline)} if deadline else {}
    py = [sys.executable, "-m", "railfsl"]
    base = _base_args(args)
    logs = ctx.work_dir / "logs"
    t0 = time.time()
    log(f"Queue: {plans} on GPU(s) {gpus}; budget {args.hours} h" if args.hours else f"Queue: {plans} on GPU(s) {gpus}")

    # 1) audit (no-op when splits already exist) and the shared image cache, before any worker starts
    if _run(py + ["audit"] + base, gpus[0], env_extra, "audit", logs / "audit.log") != 0:
        log("Audit failed - see logs/audit.log")
        return
    from .data import Index, build_or_load_cache

    build_or_load_cache(ctx, Index(ctx))

    state = {"select_done": (ctx.work_dir / "chosen_hparams.json").exists(), "running": set()}
    pending = list(plans)
    lock = threading.Lock()

    def ensure_select():
        if not state["select_done"]:
            select_hparams(ctx)
            state["select_done"] = True
            hp = chosen_hparams(ctx)
            log(f"SupCon hyper-parameters for the remaining plans: lam={hp['lam']} tau={hp['tau']} ({hp['source']})")

    def worker(gpu):
        tag = f"gpu{gpu}" if gpu is not None else "cpu"
        while True:
            with lock:
                if deadline and time.time() > deadline - 300:
                    return
                if not pending:
                    return
                tune_open = "tune" in pending or "tune" in state["running"]
                if not tune_open and not state["select_done"]:
                    ensure_select()
                pick = None
                for p in pending:
                    if p in NEEDS_SELECT and not state["select_done"]:
                        continue
                    pick = p
                    break
                if pick is not None:
                    pending.remove(pick)
                    state["running"].add(pick)
            if pick is None:
                time.sleep(20)
                continue
            log(f"[{tag}] starting plan '{pick}' (elapsed {fmt_seconds(time.time() - t0)})")
            _run(py + ["plan", pick] + base, gpu, env_extra, f"{tag}:{pick}", logs / f"{pick}.log")
            with lock:
                state["running"].discard(pick)
                if pick == "tune":
                    ensure_select()

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    # 2) analyses once every plan is complete, then the tables
    from .plans import build_plan

    def complete(name):
        for s in build_plan(ctx, name):
            for f in s["folds"]:
                if not (ctx.runs_dir / name / s["name"] / f"{s['protocol']}_fold{f}" / "metrics.json").exists():
                    return False
        return True

    all_done = all(complete(p) for p in plans)
    time_left = (deadline - time.time()) if deadline else 1e9
    if all_done and time_left > 45 * 60 and not args.no_analyses:
        for cmd in (["xai"], ["embed"], ["efficiency"]):
            _run(py + cmd + base, gpus[0], env_extra, cmd[0], logs / f"{cmd[0]}.log")
    elif not all_done:
        log("Not every plan is complete yet - the analyses (xai/embed/efficiency) will run in a later session.")
    _run(py + ["aggregate"] + base, None, {}, "aggregate", logs / "aggregate.log")
    status(ctx)
    log(f"Queue session finished after {fmt_seconds(time.time() - t0)}; "
        f"{'ALL PLANS COMPLETE' if all_done else 'continue in the next session'}.")

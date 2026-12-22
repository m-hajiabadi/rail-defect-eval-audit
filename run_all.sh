#!/usr/bin/env bash
# Full experiment sequence. Safe to re-run: finished runs are skipped.
# Usage:  bash run_all.sh            (core plans)
#         bash run_all.sh --all      (also the optional plans)
set -u
: "${RAIL_WORK:?set RAIL_WORK (results folder, e.g. on Google Drive)}"
: "${RAIL_DATA:?set RAIL_DATA (folder containing Cracks/, Flakings/, ...)}"
PY="python -m railfsl"

$PY audit
$PY smoke || { echo "Smoke test failed - send the traceback before running the long plans."; exit 1; }
$PY plan tune
$PY select
for p in sup_main proto_full gfsl leakage yolo ablation imbalance lovo; do
  $PY plan "$p"
done
if [[ "${1:-}" == "--all" ]]; then
  for p in labeleff ablation_extra sup_extra; do $PY plan "$p"; done
fi
$PY xai
$PY embed
$PY efficiency
$PY aggregate
$PY status

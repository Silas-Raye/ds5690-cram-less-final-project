#!/usr/bin/env bash
# Runs the whole experiment pipeline, for example overnight:
#   1. pilot_alpha grid, then pick alpha for C2 and C5
#   2. uniform (capacity calibration) grid
#   3. main grid
#   4. tables and figures for all three
#
# Usage:
#   WORKERS=2 bash scripts/run_all.sh
#   WORKERS=2 SET="steps=8000 compile=true" bash scripts/run_all.sh
#
# Every grid resumes, so rerunning this script after a crash continues where
# it stopped. A log goes to runs/run_all.log.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
workers="${WORKERS:-1}"
set_args=()
if [[ -n "${SET:-}" ]]; then
  read -r -a set_values <<< "${SET}"
  set_args=(--set "${set_values[@]}")
fi
mkdir -p runs
exec > >(tee -a runs/run_all.log) 2>&1

echo "== $(date) run_all.sh: workers=${workers} set='${SET:-}'"
python scripts/run_grid.py configs/pilot_alpha.json --workers "${workers}" "${set_args[@]}"
python scripts/analyze.py runs/pilot_alpha
python scripts/pick_alpha.py
python scripts/run_grid.py configs/uniform_tuned.json --workers "${workers}" "${set_args[@]}"
python scripts/run_grid.py configs/main_tuned.json --workers "${workers}" "${set_args[@]}"
python scripts/analyze.py runs/uniform
python scripts/analyze.py runs/main
echo "== $(date) run_all.sh finished. Commit results/ and send results/main/summary.md."

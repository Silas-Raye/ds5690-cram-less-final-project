#!/usr/bin/env python
"""Picks the best selection ratio alpha from the pilot and writes tuned grids.

Usage:
    python scripts/pick_alpha.py

Reads runs/pilot_alpha/, chooses the alpha with the highest accurate fact count
for C2 (losshf) and for C5 (soft_losshf) separately, and writes:
    results/pilot_alpha/chosen_alpha.json
    configs/main_tuned.json      configs/main.json with the chosen alphas
    configs/uniform_tuned.json   configs/uniform.json with the chosen alphas

The paper also tunes alpha by grid search to maximize training fact accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TUNED = ("losshf", "lossh", "soft_losshf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=Path, default=REPO / "runs" / "pilot_alpha")
    parser.add_argument("--configs", type=Path, nargs="*", default=[REPO / "configs" / "main.json", REPO / "configs" / "uniform.json"])
    args = parser.parse_args()

    scores: dict[str, dict[float, list[float]]] = {}
    for final_path in sorted(args.pilot.glob("*/final.json")):
        final = json.loads(final_path.read_text())
        cfg = final["config"]
        if cfg["method"] in TUNED:
            scores.setdefault(cfg["method"], {}).setdefault(cfg["alpha"], []).append(final["acc_count"])
    if not scores:
        sys.exit(f"No finished LossHF or soft LossHF runs in {args.pilot}. Run configs/pilot_alpha.json first.")

    chosen = {}
    for method, by_alpha in scores.items():
        means = {a: sum(v) / len(v) for a, v in by_alpha.items()}
        best = max(means, key=means.get)
        chosen[method] = {"alpha": best, "acc_count_by_alpha": dict(sorted(means.items()))}
        print(f"{method}: best alpha = {best:g} (accurate facts by alpha: " + ", ".join(f"{a:g}: {m:,.0f}" for a, m in sorted(means.items())) + ")")

    out_dir = REPO / "results" / "pilot_alpha"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chosen_alpha.json").write_text(json.dumps(chosen, indent=2))

    for cfg_path in args.configs:
        grid = json.loads(cfg_path.read_text())
        for cond in grid["conditions"]:
            method = cond.get("method")
            if method in chosen:
                cond["alpha"] = chosen[method]["alpha"]
        grid["description"] = grid.get("description", "") + f" Alpha tuned by scripts/pick_alpha.py: { {m: c['alpha'] for m, c in chosen.items()} }."
        tuned = cfg_path.with_name(cfg_path.stem + "_tuned.json")
        tuned.write_text(json.dumps(grid, indent=2) + "\n")
        print(f"Wrote {tuned.relative_to(REPO)}")


if __name__ == "__main__":
    main()

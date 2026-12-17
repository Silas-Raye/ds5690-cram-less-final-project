#!/usr/bin/env python
"""Copies trained models from one grid cell into demo/models/ for the demo app.

Usage:
    python scripts/export_demo.py runs/main --beta 1 --ratio 2 --seed 0
    python scripts/export_demo.py runs/followup_r2 --beta 1 --ratio 2 --label 12000steps

Copies model.pt for each primary condition (C1-C5) in that cell to
demo/models/beta<beta>_r<ratio>_seed<seed>/<key>.pt, plus phonebook.json so the
app can rebuild the same facts. Run it once per cell you want in the demo.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid_dir", type=Path)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--ratio", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO / "demo" / "models")
    parser.add_argument("--label", default="", help="Suffix for the cell folder name, such as 12000steps, to keep cells from different grids apart.")
    args = parser.parse_args()

    cell = f"beta{args.beta:g}_r{args.ratio:g}_seed{args.seed}" + (f"_{args.label}" if args.label else "")
    dest = args.out / cell
    copied, spec = [], None
    for d in sorted(p for p in args.grid_dir.iterdir() if p.is_dir()):
        meta_p, final_p, model_p = d / "meta.json", d / "final.json", d / "model.pt"
        if not (meta_p.exists() and final_p.exists()):
            continue
        meta, final = json.loads(meta_p.read_text()), json.loads(final_p.read_text())
        cfg = final["config"]
        if not meta.get("primary", True) or cfg["beta"] != args.beta or cfg["seed"] != args.seed:
            continue
        if meta.get("capacity_ratio") is None or abs(meta["capacity_ratio"] - args.ratio) > 1e-9:
            continue
        if not model_p.exists():
            print(f"Skipping {d.name}: no model.pt (the run used --save-model false).")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_p, dest / f"{meta['key']}.pt")
        copied.append(meta["key"])
        spec = {k: cfg[k] for k in ("n_facts", "n_digits", "beta", "seed", "size")}
        spec["samples_trained"] = final["samples_trained"]
    if not copied:
        sys.exit(f"No primary runs with saved models match beta={args.beta:g}, ratio={args.ratio:g}, seed={args.seed} in {args.grid_dir}.")
    (dest / "phonebook.json").write_text(json.dumps(spec, indent=2))
    print(f"Exported {', '.join(copied)} to {dest}")


if __name__ == "__main__":
    main()

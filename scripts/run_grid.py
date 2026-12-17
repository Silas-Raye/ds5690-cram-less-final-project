#!/usr/bin/env python
"""Runs every cell of an experiment grid, resuming where it left off.

A grid file (JSON) has four parts:

  name        folder name under --runs-dir
  base        RunConfig fields shared by every run
  axes        lists to cross: beta, seed, and either capacity_ratio or n_facts
  conditions  one entry per condition: key, label, primary, plus RunConfig
              overrides such as method and alpha

capacity_ratio sets n_facts to ratio x the 2 bits/parameter limit of the
model size, so a ratio of 2 means twice as many facts as the model can hold.

Usage:
    python scripts/run_grid.py configs/main.json --dry-run
    python scripts/run_grid.py configs/main.json --workers 2
    python scripts/run_grid.py configs/main.json --set steps=8000 --only C1,C2

Runs are ordered by seed first, so a stopped grid still has complete seed-0
results. A run with a final.json is skipped. Failures go to failures.log.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from tqdm.auto import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cramless.config import RunConfig, config_from_dict  # noqa: E402
from cramless.data import capacity_facts  # noqa: E402
from cramless.model import GPT, GPTConfig  # noqa: E402
from cramless.train import train  # noqa: E402

META_KEYS = ("key", "label", "primary")


def parse_value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    return text


def expand(grid: dict, overrides: dict, only: set[str] | None) -> list[dict]:
    base = {**grid.get("base", {}), **overrides}
    axes = grid.get("axes", {})
    seeds = axes.get("seed", [0])
    betas = axes.get("beta", [base.get("beta", 1.0)])
    if "capacity_ratio" in axes:
        sizes = [("capacity_ratio", r) for r in axes["capacity_ratio"]]
    else:
        sizes = [("n_facts", n) for n in axes.get("n_facts", [base.get("n_facts", 24_000)])]
    param_cache: dict[str, int] = {}
    runs = []
    for seed, (size_kind, size_val), beta, cond in itertools.product(seeds, sizes, betas, grid["conditions"]):
        if only and cond["key"] not in only:
            continue
        fields = {k: v for k, v in cond.items() if k not in META_KEYS}
        cfg_dict = {**base, **fields, "beta": beta, "seed": seed}
        model_size = cfg_dict.get("size", RunConfig().size)
        if model_size not in param_cache:
            param_cache[model_size] = GPT(GPTConfig.from_size(model_size)).n_params()
        n_digits = cfg_dict.get("n_digits", RunConfig().n_digits)
        if size_kind == "capacity_ratio":
            cfg_dict["n_facts"] = int(round(size_val * capacity_facts(param_cache[model_size], n_digits)))
            tag = f"r{size_val:g}"
        else:
            cfg_dict["n_facts"] = int(size_val)
            tag = f"n{int(size_val)}"
        name = f"{cond['key']}__beta{beta:g}__{tag}__seed{seed}"
        meta = {
            "grid": grid["name"],
            "name": name,
            "key": cond["key"],
            "label": cond.get("label", cond["key"]),
            "primary": bool(cond.get("primary", True)),
            "capacity_ratio": size_val if size_kind == "capacity_ratio" else None,
            "n_params": param_cache[model_size],
        }
        runs.append({"name": name, "cfg": cfg_dict, "meta": meta})
    return runs


def cli_args(cfg: RunConfig) -> list[str]:
    args = []
    for k, v in asdict(cfg).items():
        args += ["--" + k.replace("_", "-"), ("true" if v else "false") if isinstance(v, bool) else str(v)]
    return args


def run_one(run: dict, run_dir: Path, in_process: bool) -> dict:
    cfg = config_from_dict({**run["cfg"], "out_dir": str(run_dir), "quiet": not in_process})
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(run["meta"], indent=2))
    if in_process:
        return train(cfg, show_progress=True, position=1)
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    proc = subprocess.run([sys.executable, "-m", "cramless.train", *cli_args(cfg)], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:])
    return json.loads((run_dir / "final.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid", type=Path, help="Grid definition (JSON).")
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    parser.add_argument("--workers", type=int, default=1, help="Training processes to run at once.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override base fields, for example steps=8000.")
    parser.add_argument("--only", default="", help="Comma-separated condition keys to run.")
    parser.add_argument("--dry-run", action="store_true", help="List the runs without training.")
    args = parser.parse_args()

    grid = json.loads(args.grid.read_text())
    overrides = {}
    for item in args.set:
        if "=" not in item:
            sys.exit(f"--set expects KEY=VALUE; got '{item}'.")
        k, v = item.split("=", 1)
        overrides[k.replace("-", "_")] = parse_value(v)
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    runs = expand(grid, overrides, only)
    grid_dir = args.runs_dir / grid["name"]
    todo = [r for r in runs if not (grid_dir / r["name"] / "final.json").exists()]

    print(f"Grid '{grid['name']}': {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to run.")
    if args.dry_run:
        for r in todo:
            c = r["cfg"]
            print(f"  {r['name']:<45} method={c['method']:<12} n_facts={c['n_facts']:>8} steps={c.get('steps')}")
        return

    grid_dir.mkdir(parents=True, exist_ok=True)
    (grid_dir / "grid.json").write_text(json.dumps({**grid, "overrides": overrides}, indent=2))
    failures = grid_dir / "failures.log"
    t0 = time.perf_counter()
    with tqdm(total=len(todo), desc=f"Grid {grid['name']}", position=0, dynamic_ncols=True) as bar:
        def record(run, result=None, error=None):
            if error is not None:
                with failures.open("a") as f:
                    f.write(f"--- {run['name']}\n{error}\n")
                bar.set_postfix(last=f"FAILED {run['name']}")
            else:
                bar.set_postfix(last=run["name"], acc=f"{result.get('acc_count', 0):.0f}")
            bar.update(1)

        if args.workers <= 1:
            for run in todo:
                try:
                    record(run, run_one(run, grid_dir / run["name"], in_process=True))
                except Exception:
                    record(run, error=traceback.format_exc())
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(run_one, run, grid_dir / run["name"], False): run for run in todo}
                for fut in as_completed(futures):
                    run = futures[fut]
                    try:
                        record(run, fut.result())
                    except Exception:
                        record(run, error=traceback.format_exc())
    minutes = (time.perf_counter() - t0) / 60
    print(f"Finished in {minutes:.1f} min. Results in {grid_dir}.")
    if failures.exists():
        print(f"Some runs failed. See {failures}.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Short profiling batch to run before choosing the experiment grid.

The batch has three phases:

  A. Throughput: milliseconds per training step and peak GPU memory for each
     model size and batch size, with and without torch.compile, plus the
     extra cost of the paper's LossHF selection.
  B. Learning check: short runs that show whether each method learns, how
     fast, and which learning rate works for the small model.
  C. Concurrency: whether running several training processes at once raises
     total throughput on one GPU.

Usage:
    python scripts/profile_gpu.py            # full batch on the GPU, about 15-25 min
    python scripts/profile_gpu.py --smoke    # tiny CPU check that the code runs

Writes results/profile/profile.json and results/profile/profile_summary.md.
Send profile_summary.md back for planning the experiment grid.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cramless.config import RunConfig  # noqa: E402
from cramless.data import capacity_facts  # noqa: E402
from cramless.model import GPT, GPTConfig  # noqa: E402
from cramless.train import Trainer, train  # noqa: E402


def n_params_for(size: str) -> int:
    return GPT(GPTConfig.from_size(size)).n_params()


def time_config(size: str, batch: int, method: str, use_compile: bool, device: str, n_warm: int, n_timed: int) -> dict:
    cfg = RunConfig(
        method=method,
        size=size,
        batch_size=batch,
        n_facts=100_000,
        beta=1.0,
        alpha=0.5,
        steps=10_000,
        compile=use_compile,
        device=device,
        quiet=True,
    )
    row = {"size": size, "batch": batch, "method": method, "compile": use_compile}
    try:
        trainer = Trainer(cfg)
        row["n_params"] = trainer.n_params
        if trainer.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.device)
        t0 = time.perf_counter()
        for _ in range(n_warm):
            trainer.step()
        trainer.sync()
        row["warmup_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        for _ in range(n_timed):
            trainer.step()
        trainer.sync()
        ms = 1000.0 * (time.perf_counter() - t1) / n_timed
        row["ms_per_step"] = ms
        row["samples_per_s"] = batch / (ms / 1000.0)
        if trainer.device.type == "cuda":
            row["peak_mem_mib"] = torch.cuda.max_memory_allocated(trainer.device) / 2**20
        if trainer.selector is not None:
            row["candidates_per_step"] = trainer.candidates / (n_warm + n_timed)
        del trainer
    except Exception as exc:  # record OOM and similar failures, then keep going
        row["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def phase_a(args, outer) -> list[dict]:
    jobs = []
    for size in args.sizes:
        for batch in args.batches:
            jobs.append((size, batch, "standard", False))
        jobs.append((size, args.ref_batch, "losshf", False))
        if args.compile:
            jobs.append((size, args.ref_batch, "standard", True))
    rows = []
    for size, batch, method, use_compile in tqdm(jobs, desc="A: throughput", leave=False, dynamic_ncols=True):
        rows.append(time_config(size, batch, method, use_compile, args.device, args.warm_steps, args.timed_steps))
        outer.update(1)
    return rows


def phase_b(args, outer) -> list[dict]:
    size = args.learn_size
    p = n_params_for(size)
    cap = capacity_facts(p, 10)
    under = max(1000, int(round(0.5 * cap)))
    over = max(2000, int(round(2.0 * cap)))
    base = dict(size=size, batch_size=args.ref_batch, steps=args.learn_steps, eval_every=max(1, args.learn_steps // 6), device=args.device, save_model=False, quiet=False)
    runs = []
    for lr in args.lrs:
        runs.append((f"uniform_lr{lr:g}", dict(method="standard", n_facts=under, beta=0.0, lr=lr)))
    for method in ("standard", "losshf", "soft_losshf", "focal", "invfreq"):
        runs.append((f"zipf1_over_{method}", dict(method=method, n_facts=over, beta=1.0, lr=args.lrs[len(args.lrs) // 2])))
    rows = []
    for name, overrides in tqdm(runs, desc="B: learning check", leave=False, dynamic_ncols=True):
        cfg = RunConfig(**{**base, **overrides, "out_dir": str(args.out / "runs" / name)})
        final = train(cfg, show_progress=True, position=2)
        curve = [json.loads(line) for line in (args.out / "runs" / name / "metrics.jsonl").read_text().splitlines()]
        rows.append(
            {
                "name": name,
                "method": cfg.method,
                "n_facts": cfg.n_facts,
                "beta": cfg.beta,
                "lr": cfg.lr,
                "steps": cfg.steps,
                "wall_s": final["wall_s"],
                "acc_count": final["acc_count"],
                "exact_match_count": final["exact_match_count"],
                "bits_per_param": final["bits_per_param"],
                "capacity_facts_2bit": final["capacity_facts_2bit"],
                "flops_total": final["flops_total"],
                "curve": [(r["step"], round(r["acc_count"], 1), round(r["bits_per_param"], 3)) for r in curve],
            }
        )
        outer.update(1)
    return rows


def phase_c(args, outer) -> list[dict]:
    rows = []
    for k in tqdm(args.concurrency, desc="C: concurrency", leave=False, dynamic_ncols=True):
        dirs = [args.out / "concurrency" / f"k{k}_{i}" for i in range(k)]
        cmds = [
            [
                sys.executable, "-m", "cramless.train",
                "--size", args.learn_size,
                "--batch-size", str(args.ref_batch),
                "--steps", str(args.conc_steps),
                "--eval-every", str(args.conc_steps),
                "--n-facts", "50000",
                "--seed", str(i),
                "--device", args.device,
                "--save-model", "false",
                "--quiet", "true",
                "--out-dir", str(d),
            ]
            for i, d in enumerate(dirs)
        ]
        env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
        t0 = time.perf_counter()
        procs = [subprocess.Popen(c, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) for c in cmds]
        errors = [p.communicate()[1].decode()[-300:] for p in procs]
        wall = time.perf_counter() - t0
        finals = [json.loads((d / "final.json").read_text()) for d in dirs if (d / "final.json").exists()]
        row = {"processes": k, "wall_s_including_startup": wall}
        if len(finals) == k:
            slowest = max(f["wall_s"] for f in finals)
            row["train_wall_s_slowest"] = slowest
            row["aggregate_steps_per_s"] = k * args.conc_steps / slowest
        else:
            row["error"] = " | ".join(e for e in errors if e)
        rows.append(row)
        outer.update(1)
    base = next((r.get("aggregate_steps_per_s") for r in rows if r["processes"] == 1), None)
    for r in rows:
        if base and r.get("aggregate_steps_per_s"):
            r["speedup_vs_1"] = r["aggregate_steps_per_s"] / base
    return rows


def environment() -> dict:
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["cuda"] = torch.version.cuda
        env["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    try:
        env["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return env


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def write_summary(path: Path, result: dict) -> None:
    lines = ["# Profiling summary", "", "## Environment", "", "```", json.dumps(result["environment"], indent=2), "```", ""]
    lines += ["## A. Throughput", "", "| Size | Params | Batch | Method | Compile | ms/step | Samples/s | Peak MiB | Candidates/step | Error |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in result["phase_a"]:
        lines.append(
            f"| {r['size']} | {fmt(r.get('n_params'))} | {r['batch']} | {r['method']} | {r['compile']} | {fmt(r.get('ms_per_step'), 2)} | "
            f"{fmt(r.get('samples_per_s'), 0)} | {fmt(r.get('peak_mem_mib'), 0)} | {fmt(r.get('candidates_per_step'), 0)} | {r.get('error', '')} |"
        )
    lines += ["", "## B. Learning check", "", "| Run | Facts | beta | lr | Steps | Wall s | Accurate facts | Exact match | Bits/param | 2-bit limit (facts) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in result["phase_b"]:
        lines.append(
            f"| {r['name']} | {fmt(r['n_facts'])} | {r['beta']} | {r['lr']:g} | {r['steps']} | {fmt(r['wall_s'])} | "
            f"{fmt(r['acc_count'], 0)} | {fmt(r['exact_match_count'])} | {fmt(r['bits_per_param'], 3)} | {fmt(r['capacity_facts_2bit'], 0)} |"
        )
    lines += ["", "Learning curves (step, accurate facts, bits/param):", ""]
    for r in result["phase_b"]:
        lines.append(f"- {r['name']}: {r['curve']}")
    lines += ["", "## C. Concurrency", "", "| Processes | Aggregate steps/s | Speedup vs 1 | Error |", "| --- | --- | --- | --- |"]
    for r in result["phase_c"]:
        lines.append(f"| {r['processes']} | {fmt(r.get('aggregate_steps_per_s'), 1)} | {fmt(r.get('speedup_vs_1'), 2)} | {r.get('error', '')} |")
    lines += ["", f"Total profiling time: {result['total_minutes']:.1f} min", ""]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Run a tiny CPU version to check that the code works.")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "profile")
    parser.add_argument("--skip", default="", help="Phases to skip, for example 'C' or 'BC'.")
    args = parser.parse_args()

    if args.smoke:
        args.device = "cpu"
        args.sizes, args.batches, args.ref_batch = ["xxs", "xs"], [32, 128], 64
        args.compile, args.warm_steps, args.timed_steps = False, 2, 3
        args.learn_size, args.learn_steps, args.lrs = "xxs", 40, [1e-3, 3e-3]
        args.concurrency, args.conc_steps = [1, 2], 20
        args.out = args.out.parent / "profile_smoke"
    else:
        if not torch.cuda.is_available():
            sys.exit("No CUDA GPU found. Check `nvidia-smi` and the PyTorch install, or run with --smoke on a CPU.")
        args.device = "cuda"
        args.sizes, args.batches, args.ref_batch = ["xs", "s", "m", "l"], [1024, 4096, 16384], 4096
        args.compile, args.warm_steps, args.timed_steps = True, 5, 25
        args.learn_size, args.learn_steps, args.lrs = "s", 3000, [3e-4, 1e-3, 3e-3]
        args.concurrency, args.conc_steps = [1, 2, 4], 600

    args.out.mkdir(parents=True, exist_ok=True)
    n_a = len(args.sizes) * (len(args.batches) + 1 + int(args.compile))
    n_b = len(args.lrs) + 5
    n_c = len(args.concurrency)
    total = (0 if "A" in args.skip else n_a) + (0 if "B" in args.skip else n_b) + (0 if "C" in args.skip else n_c)

    t0 = time.perf_counter()
    result = {"environment": environment(), "phase_a": [], "phase_b": [], "phase_c": []}
    with tqdm(total=total, desc="Profiling (all phases)", position=0, dynamic_ncols=True) as outer:
        if "A" not in args.skip:
            result["phase_a"] = phase_a(args, outer)
        if "B" not in args.skip:
            result["phase_b"] = phase_b(args, outer)
        if "C" not in args.skip:
            result["phase_c"] = phase_c(args, outer)
    result["total_minutes"] = (time.perf_counter() - t0) / 60.0

    (args.out / "profile.json").write_text(json.dumps(result, indent=2))
    write_summary(args.out / "profile_summary.md", result)
    print(f"\nWrote {args.out / 'profile_summary.md'}")


if __name__ == "__main__":
    main()

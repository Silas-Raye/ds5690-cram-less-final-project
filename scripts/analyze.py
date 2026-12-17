#!/usr/bin/env python
"""Turns a grid's run folders into tables and figures.

Usage:
    python scripts/analyze.py runs/main
    python scripts/analyze.py runs/pilot_alpha --out results/pilot_alpha

Writes to results/<grid name>/ by default:
    summary.csv          one row per run
    summary_agg.csv      mean and standard deviation across seeds
    summary.md           Markdown tables for the README and slides
    fig_*.png            figures (see FIGURES below)

FIGURES
    fig_weight_curves.png          weight each condition gives a fact, by loss
    fig_acc_vs_ratio_beta*.png     accurate facts vs. facts-to-capacity ratio
    fig_exposure_beta*_r*.png      accuracy by how often a fact appears
    fig_flops_beta*_r*.png         accurate facts vs. training compute
    fig_variants_beta*.png         focal, inverse-frequency, and floor variants
    fig_alpha.png                  pilot: accuracy vs. selection ratio alpha
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", message="Mean of empty slice")

# Reference palette (dataviz skill), light mode. Colors follow the condition,
# never its rank, so every figure shows C1-C5 in the same hue.
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
COLOR = {
    "C1": "#257de0",  # blue
    "C2": "#f47230",  # orange
    "C3": "#00b894",  # aqua
    "C4": "#f2a600",  # yellow
    "C5": "#ee7fac",  # magenta
}
ORDINAL_BLUE = ["#84b9f3", "#257de0", "#0f4a96"]  # steps 250, 450, 650
FAMILY_OF_METHOD = {
    "standard": "C1",
    "lossh": "C2",
    "losshf": "C2",
    "focal": "C3",
    "focal_token": "C3",
    "invfreq": "C4",
    "soft_losshf": "C5",
}
METRICS = ["acc_count", "exact_match_count", "weighted_acc", "bits_per_param", "acc_frac", "flops_total", "wall_s", "ess_frac"]


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def legend(ax, **kw) -> None:
    """Legend outside the plotting area (right side) so it never covers data."""
    kw.setdefault("loc", "upper left")
    kw.setdefault("bbox_to_anchor", (1.01, 1.0))
    leg = ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, **kw)
    return leg


UNDERTRAINED_EXPOSURES = 900


def exposure_caption(df: pd.DataFrame) -> str | None:
    """Caption naming capacity ratios whose facts get too few exposures to train fully.

    Exposures per fact = steps x batch size / number of facts. Ratios below
    UNDERTRAINED_EXPOSURES (about the 1,000 exposures that Allen-Zhu and Li
    report for reaching capacity) are flagged.
    """
    cells = df.groupby("capacity_ratio").agg(steps=("steps", "max"), batch=("batch_size", "max"), n_facts=("n_facts", "max"))
    cells["exposures"] = cells["steps"] * cells["batch"] / cells["n_facts"]
    low = cells[cells["exposures"] < UNDERTRAINED_EXPOSURES]
    if low.empty:
        return None
    steps = sorted(cells["steps"].unique())
    steps_txt = f"{steps[0]:,} steps" if len(steps) == 1 else "the steps shown in summary.csv"
    parts = [f"{e:,.0f} at {r:g}x" for r, e in cells["exposures"].items()]
    per = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    low_names = [f"{r:g}x" for r in low.index]
    names = low_names[0] if len(low_names) == 1 else ", ".join(low_names[:-1]) + " and " + low_names[-1]
    noun = "point is" if len(low_names) == 1 else "points are"
    return (f"Note: the {names} {noun} undertrained. Every run uses {steps_txt}, so each fact gets about {per.replace(' at ', ' exposures at ', 1)} "
            f"(full training needs about 1,000). Steps-scaled reruns at beta 1 are in results/followup_r2 and results/followup_r4.")


def add_caption(fig, text: str | None, y: float = -0.02) -> None:
    if text:
        fig.text(0.01, y, text, ha="left", va="top", fontsize=8.5, color=TEXT_2, wrap=True)


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")


def load_runs(grid_dir: Path) -> list[dict]:
    runs = []
    for d in sorted(p for p in grid_dir.iterdir() if p.is_dir()):
        final_path = d / "final.json"
        if not final_path.exists():
            continue
        final = json.loads(final_path.read_text())
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {"key": d.name, "label": d.name, "primary": True}
        curve = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.strip()]
        runs.append({"dir": d, "final": final, "meta": meta, "cfg": final["config"], "curve": curve})
    return runs


def runs_frame(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        cfg, fin, meta = r["cfg"], r["final"], r["meta"]
        row = {
            "name": r["dir"].name,
            "key": meta["key"],
            "label": meta["label"],
            "primary": meta.get("primary", True),
            "family": FAMILY_OF_METHOD.get(cfg["method"], meta["key"]),
            "method": cfg["method"],
            "alpha": cfg["alpha"],
            "gamma": cfg["gamma"],
            "lam": cfg["lam"],
            "w_min": cfg["w_min"],
            "beta": cfg["beta"],
            "capacity_ratio": meta.get("capacity_ratio"),
            "n_facts": cfg["n_facts"],
            "seed": cfg["seed"],
            "size": cfg["size"],
            "n_params": fin["n_params"],
            "capacity_facts_2bit": fin["capacity_facts_2bit"],
            "steps": cfg["steps"],
            "batch_size": cfg["batch_size"],
        }
        row.update({m: fin.get(m) for m in METRICS})
        row["acc_over_capacity"] = fin["acc_count"] / fin["capacity_facts_2bit"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df["capacity_ratio"].isna().all():
        df["capacity_ratio"] = df["n_facts"] / df["capacity_facts_2bit"]
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    group = ["key", "label", "primary", "family", "method", "alpha", "w_min", "lam", "gamma", "beta", "capacity_ratio", "n_facts"]
    value_cols = METRICS + ["acc_over_capacity"]
    agg = df.groupby(group, dropna=False)[value_cols].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def write_markdown(agg: pd.DataFrame, path: Path) -> None:
    lines = ["# Results summary", "", "Accurate fact count is the expected number of facts answered exactly under stochastic decoding (paper, Definition 3.4). Cells show the mean ± standard deviation across seeds, with the share of the 2 bits/parameter limit in parentheses.", ""]
    for beta in sorted(agg["beta"].unique()):
        sub = agg[agg["beta"] == beta]
        ratios = sorted(sub["capacity_ratio"].unique())
        lines += [f"## Power-law exponent beta = {beta:g}", "", "| Condition | " + " | ".join(f"{r:g}x capacity" for r in ratios) + " |", "| --- |" + " --- |" * len(ratios)]
        for (key, label), g in sub.groupby(["key", "label"], sort=False):
            cells = []
            for r in ratios:
                row = g[g["capacity_ratio"] == r]
                if row.empty:
                    cells.append("-")
                    continue
                row = row.iloc[0]
                sd = row["acc_count_std"]
                sd_txt = f" ± {sd:,.0f}" if not math.isnan(sd) else ""
                cells.append(f"{row['acc_count_mean']:,.0f}{sd_txt} ({row['acc_over_capacity_mean']:.0%})")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Compute and effective batch", "", "| Condition | beta | Ratio | Total FLOPs | Wall s | Effective batch share |", "| --- | --- | --- | --- | --- | --- |"]
    for _, row in agg.sort_values(["beta", "capacity_ratio", "key"]).iterrows():
        lines.append(f"| {row['label']} | {row['beta']:g} | {row['capacity_ratio']:g} | {row['flops_total_mean']:.2e} | {row['wall_s_mean']:,.0f} | {row['ess_frac_mean']:.2f} |")
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")


def fig_weight_curves(out: Path) -> None:
    """Conceptual plot of w(loss) for each loss-based condition."""
    loss = np.linspace(0.01, 30, 600)
    tau = 12.0
    t = 0.1 * tau
    gate = 1 / (1 + np.exp(-(tau - loss) / t))
    curves = [
        ("C1 standard", COLOR["C1"], "--", np.ones_like(loss)),
        ("C2 LossHF (keep probability)", COLOR["C2"], "-", np.where(loss <= tau, loss / tau, 0.0)),
        ("C3 focal, gamma 2", COLOR["C3"], "-", (1 - np.exp(-loss)) ** 2),
        ("C5 soft LossHF", COLOR["C5"], "-", np.minimum(loss / tau, 1) * gate),
        ("C5 soft LossHF, floor 0.1", COLOR["C5"], "--", 0.1 + 0.9 * np.minimum(loss / tau, 1) * gate),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, color, ls, w in curves:
        ax.plot(loss, w, color=color, linestyle=ls, linewidth=1.6, label=label)
    ax.axvline(tau, color=TEXT_2, linestyle=":", linewidth=1)
    ax.text(tau + 0.3, 1.06, "τ (batch α-percentile)", color=TEXT_2, fontsize=9)
    ax.set_ylim(-0.03, 1.15)
    style_axes(ax, "Each condition is a weight on a fact's current loss", "Per-fact loss ℓ (nats, summed over answer digits)", "Weight before normalization")
    ax.text(0.0, -0.22, "C4 (inverse frequency) is not shown: its weight depends on true fact frequency, not loss. τ = 12 nats for illustration.", transform=ax.transAxes, color=TEXT_2, fontsize=8)
    legend(ax)
    save(fig, out / "fig_weight_curves.png")


def line_with_band(ax, x, mean, sd, color, label, ls="-"):
    ax.plot(x, mean, color=color, linestyle=ls, linewidth=1.6, marker="o", markersize=5, label=label)
    if sd is not None and np.isfinite(sd).any():
        sd = np.nan_to_num(sd)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)


def direct_labels(ax, series: list[tuple[float, float, str]]) -> None:
    """Labels at line ends, nudged apart. Only for four or fewer series."""
    if not series or len(series) > 4:
        return
    series = sorted(series, key=lambda s: s[1])
    ylim = ax.get_ylim()
    min_gap = 0.06 * (ylim[1] - ylim[0])
    placed = []
    for x, y, text in series:
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)


def fig_acc_vs_ratio(agg: pd.DataFrame, out: Path, caption: str | None = None) -> None:
    prim = agg[agg["primary"]]
    if prim["capacity_ratio"].nunique() < 2:
        return
    for beta in sorted(prim["beta"].unique()):
        sub = prim[prim["beta"] == beta]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ratios = np.array(sorted(sub["capacity_ratio"].unique()), dtype=float)
        ax.axhline(1.0, color=TEXT_2, linestyle="--", linewidth=1, label="2 bits/param limit")
        ends = []
        top = 0.0
        for key, g in sub.groupby("key", sort=False):
            g = g.sort_values("capacity_ratio")
            color = COLOR.get(g["family"].iloc[0], TEXT_2)
            cap = g["n_facts"] / g["capacity_ratio"]
            y = g["acc_count_mean"] / cap
            top = max(top, float((y + (g["acc_count_std"].fillna(0) / cap)).max()))
            line_with_band(ax, g["capacity_ratio"], y, g["acc_count_std"] / cap, color, g["label"].iloc[0])
            ends.append((g["capacity_ratio"].iloc[-1], y.iloc[-1], g["label"].iloc[0]))
        ax.set_xscale("log", base=2)
        ax.set_xticks(ratios, [f"{r:g}x" for r in ratios])
        ax.set_ylim(0, max(1.25, 1.1 * top))
        style_axes(ax, f"Accurate facts as data exceeds capacity (beta = {beta:g})", "Facts in training data, as a multiple of the 2 bits/param limit", "Accurate facts / limit")
        legend(ax)
        add_caption(fig, caption)
        save(fig, out / f"fig_acc_vs_ratio_beta{beta:g}.png")


def fig_exposure(runs: list[dict], out: Path) -> None:
    by_cell = defaultdict(lambda: defaultdict(list))
    labels = {}
    for r in runs:
        if not r["meta"].get("primary", True):
            continue
        cfg = r["cfg"]
        ratio = r["meta"].get("capacity_ratio") or cfg["n_facts"] / r["final"]["capacity_facts_2bit"]
        by_cell[(cfg["beta"], ratio)][r["meta"]["key"]].append(r["final"]["acc_by_exposure"])
        labels[r["meta"]["key"]] = (r["meta"]["label"], FAMILY_OF_METHOD.get(cfg["method"], r["meta"]["key"]))
    for (beta, ratio), per_key in by_cell.items():
        if beta == 0:
            continue
        keys = list(per_key)
        buckets = per_key[keys[0]][0]
        names = [f"<{b['exposures'][1]:g}" if b["exposures"][0] == 0 else (f"{b['exposures'][0]:g}+" if b["exposures"][1] is None else f"{b['exposures'][0]:g}–{b['exposures'][1]:g}") for b in buckets]
        counts = [b["n_facts"] for b in buckets]
        width = 0.8 / len(keys)
        x = np.arange(len(buckets))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, key in enumerate(keys):
            vals = np.array([[b["acc"] if b["acc"] is not None else np.nan for b in seed] for seed in per_key[key]])
            label, fam = labels[key]
            ax.bar(x + (i - (len(keys) - 1) / 2) * width, np.nanmean(vals, axis=0), width=width, color=COLOR.get(fam, TEXT_2), edgecolor="white", linewidth=1, label=label)
        ax.set_xticks(x, [f"{n}\n({c:,} facts)" for n, c in zip(names, counts)])
        ax.set_ylim(0, 1.05)
        style_axes(ax, f"Which facts each condition learns (beta = {beta:g}, {ratio:g}x capacity)", "Expected times the fact appears in a standard run", "Share answered correctly")
        legend(ax)
        save(fig, out / f"fig_exposure_beta{beta:g}_r{ratio:g}.png")


def fig_flops(runs: list[dict], out: Path) -> None:
    cells = defaultdict(lambda: defaultdict(list))
    labels = {}
    for r in runs:
        if not r["meta"].get("primary", True):
            continue
        cfg = r["cfg"]
        ratio = r["meta"].get("capacity_ratio") or cfg["n_facts"] / r["final"]["capacity_facts_2bit"]
        cells[(cfg["beta"], ratio)][r["meta"]["key"]].append(r["curve"])
        labels[r["meta"]["key"]] = (r["meta"]["label"], FAMILY_OF_METHOD.get(cfg["method"], r["meta"]["key"]))
    for (beta, ratio), per_key in cells.items():
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for key, curves in per_key.items():
            n = min(len(c) for c in curves)
            flops = np.mean([[p["flops_total"] for p in c[:n]] for c in curves], axis=0)
            acc = np.mean([[p["acc_count"] for p in c[:n]] for c in curves], axis=0)
            label, fam = labels[key]
            ax.plot(flops, acc, color=COLOR.get(fam, TEXT_2), linewidth=1.6, marker="o", markersize=4, label=label)
        ax.set_xscale("log")
        style_axes(ax, f"Accurate facts vs. training compute (beta = {beta:g}, {ratio:g}x capacity)", "Total FLOPs, including LossHF's extra selection passes", "Accurate facts")
        legend(ax)
        save(fig, out / f"fig_flops_beta{beta:g}_r{ratio:g}.png")


def fig_variants(agg: pd.DataFrame, out: Path, caption: str | None = None) -> None:
    if agg["capacity_ratio"].nunique() < 2 or agg["primary"].all():
        return
    for beta in sorted(agg["beta"].unique()):
        sub = agg[agg["beta"] == beta]
        families = [f for f in ("C3", "C4", "C5") if (sub["family"] == f).sum() and sub[sub["family"] == f]["key"].nunique() > 1]
        if not families:
            continue
        fig, axes = plt.subplots(1, len(families), figsize=(4.2 * len(families), 4), sharey=True, squeeze=False)
        base = sub[sub["key"] == "C1"].sort_values("capacity_ratio")
        for ax, fam in zip(axes[0], families):
            if not base.empty:
                cap = base["n_facts"] / base["capacity_ratio"]
                ax.plot(base["capacity_ratio"], base["acc_count_mean"] / cap, color=TEXT_2, linestyle="--", linewidth=1, label="C1 standard")
            ends = []
            for i, (key, g) in enumerate(sub[sub["family"] == fam].groupby("key", sort=False)):
                g = g.sort_values("capacity_ratio")
                cap = g["n_facts"] / g["capacity_ratio"]
                color = ORDINAL_BLUE[min(i, len(ORDINAL_BLUE) - 1)]
                line_with_band(ax, g["capacity_ratio"], g["acc_count_mean"] / cap, g["acc_count_std"] / cap, color, g["label"].iloc[0])
                ends.append((g["capacity_ratio"].iloc[-1], (g["acc_count_mean"] / cap).iloc[-1], g["label"].iloc[0]))
            ax.set_xscale("log", base=2)
            ratios = sorted(sub["capacity_ratio"].unique())
            ax.set_xticks(ratios, [f"{r:g}x" for r in ratios])
            style_axes(ax, f"{fam} variants", "Facts / limit", "Accurate facts / limit")
            legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        fig.suptitle(f"Variant sweeps (beta = {beta:g})", color=TEXT, fontsize=12, x=0.01, ha="left")
        fig.tight_layout()
        add_caption(fig, caption, y=-0.06)
        save(fig, out / f"fig_variants_beta{beta:g}.png")


def fig_alpha(agg: pd.DataFrame, out: Path) -> None:
    sel = agg[agg["method"].isin(["losshf", "lossh", "soft_losshf"])]
    if sel["alpha"].nunique() < 2:
        return
    for (beta, ratio), cell in agg.groupby(["beta", "capacity_ratio"]):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        base = cell[cell["method"] == "standard"]
        if not base.empty:
            ax.axhline(base["acc_count_mean"].iloc[0], color=COLOR["C1"], linestyle="--", linewidth=1.2, label="C1 standard")
        for method, fam_label in (("losshf", "C2 LossHF"), ("lossh", "C2 LossH"), ("soft_losshf", "C5 soft LossHF")):
            g = cell[cell["method"] == method].sort_values("alpha")
            if g.empty:
                continue
            color = COLOR[FAMILY_OF_METHOD[method]]
            ax.plot(g["alpha"], g["acc_count_mean"], color=color, linewidth=1.6, marker="o", markersize=5, label=fam_label)
        style_axes(ax, f"Selection ratio pilot (beta = {beta:g}, {ratio:g}x capacity)", "Selection ratio α (share of each batch kept)", "Accurate facts")
        legend(ax)
        save(fig, out / ("fig_alpha.png" if agg.groupby(["beta", "capacity_ratio"]).ngroups == 1 else f"fig_alpha_beta{beta:g}_r{ratio:g}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid_dir", type=Path, help="Folder of runs, for example runs/main.")
    parser.add_argument("--out", type=Path, default=None, help="Output folder. Default: results/<grid name>.")
    args = parser.parse_args()

    runs = load_runs(args.grid_dir)
    if not runs:
        sys.exit(f"No finished runs (final.json) found in {args.grid_dir}.")
    out = args.out or REPO / "results" / args.grid_dir.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"Analyzing {len(runs)} runs from {args.grid_dir}")

    df = runs_frame(runs)
    df.to_csv(out / "summary.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(out / "summary_agg.csv", index=False)
    write_markdown(agg, out / "summary.md")

    fig_weight_curves(out)
    caption = exposure_caption(df)
    fig_acc_vs_ratio(agg, out, caption)
    fig_exposure(runs, out)
    fig_flops(runs, out)
    fig_variants(agg, out, caption)
    fig_alpha(agg, out)


if __name__ == "__main__":
    main()

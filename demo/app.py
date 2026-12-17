"""Interactive demo: pruning vs. reweighting for fact memorization.

Tabs:
  1. Weight explorer   how each condition weights facts, with sliders
  2. Ask the models    query trained models on head, middle, and tail facts
  3. Results           figures and tables from the experiment grid

Run locally from the repository root:
    pip install -e ".[demo]"
    python demo/app.py

The app looks for exported models in demo/models/ (see scripts/export_demo.py)
and for figures in results/main/. Tabs 2 and 3 show a note if those are missing.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
for candidate in (HERE.parent / "src", HERE):
    if (candidate / "cramless").exists():
        sys.path.insert(0, str(candidate))
        break

from cramless.data import Phonebook  # noqa: E402
from cramless.model import GPT, GPTConfig  # noqa: E402

MODELS_DIR = HERE / "models"
# results/<grid>/ holds figures from scripts/analyze.py. On a Space, build_space.sh
# copies them to demo-local results/; in the repository they are one level up.
RESULTS_ROOT = next((p for p in (HERE / "results", HERE.parent / "results") if (p / "main").exists()), HERE / "results")

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"C1": "#257de0", "C2": "#f47230", "C3": "#00b894", "C4": "#f2a600", "C5": "#ee7fac"}
NAMES = {
    "C1": "C1 standard",
    "C2": "C2 LossHF (paper)",
    "C3": "C3 focal",
    "C4": "C4 inverse frequency",
    "C5": "C5 soft LossHF",
}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Tab 1 ----
# The weight rules mirror cramless.methods.fact_weights and LossSelector.

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def weights(loss, probs, alpha, gamma, lam, w_min, t_rel):
    """Returns {condition: weight per fact}. tau is the alpha-percentile of loss
    over *samples*, so the quantile is weighted by sampling probability."""
    order = np.argsort(loss)
    cdf = np.cumsum(probs[order])
    tau = max(loss[order][np.searchsorted(cdf, alpha, side="left").clip(max=len(loss) - 1)], 1e-6)
    shape = np.minimum(loss / tau, 1.0)
    gate = sigmoid((tau - loss) / (t_rel * tau))
    return tau, {
        "C1": np.ones_like(loss),
        "C2": np.where(loss <= tau, shape, 0.0),
        "C3": (-np.expm1(-loss)) ** gamma,
        "C4": probs ** (-lam),
        "C5": w_min + (1 - w_min) * shape * gate,
    }


def explore(beta, alpha, gamma, lam, w_min, t_rel):
    n, digits = 10_000, 10
    b_nats = digits * math.log(10)
    ranks = np.arange(1, n + 1, dtype=float)
    probs = ranks ** (-beta)
    probs /= probs.sum()
    exposures = probs * 10 * n
    # Illustrative loss model: a fact seen more often has lower loss.
    loss = b_nats * np.exp(-exposures / 50.0) + 0.05
    tau, w = weights(loss, probs, alpha, gamma, lam, w_min, t_rel)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    # Weight curves use the tau from the simulated batch. C4 is not a function
    # of loss, so it appears only in the right panel.
    grid = np.geomspace(0.01, b_nats * 1.15, 400)
    shape = np.minimum(grid / tau, 1.0)
    gate = sigmoid((tau - grid) / (t_rel * tau))
    curves = {
        "C1": np.ones_like(grid),
        "C2": np.where(grid <= tau, shape, 0.0),
        "C3": (-np.expm1(-grid)) ** gamma,
        "C5": w_min + (1 - w_min) * shape * gate,
    }
    for key, y in curves.items():
        ax1.plot(grid, y, color=COLOR[key], linewidth=1.8, label=NAMES[key])
    ax1.axvline(tau, color=TEXT_2, linestyle=":", linewidth=1)
    ax1.text(tau, 1.07, " τ", color=TEXT_2, fontsize=9)
    ax1.set_xscale("log")
    ax1.set_ylim(-0.03, 1.15)
    style(ax1, "Weight each condition gives a fact", "Per-fact loss (nats, log scale)", "Weight")
    ax1.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    for key in ("C1", "C2", "C3", "C4", "C5"):
        share = probs * w[key]
        share = np.cumsum(share) / share.sum()
        ax2.plot(ranks, share, color=COLOR[key], linewidth=1.8, label=NAMES[key])
    ax2.set_xscale("log")
    ax2.set_ylim(0, 1.02)
    style(ax2, "Where the training signal goes (illustrative simulation)", "Fact rank (1 = most frequent)", "Cumulative share of gradient weight")
    ax2.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    fig.tight_layout()

    head_cut = (loss <= tau).mean()
    note = (
        f"τ = {tau:.1f} nats. Under C2 (LossHF), {head_cut:.0%} of distinct facts are below τ and can be kept; "
        "the rest get zero weight. C3 and C4 move weight toward rare, high-loss facts, which is the opposite direction. "
        "With a skewed distribution, most samples are frequent facts, so τ sits low unless α is large; "
        "the paper used α ≈ 0.93 for β = 1 (Figure 3). "
        "The right panel is a simulation with a made-up loss model, not experiment data."
    )
    return fig, note


# ---------------------------------------------------------------- Tab 2 ----

def list_cells():
    if not MODELS_DIR.exists():
        return []
    return sorted(p.name for p in MODELS_DIR.iterdir() if (p / "phonebook.json").exists())


_cache: dict = {}


def load_cell(cell):
    if cell in _cache:
        return _cache[cell]
    d = MODELS_DIR / cell
    spec = json.loads((d / "phonebook.json").read_text())
    pb = Phonebook(spec["n_facts"], spec["n_digits"], spec["beta"], spec["seed"], "cpu")
    models = {}
    for path in sorted(d.glob("*.pt")):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        m = GPT(GPTConfig(**ckpt["gpt"]))
        m.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        m.eval()
        models[path.stem] = m
    _cache[cell] = (pb, models, spec)
    return _cache[cell]


@torch.no_grad()
def greedy(model, pb, i):
    seq = pb.tokens[i : i + 1, : pb.answer_start].clone()
    preds, p_pred, p_true = [], [], []
    for j in range(pb.n_digits):
        probs = torch.softmax(model(seq, seq.shape[1] - 1)[0, -1], dim=-1)
        k = int(probs.argmax())
        preds.append(k)
        p_pred.append(float(probs[k]))
        p_true.append(float(probs[pb.tokens[i, pb.answer_start + j]]))
        seq = torch.cat([seq, torch.tensor([[k]])], dim=1)
    full = pb.tokens[i : i + 1, :-1]
    logp = torch.log_softmax(model(full, pb.answer_start - 1)[0], dim=-1)
    target = pb.tokens[i, pb.answer_start :]
    p_exact = float(logp.gather(-1, target.unsqueeze(-1)).sum().exp())
    return "".join(str(d) for d in preds), p_pred, p_exact


def pick_fact(cell, bucket, name_text, seed_value):
    if not cell:
        return "No exported models found. Run scripts/export_demo.py first.", None
    pb, models, spec = load_cell(cell)
    rng = np.random.default_rng(int(seed_value))
    if name_text.strip():
        name = name_text.strip().lower()
        names = ["".join(chr(97 + t - 10) for t in row) for row in pb.tokens[:, 1:7].tolist()]
        if name not in names:
            return f"No fact named '{name}' in this phonebook. Pick a bucket instead.", None
        i = names.index(name)
    else:
        n = pb.n_facts
        lo, hi = {"Head (top 1% by frequency)": (0, max(1, n // 100)), "Middle": (n // 10, n // 3), "Tail (rarest 30%)": (int(0.7 * n), n)}[bucket]
        i = int(rng.integers(lo, hi))
    name, number = pb.decode(i)
    expected = float(pb.probs[i]) * spec.get("samples_trained", 0)
    rows = []
    for key in sorted(models):
        pred, p_pred, p_exact = greedy(models[key], pb, i)
        marks = "".join(c if c == t else "·" for c, t in zip(pred, number))
        rows.append([NAMES.get(key, key), pred, marks, "yes" if pred == number else "no", f"{p_exact:.3f}"])
    header = (
        f"**Fact rank {i + 1:,} of {pb.n_facts:,}:** name `{name}`, true number `{number}`. "
        f"Expected appearances in a standard run: {expected:,.1f}."
    )
    return header, rows


# ---------------------------------------------------------------- Tab 3 ----

# Key figures, in the order the report presents them: (grid, file, heading, caption).
KEY_FIGURES = [
    ("main", "fig_acc_vs_ratio_beta1.png", "Accurate facts by capacity ratio (β = 1)",
     "Accurate facts as a share of the 2 bits/parameter limit. LossHF leads at 1× and 2× capacity; "
     "soft LossHF leads at 4×. The 2× and 4× points used 6,000 steps and are undertrained; "
     "the next figure shows full training."),
    ("followup_r2", "fig_flops_beta1_r2.png", "Full training at 2× capacity: accuracy against compute",
     "With 12,000 steps, LossHF ends with 2.1× as many accurate facts as standard training, "
     "but uses 13× the FLOPs. At standard training's compute budget, LossHF has memorized only about 1,700 facts."),
    ("main", "fig_exposure_beta1_r2.png", "Which facts each condition learns (β = 1, 2× capacity)",
     "Share of facts answered correctly, grouped by how often each fact appeared in training. "
     "LossHF learns more mid-frequency facts and gives up some frequent ones."),
    ("pilot_alpha", "fig_alpha.png", "Choosing the selection ratio α",
     "Pilot at β = 1 and 2× capacity. LossHF peaks at α = 0.9 and soft LossHF at α = 0.8; "
     "every later run used these values."),
    ("main", "fig_variants_beta1.png", "Variant sweeps (β = 1)",
     "Token-level focal loss does worse than fact-level focal loss, inverse frequency with λ = 0.5 still collapses, "
     "and a floor weight makes soft LossHF behave like standard training."),
    ("main", "fig_weight_curves.png", "How each condition weights a fact",
     "Weight as a function of a fact's loss, for a fixed threshold τ. This plot is conceptual, not experiment data."),
]

BETA_HALF_FIGURES = [
    ("main", "fig_acc_vs_ratio_beta0.5.png", "Accurate facts by capacity ratio (β = 0.5)",
     "With a milder power law, no condition reliably beats standard training, and LossHF does worse in every cell."),
    ("main", "fig_variants_beta0.5.png", "Variant sweeps (β = 0.5)", ""),
]

# Per-cell figures: label -> (grid, beta, ratio).
CELLS = {
    "β = 1, 1× capacity, 6,000 steps": ("main", "1", "1"),
    "β = 1, 2× capacity, 6,000 steps": ("main", "1", "2"),
    "β = 1, 4× capacity, 6,000 steps": ("main", "1", "4"),
    "β = 1, 2× capacity, 12,000 steps (full training)": ("followup_r2", "1", "2"),
    "β = 1, 4× capacity, 24,000 steps (full training)": ("followup_r4", "1", "4"),
    "β = 0.5, 1× capacity, 6,000 steps": ("main", "0.5", "1"),
    "β = 0.5, 2× capacity, 6,000 steps": ("main", "0.5", "2"),
    "β = 0.5, 4× capacity, 6,000 steps": ("main", "0.5", "4"),
}


def fig_path(grid, name):
    p = RESULTS_ROOT / grid / name
    return str(p) if p.exists() else None


def cell_figures(label):
    grid, beta, ratio = CELLS[label]
    return (fig_path(grid, f"fig_exposure_beta{beta}_r{ratio}.png"),
            fig_path(grid, f"fig_flops_beta{beta}_r{ratio}.png"))


def show_figures(figures):
    for grid, name, heading, caption in figures:
        path = fig_path(grid, name)
        if path is None:
            continue
        gr.Markdown(f"### {heading}" + (f"\n\n{caption}" if caption else ""))
        gr.Image(value=path, show_label=False, interactive=False, container=False, alt_text=caption or heading)


# ---------------------------------------------------------------- UI -------

INTRO = """
# Cram less, or weigh less?

Ye, Feldman, and Talwar (2026) show that a small language model memorizes **more**
facts when it trains on **less** data: drop facts it can't fit, and stop
repeating facts it already knows. This project asks whether you can get the same
gain by keeping every fact and changing the loss weights instead.
"""

with gr.Blocks(title="Cram less, or weigh less?") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("1. Weight explorer"):
        gr.Markdown("Move the sliders to see how each condition spreads its training signal across frequent and rare facts.")
        with gr.Row():
            beta = gr.Slider(0.0, 1.5, value=1.0, step=0.1, label="Power-law exponent β (skew of fact frequencies)")
            alpha = gr.Slider(0.05, 1.0, value=0.9, step=0.05, label="Selection ratio α (C2, C5)")
            gamma = gr.Slider(0.5, 4.0, value=2.0, step=0.5, label="Focal γ (C3)")
        with gr.Row():
            lam = gr.Slider(0.0, 1.0, value=1.0, step=0.1, label="Inverse-frequency exponent λ (C4)")
            w_min = gr.Slider(0.0, 0.5, value=0.0, step=0.05, label="Floor weight (C5)")
            t_rel = gr.Slider(0.02, 0.5, value=0.1, step=0.02, label="Softness T / τ (C5)")
        plot = gr.Plot()
        note = gr.Markdown()
        inputs = [beta, alpha, gamma, lam, w_min, t_rel]
        for c in inputs:
            c.change(explore, inputs, [plot, note])
        demo.load(explore, inputs, [plot, note])

    with gr.Tab("2. Ask the models"):
        gr.Markdown("Pick a fact and see what each trained model answers. Dots mark wrong digits.")
        cells = list_cells()
        with gr.Row():
            cell = gr.Dropdown(cells, value=cells[0] if cells else None, label="Experiment cell")
            bucket = gr.Radio(["Head (top 1% by frequency)", "Middle", "Tail (rarest 30%)"], value="Head (top 1% by frequency)", label="Fact bucket")
            name_box = gr.Textbox(label="Or type a 6-letter name", placeholder="optional")
            seed_box = gr.Number(value=0, precision=0, label="Random pick")
        go = gr.Button("Ask")
        header = gr.Markdown()
        table = gr.Dataframe(headers=["Condition", "Greedy answer", "Correct digits", "Exact?", "P(exact answer)"], interactive=False)
        go.click(pick_fact, [cell, bucket, name_box, seed_box], [header, table])

    with gr.Tab("3. Results"):
        if not (RESULTS_ROOT / "main").exists():
            gr.Markdown("No results found yet. Run the grid and scripts/analyze.py.")
        else:
            gr.Markdown("Key figures from the experiments, in the order the report discusses them. "
                        "Values are means over seeds 0 and 1.")
            show_figures(KEY_FIGURES)
            gr.Markdown("## Look at one experiment cell\n\nPick a cell to see which facts each condition learns "
                        "and how accuracy grows with compute.")
            labels = list(CELLS)
            cell_pick = gr.Dropdown(labels, value=labels[3], label="Experiment cell")
            first = cell_figures(labels[3])
            exposure_img = gr.Image(value=first[0], label="Accuracy by how often a fact appears", interactive=False)
            flops_img = gr.Image(value=first[1], label="Accurate facts against total FLOPs", interactive=False)
            cell_pick.change(cell_figures, cell_pick, [exposure_img, flops_img])
            with gr.Accordion("Results at β = 0.5", open=False):
                show_figures(BETA_HALF_FIGURES)
            summary = RESULTS_ROOT / "main" / "summary.md"
            if summary.exists():
                with gr.Accordion("Summary table for the main grid", open=False):
                    gr.Markdown(summary.read_text())

if __name__ == "__main__":
    demo.launch()

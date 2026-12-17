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
RESULTS_DIR = next((p for p in (HERE / "results", HERE.parent / "results" / "main") if p.exists()), HERE / "results")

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

def results_files():
    if not RESULTS_DIR.exists():
        return [], "No results found yet. Run the grid and scripts/analyze.py."
    figs = sorted(RESULTS_DIR.glob("fig_*.png"))
    md = (RESULTS_DIR / "summary.md").read_text() if (RESULTS_DIR / "summary.md").exists() else ""
    return [(str(f), f.stem.replace("fig_", "").replace("_", " ")) for f in figs], md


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
        files, md = results_files()
        gr.Gallery(value=files, columns=2, height="auto", label="Figures")
        gr.Markdown(md or "No summary table yet.")

if __name__ == "__main__":
    demo.launch()

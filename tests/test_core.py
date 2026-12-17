"""Fast CPU checks for data, model, weighting rules, selection, and training.

Run with:  python -m pytest -q tests
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cramless.config import METHODS, RunConfig  # noqa: E402
from cramless.data import BOS_ID, SEP_ID, Phonebook, capacity_facts  # noqa: E402
from cramless.methods import LossSelector, answer_token_losses, fact_weights  # noqa: E402
from cramless.model import GPT, GPTConfig  # noqa: E402
from cramless.train import train  # noqa: E402


def test_phonebook_layout_and_uniqueness():
    pb = Phonebook(5000, n_digits=10, beta=1.0, seed=3)
    assert pb.tokens.shape == (5000, 18)
    assert (pb.tokens[:, 0] == BOS_ID).all() and (pb.tokens[:, 7] == SEP_ID).all()
    names = pb.tokens[:, 1:7]
    assert ((names >= 10) & (names <= 35)).all()
    assert ((pb.tokens[:, 8:] >= 0) & (pb.tokens[:, 8:] <= 9)).all()
    assert torch.unique(names, dim=0).shape[0] == 5000
    assert math.isclose(pb.probs.sum().item(), 1.0, rel_tol=1e-5)
    name, number = pb.decode(0)
    assert len(name) == 6 and len(number) == 10


def test_phonebook_is_deterministic_per_seed():
    a, b = Phonebook(1000, seed=7), Phonebook(1000, seed=7)
    assert torch.equal(a.tokens, b.tokens)
    assert not torch.equal(a.tokens, Phonebook(1000, seed=8).tokens)


def test_zipf_sampling_matches_probabilities():
    pb = Phonebook(1000, beta=1.0, seed=0)
    idx = pb.sample(200_000)
    freq = torch.bincount(idx, minlength=1000).float() / idx.numel()
    assert abs(freq[0].item() - pb.probs[0].item()) < 0.01
    assert freq[:10].sum() > freq[500:].sum()
    flat = Phonebook(1000, beta=0.0, seed=0)
    f2 = torch.bincount(flat.sample(200_000), minlength=1000).float() / 200_000
    assert f2.max() < 3.0 / 1000


def test_capacity_formula_matches_paper_example():
    # Paper, Figure 2: 2 bits/param * 110M / (22 * log2(10)) = 3.01M facts.
    assert abs(capacity_facts(110_000_000, 22) - 3.01e6) / 3.01e6 < 0.01


def test_model_logit_slice_and_initial_loss():
    model = GPT(GPTConfig.from_size("xxs"))
    pb = Phonebook(64, seed=0)
    logits = model(pb.tokens[:, :-1], pb.answer_start - 1)
    assert logits.shape == (64, 10, 38)
    tl = answer_token_losses(model, pb.tokens, pb.answer_start)
    assert tl.shape == (64, 10)
    assert abs(tl.mean().item() - math.log(38)) < 0.5


def _cfg(**kw) -> RunConfig:
    return RunConfig(**{"n_facts": 100, **kw})


def test_weight_rules():
    pb = Phonebook(100, beta=1.0, seed=0)
    loss = torch.linspace(0.1, 20.0, 100)
    idx = torch.arange(100)
    ones = fact_weights(_cfg(method="standard"), loss, idx, pb)
    assert torch.equal(ones, torch.ones(100))
    focal = fact_weights(_cfg(method="focal", gamma=2.0), loss, idx, pb)
    assert (focal.diff() >= 0).all(), "focal weight must rise with loss"
    inv = fact_weights(_cfg(method="invfreq", lam=1.0), loss, idx, pb)
    assert inv[-1] > inv[0], "rarer facts must get larger inverse-frequency weight"
    soft = fact_weights(_cfg(method="soft_losshf", alpha=0.5, w_min=0.1, t_rel=0.01), loss, idx, pb)
    assert soft.min() >= 0.1 - 1e-6, "floor must hold"
    tau = torch.quantile(loss, 0.5)
    assert soft[loss > tau * 1.2].max() < 0.11, "facts well above tau sit at the floor"
    hard = fact_weights(_cfg(method="soft_losshf", alpha=0.5, w_min=0.0, t_rel=1e-4), loss, idx, pb)
    below = loss < tau * 0.95
    assert torch.allclose(hard[below], (loss[below] / tau), atol=1e-3), "small T recovers LossHF's l/tau"


def test_lossh_selector_keeps_low_loss_facts():
    torch.manual_seed(0)
    cfg = _cfg(method="lossh", alpha=0.3, batch_size=256, n_facts=2000)
    pb = Phonebook(cfg.n_facts, seed=0)
    model = GPT(GPTConfig.from_size("xxs"))
    sel = LossSelector(cfg, pb)
    idx, n_cand = sel.select(model, lambda: torch.autocast("cpu", enabled=False))
    assert idx.shape == (256,)
    assert n_cand >= 256 / 0.3 * 0.8
    all_loss = answer_token_losses(model, pb.tokens, pb.answer_start).sum(1)
    assert all_loss[idx].mean() < all_loss.mean(), "selected facts should have below-average loss"


def test_every_method_trains_and_writes_outputs(tmp_path):
    for method in METHODS:
        out = tmp_path / method
        cfg = RunConfig(
            method=method, size="xxs", n_facts=300, beta=1.0, steps=12, batch_size=64,
            eval_every=6, device="cpu", out_dir=str(out), quiet=True, alpha=0.5,
        )
        final = train(cfg)
        assert (out / "final.json").exists() and (out / "per_fact.npz").exists() and (out / "model.pt").exists()
        lines = (out / "metrics.jsonl").read_text().splitlines()
        assert len(lines) == 2
        assert 0.0 <= final["acc_count"] <= 300
        assert final["flops_train"] > 0
        assert (final["flops_select"] > 0) == (method in ("lossh", "losshf"))
        json.loads((out / "config.json").read_text())


def test_standard_training_memorizes_small_phonebook(tmp_path):
    cfg = RunConfig(
        method="standard", size="xxs", n_facts=200, beta=0.0, steps=1000, batch_size=128,
        lr=3e-3, eval_every=600, device="cpu", quiet=True, save_model=False,
    )
    final = train(cfg)
    assert final["exact_match_count"] >= 20, f"model failed to memorize: {final['exact_match_count']}"


def test_grid_expansion_sets_fact_counts_from_capacity_ratio():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_grid  # noqa: E402

    grid = {
        "name": "t",
        "base": {"size": "xxs", "n_digits": 10, "steps": 5},
        "axes": {"beta": [0.5, 1.0], "capacity_ratio": [1, 2], "seed": [0, 1]},
        "conditions": [{"key": "C1", "method": "standard"}, {"key": "C2", "method": "losshf", "alpha": 0.7}],
    }
    runs = run_grid.expand(grid, {"steps": 7}, None)
    assert len(runs) == 16
    assert [r["cfg"]["seed"] for r in runs[:8]] == [0] * 8, "seed 0 runs come first"
    cap = capacity_facts(GPT(GPTConfig.from_size("xxs")).n_params(), 10)
    r2 = next(r for r in runs if r["meta"]["capacity_ratio"] == 2)
    assert r2["cfg"]["n_facts"] == round(2 * cap)
    assert all(r["cfg"]["steps"] == 7 for r in runs)
    assert next(r for r in runs if r["meta"]["key"] == "C2")["cfg"]["alpha"] == 0.7
    assert len(run_grid.expand(grid, {}, {"C2"})) == 8

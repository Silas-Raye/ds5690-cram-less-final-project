"""Fact-accuracy metrics from Definition 3.4 and Corollary A.7 of the paper."""

from __future__ import annotations

import math

import torch

from .data import Phonebook, bits_per_fact
from .methods import answer_token_losses

EXPOSURE_BUCKETS = [(0, 1), (1, 10), (10, 100), (100, 1000), (1000, float("inf"))]


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    pb: Phonebook,
    n_params: int,
    samples_seen: int,
    autocast,
    chunk: int = 16_384,
) -> tuple[dict, dict]:
    """Scores every fact in the phonebook.

    Returns (metrics, per_fact). ``metrics`` holds scalars. ``per_fact`` holds
    tensors on the CPU: ``p_correct`` (probability of the exact answer under
    stochastic decoding) and ``greedy_correct`` (greedy decoding is exact).
    """
    was_training = model.training
    model.eval()
    p_correct = torch.empty(pb.n_facts, dtype=torch.float32, device=pb.device)
    greedy = torch.empty(pb.n_facts, dtype=torch.bool, device=pb.device)
    total_loss = torch.zeros((), dtype=torch.float64, device=pb.device)
    for start in range(0, pb.n_facts, chunk):
        tokens = pb.tokens[start : start + chunk]
        with autocast():
            logits = model(tokens[:, :-1], pb.answer_start - 1).float()
        targets = tokens[:, pb.answer_start :]
        logp = torch.log_softmax(logits, dim=-1)
        tok_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        fact_logp = tok_logp.sum(dim=1)
        p_correct[start : start + chunk] = fact_logp.exp()
        # Greedy decoding reproduces the answer exactly when the argmax is
        # correct at every position given the correct prefix.
        greedy[start : start + chunk] = (logits.argmax(-1) == targets).all(dim=1)
        total_loss += (-fact_logp).double().sum()
    if was_training:
        model.train()

    b_nats = pb.n_digits * math.log(10)
    mem_nats = pb.n_facts * b_nats - total_loss.item()
    mem_bits = max(0.0, mem_nats / math.log(2))
    probs = pb.probs
    exposures = probs * float(samples_seen)

    metrics = {
        "acc_count": p_correct.sum().item(),
        "exact_match_count": int(greedy.sum().item()),
        "acc_frac": p_correct.mean().item(),
        "weighted_acc": (probs * p_correct).sum().item(),
        "mem_bits_lb": mem_bits,
        "bits_per_param": mem_bits / n_params,
        "capacity_limit_facts_2bit": 2.0 * n_params / bits_per_fact(pb.n_digits),
    }
    deciles = torch.tensor_split(p_correct, 10)
    metrics["acc_by_rank_decile"] = [d.mean().item() for d in deciles]
    buckets = []
    for lo, hi in EXPOSURE_BUCKETS:
        mask = (exposures >= lo) & (exposures < hi)
        n = int(mask.sum().item())
        buckets.append(
            {
                "exposures": [lo, None if math.isinf(hi) else hi],
                "n_facts": n,
                "acc": (p_correct[mask].mean().item() if n else None),
            }
        )
    metrics["acc_by_exposure"] = buckets
    per_fact = {"p_correct": p_correct.cpu(), "greedy_correct": greedy.cpu()}
    return metrics, per_fact

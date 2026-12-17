"""Per-fact losses, per-fact weights, and the paper's loss-based selection.

Every condition maps each fact's current summed answer loss (in nats) to a
weight. Sampling methods (LossH, LossHF) select a batch with Algorithm 1 of
Ye, Feldman, and Talwar (2026); weighting methods keep the natural batch and
scale each fact's loss.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

from .config import RunConfig
from .data import Phonebook


def answer_token_losses(forward: Callable, tokens: torch.Tensor, answer_start: int) -> torch.Tensor:
    """Cross-entropy for each answer token, shape [batch, n_digits], in float32.

    ``forward`` maps (input ids, start position) to logits. The input drops the
    final token, and logits start at the position that predicts the first digit.
    """
    logits = forward(tokens[:, :-1], answer_start - 1)
    targets = tokens[:, answer_start:]
    loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    )
    return loss.view(targets.shape)


def fact_weights(
    cfg: RunConfig,
    fact_loss: torch.Tensor,
    fact_idx: torch.Tensor,
    phonebook: Phonebook,
) -> torch.Tensor:
    """Returns one non-negative, detached weight per fact for weighting methods."""
    loss = fact_loss.detach()
    if cfg.method in ("standard", "lossh", "losshf", "focal_token"):
        return torch.ones_like(loss)
    if cfg.method == "focal":
        # p_fact = exp(-summed loss) is the probability of the full answer.
        return (-torch.expm1(-loss)).clamp_min(0.0).pow(cfg.gamma)
    if cfg.method == "invfreq":
        return phonebook.probs[fact_idx].pow(-cfg.lam)
    if cfg.method == "soft_losshf":
        tau = torch.quantile(loss, cfg.alpha).clamp_min(1e-6)
        gate = torch.sigmoid((tau - loss) / (cfg.t_rel * tau))
        shape = (loss / tau).clamp(max=1.0) if cfg.soft_flatten else torch.ones_like(loss)
        return cfg.w_min + (1.0 - cfg.w_min) * shape * gate
    raise ValueError(f"No weight rule for method '{cfg.method}'.")


def weighted_loss(
    cfg: RunConfig,
    token_loss: torch.Tensor,
    fact_idx: torch.Tensor,
    phonebook: Phonebook,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the training loss and the per-fact weights used.

    Weights are normalized by their sum, so only relative weights matter and
    the gradient scale stays comparable to standard training.
    """
    if cfg.method == "focal_token":
        w_tok = (-torch.expm1(-token_loss.detach())).clamp_min(0.0).pow(cfg.gamma)
        loss = (w_tok * token_loss).sum() / w_tok.sum().clamp_min(1e-12)
        return loss, w_tok.mean(dim=1)
    fact_loss = token_loss.sum(dim=1)
    w = fact_weights(cfg, fact_loss, fact_idx, phonebook)
    loss = (w * token_loss.mean(dim=1)).sum() / w.sum().clamp_min(1e-12)
    return loss, w


def effective_sample_size(w: torch.Tensor) -> float:
    """Kish effective sample size, (sum w)^2 / sum w^2."""
    w = w.double()
    denom = (w * w).sum().item()
    return (w.sum().item() ** 2 / denom) if denom > 0 else 0.0


class LossSelector:
    """Algorithm 1 (LossH / LossHF) with batch accumulation.

    Each round samples ``k`` candidate batches of size ``b``. For each candidate
    batch it computes the alpha lower-percentile tau of summed answer loss
    under the current model, then keeps a fact with probability
    1[loss <= tau] (LossH) or (loss / tau) * 1[loss <= tau] (LossHF). Rounds
    repeat until ``b`` facts are kept; the first ``b`` form the training batch.
    """

    def __init__(self, cfg: RunConfig, phonebook: Phonebook) -> None:
        self.cfg = cfg
        self.pb = phonebook
        self.flatten = cfg.method == "losshf"
        self.accept_ema = cfg.alpha * (0.6 if self.flatten else 1.0)

    @torch.no_grad()
    def select(self, forward: Callable, autocast) -> tuple[torch.Tensor, int]:
        b = self.cfg.batch_size
        kept: list[torch.Tensor] = []
        n_kept = 0
        n_candidates = 0
        while n_kept < b:
            k = int(min(64, max(1, math.ceil(1.15 * (b - n_kept) / (b * max(self.accept_ema, 1e-3))))))
            idx = self.pb.sample(k * b).view(k, b)
            losses = []
            for j in range(k):
                with autocast():
                    tl = answer_token_losses(forward, self.pb.tokens[idx[j]], self.pb.answer_start)
                losses.append(tl.sum(dim=1))
            loss = torch.stack(losses)
            tau = torch.quantile(loss, self.cfg.alpha, dim=1, keepdim=True)
            p = (loss <= tau).float()
            if self.flatten:
                p = p * (loss / tau.clamp_min(1e-6)).clamp(max=1.0)
            keep = self.pb.uniform(loss.shape) < p
            chosen = idx[keep]
            kept.append(chosen)
            n_new = chosen.numel()
            n_kept += n_new
            n_candidates += k * b
            self.accept_ema = 0.9 * self.accept_ema + 0.1 * (n_new / (k * b))
        return torch.cat(kept)[:b], n_candidates

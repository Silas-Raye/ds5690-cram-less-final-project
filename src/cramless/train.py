"""Trains one model under one condition and writes its metrics to a folder.

Usage:
    python -m cramless.train --method losshf --size s --n-facts 96000 --beta 1.0 \
        --steps 10000 --out-dir runs/example

Outputs in --out-dir:
    config.json     the run configuration
    metrics.jsonl   one JSON record per evaluation
    final.json      the last evaluation plus run totals
    per_fact.npz    per-fact p_correct and greedy_correct at the end
    model.pt        fp16 weights (unless --save-model false)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import SAMPLING_METHODS, RunConfig, add_run_args, config_from_args
from .data import Phonebook, capacity_facts
from .evaluate import evaluate
from .methods import LossSelector, answer_token_losses, effective_sample_size, weighted_loss
from .model import GPT, GPTConfig


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_autocast(device: torch.device, bf16: bool):
    if device.type == "cuda" and bf16:
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def lr_at(step: int, cfg: RunConfig) -> float:
    """Linear warmup, then cosine decay to min_lr_frac * lr (Appendix B.1)."""
    warm = max(1, int(cfg.warmup_frac * cfg.steps))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    progress = min(1.0, (step - warm) / max(1, cfg.steps - warm))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * cosine)


class Trainer:
    """Owns the data, model, optimizer, and counters for one run."""

    def __init__(self, cfg: RunConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.autocast = make_autocast(self.device, cfg.bf16)
        self.pb = Phonebook(cfg.n_facts, cfg.n_digits, cfg.beta, cfg.seed, self.device)
        self.gpt_cfg = GPTConfig.from_size(cfg.size)
        self.model = GPT(self.gpt_cfg).to(self.device)
        self.n_params = self.model.n_params()
        decay = [p for p in self.model.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.model.parameters() if p.dim() < 2]
        self.opt = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": cfg.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=cfg.lr,
            betas=(0.9, 0.95),
            fused=self.device.type == "cuda",
        )
        self.forward = torch.compile(self.model) if cfg.compile else self.model
        self.selector = LossSelector(cfg, self.pb) if cfg.method in SAMPLING_METHODS else None
        self.tokens_per_record = self.pb.seq_len - 1
        self.step_count = 0
        self.samples_trained = 0
        self.candidates = 0
        self.flops_train = 0.0
        self.flops_select = 0.0
        self.model.train()

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs one optimizer step. Returns (loss, weights) without syncing the GPU."""
        cfg = self.cfg
        for group in self.opt.param_groups:
            group["lr"] = lr_at(self.step_count, cfg)
        if self.selector is not None:
            idx, n_cand = self.selector.select(self.forward, self.autocast)
            self.flops_select += 2.0 * self.n_params * n_cand * self.tokens_per_record
            self.candidates += n_cand
        else:
            idx = self.pb.sample(cfg.batch_size)
            self.candidates += cfg.batch_size
        tokens = self.pb.tokens[idx]
        with self.autocast():
            token_loss = answer_token_losses(self.forward, tokens, self.pb.answer_start)
        loss, weights = weighted_loss(cfg, token_loss, idx, self.pb)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.opt.step()
        self.flops_train += 6.0 * self.n_params * cfg.batch_size * self.tokens_per_record
        self.samples_trained += cfg.batch_size
        self.step_count += 1
        return loss.detach(), weights

    def evaluate(self) -> tuple[dict, dict]:
        return evaluate(self.model, self.pb, self.n_params, self.samples_trained, self.autocast)

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def train(cfg: RunConfig, show_progress: bool | None = None, position: int = 0) -> dict:
    """Trains one run end to end and returns its final record."""
    trainer = Trainer(cfg)
    out = Path(cfg.out_dir) if cfg.out_dir else None
    log = None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(cfg.to_json())
        log = (out / "metrics.jsonl").open("w")

    show = (not cfg.quiet) if show_progress is None else show_progress
    desc = f"{cfg.method} {cfg.size} N={cfg.n_facts} beta={cfg.beta} seed={cfg.seed}"
    bar = tqdm(range(cfg.steps), desc=desc, disable=not show, dynamic_ncols=True, position=position, leave=position == 0)

    loss_acc = 0.0
    ess_acc = 0.0
    diag_n = 0
    record: dict = {}
    t_start = time.perf_counter()
    for i in bar:
        loss, weights = trainer.step()
        if i % 50 == 0:
            loss_acc += loss.item()
            ess_acc += effective_sample_size(weights) / cfg.batch_size
            diag_n += 1
        is_last = i + 1 == cfg.steps
        if (i + 1) % cfg.eval_every == 0 or is_last:
            metrics, per_fact = trainer.evaluate()
            trainer.sync()
            record = {
                "step": i + 1,
                "wall_s": time.perf_counter() - t_start,
                "lr": lr_at(i, cfg),
                "train_loss": loss_acc / max(1, diag_n),
                "ess_frac": ess_acc / max(1, diag_n),
                "samples_trained": trainer.samples_trained,
                "candidates": trainer.candidates,
                "flops_train": trainer.flops_train,
                "flops_select": trainer.flops_select,
                "flops_total": trainer.flops_train + trainer.flops_select,
                **metrics,
            }
            loss_acc = ess_acc = 0.0
            diag_n = 0
            if log is not None:
                log.write(json.dumps(record) + "\n")
                log.flush()
            bar.set_postfix(acc=f"{metrics['acc_count']:.0f}", em=metrics["exact_match_count"], bpp=f"{metrics['bits_per_param']:.2f}")
    bar.close()

    final = {
        **record,
        "n_params": trainer.n_params,
        "capacity_facts_2bit": capacity_facts(trainer.n_params, cfg.n_digits),
        "steps_per_s": cfg.steps / max(1e-9, record.get("wall_s", 0.0)),
        "device": str(trainer.device),
        "gpu": torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else None,
        "torch": torch.__version__,
        "config": asdict(cfg),
    }
    if out is not None:
        log.close()
        np.savez_compressed(
            out / "per_fact.npz",
            p_correct=per_fact["p_correct"].numpy().astype(np.float16),
            greedy_correct=per_fact["greedy_correct"].numpy(),
        )
        if cfg.save_model:
            state = {k: v.detach().half().cpu() for k, v in trainer.model.state_dict().items()}
            torch.save({"config": asdict(cfg), "gpt": asdict(trainer.gpt_cfg), "state_dict": state}, out / "model.pt")
        (out / "final.json").write_text(json.dumps(final, indent=2))
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one phonebook memorization run.")
    add_run_args(parser)
    cfg = config_from_args(parser.parse_args())
    final = train(cfg)
    summary = {k: final.get(k) for k in ("acc_count", "exact_match_count", "bits_per_param", "wall_s", "steps_per_s")}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

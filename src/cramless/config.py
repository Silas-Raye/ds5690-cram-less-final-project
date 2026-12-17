"""Run configuration shared by the training CLI, the profiler, and the grid runner."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields

# Conditions from docs/topic-selection.md:
#   C1 standard      every fact weighted 1
#   C2 losshf        the paper's Algorithm 1, head + flatten (sampling)
#      lossh         the paper's Algorithm 1, head only (sampling)
#   C3 focal         fact-level focal weight (1 - p_fact)^gamma
#      focal_token   token-level focal loss (Lin et al., 2017)
#   C4 invfreq       oracle inverse-frequency weight p_i^(-lam)
#   C5 soft_losshf   soft version of LossHF with a floor weight (new)
METHODS = (
    "standard",
    "lossh",
    "losshf",
    "focal",
    "focal_token",
    "invfreq",
    "soft_losshf",
)
SAMPLING_METHODS = ("lossh", "losshf")


@dataclass
class RunConfig:
    method: str = "standard"
    size: str = "s"
    n_facts: int = 24_000
    n_digits: int = 10
    beta: float = 1.0
    seed: int = 0
    steps: int = 10_000
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 0.1
    warmup_frac: float = 0.025
    min_lr_frac: float = 0.1
    grad_clip: float = 1.0
    alpha: float = 0.5
    gamma: float = 2.0
    lam: float = 1.0
    w_min: float = 0.0
    t_rel: float = 0.1
    soft_flatten: bool = True
    eval_every: int = 1000
    compile: bool = False
    bf16: bool = True
    device: str = "auto"
    out_dir: str = ""
    save_model: bool = True
    quiet: bool = False

    def validate(self) -> None:
        if self.method not in METHODS:
            raise ValueError(
                f"Unknown method '{self.method}'. Use one of: {', '.join(METHODS)}."
            )
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1]; got {self.alpha}.")
        if not 0.0 <= self.w_min <= 1.0:
            raise ValueError(f"w_min must be in [0, 1]; got {self.w_min}.")
        if self.n_facts < 10:
            raise ValueError(f"n_facts must be at least 10; got {self.n_facts}.")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def _str2bool(value: str) -> bool:
    lowered = str(value).lower()
    if lowered in ("1", "true", "yes", "y", "on"):
        return True
    if lowered in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected true or false; got '{value}'.")


def add_run_args(parser: argparse.ArgumentParser) -> None:
    defaults = RunConfig()
    for f in fields(RunConfig):
        default = getattr(defaults, f.name)
        arg = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(arg, type=_str2bool, default=default)
        elif f.name == "method":
            parser.add_argument(arg, choices=METHODS, default=default)
        else:
            parser.add_argument(arg, type=type(default), default=default)


def config_from_args(ns: argparse.Namespace) -> RunConfig:
    cfg = RunConfig(**{f.name: getattr(ns, f.name) for f in fields(RunConfig)})
    cfg.validate()
    return cfg


def config_from_dict(d: dict) -> RunConfig:
    known = {f.name for f in fields(RunConfig)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}.")
    cfg = RunConfig(**d)
    cfg.validate()
    return cfg

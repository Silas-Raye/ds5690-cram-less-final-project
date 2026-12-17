"""Synthetic phonebook facts with power-law (Zipf) sampling.

Each record is ``<bos> n1 n2 n3 n4 n5 n6 | d1 ... dD``: a random 6-letter name
and a random D-digit number. Names are unique, numbers are independent and
uniform, so each fact carries exactly D * log2(10) bits. Fact i (0-indexed) has
sampling probability proportional to 1 / (i + 1) ** beta, as in Section 3.2 of
Ye, Feldman, and Talwar (2026).
"""

from __future__ import annotations

import math

import torch

NAME_LEN = 6
DIGIT_BASE = 0  # token ids 0-9 are digits
LETTER_BASE = 10  # token ids 10-35 are letters a-z
SEP_ID = 36
BOS_ID = 37
VOCAB_SIZE = 38

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def record_len(n_digits: int) -> int:
    return 1 + NAME_LEN + 1 + n_digits


def bits_per_fact(n_digits: int) -> float:
    return n_digits * math.log2(10)


def capacity_facts(n_params: int, n_digits: int, bits_per_param: float = 2.0) -> float:
    """Theoretical accurate-fact-count limit from Corollary 3.7 of the paper."""
    return bits_per_param * n_params / bits_per_fact(n_digits)


class Phonebook:
    """Holds every fact as a token tensor and samples fact indices by Zipf weight."""

    def __init__(
        self,
        n_facts: int,
        n_digits: int = 10,
        beta: float = 1.0,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_facts = n_facts
        self.n_digits = n_digits
        self.beta = beta
        self.seed = seed
        self.device = torch.device(device)
        self.answer_start = 1 + NAME_LEN + 1
        self.seq_len = record_len(n_digits)

        gen = torch.Generator().manual_seed(seed)
        codes = self._unique_name_codes(n_facts, gen)
        letters = torch.empty(n_facts, NAME_LEN, dtype=torch.long)
        rest = codes.clone()
        for j in range(NAME_LEN - 1, -1, -1):
            letters[:, j] = LETTER_BASE + rest % 26
            rest = rest // 26
        digits = torch.randint(0, 10, (n_facts, n_digits), generator=gen) + DIGIT_BASE
        bos = torch.full((n_facts, 1), BOS_ID, dtype=torch.long)
        sep = torch.full((n_facts, 1), SEP_ID, dtype=torch.long)
        tokens = torch.cat([bos, letters, sep, digits], dim=1)

        ranks = torch.arange(1, n_facts + 1, dtype=torch.float64)
        probs = ranks.pow(-beta)
        probs = probs / probs.sum()

        self.tokens = tokens.to(self.device)
        self.probs = probs.to(torch.float32).to(self.device)
        self._cdf = torch.cumsum(probs, dim=0).to(self.device)
        self._cdf[-1] = 1.0
        self._gen = torch.Generator(device=self.device).manual_seed(seed + 1_000_003)

    @staticmethod
    def _unique_name_codes(n: int, gen: torch.Generator) -> torch.Tensor:
        space = 26**NAME_LEN
        if n > space // 4:
            raise ValueError(f"n_facts={n} is too large for {NAME_LEN}-letter names.")
        codes = torch.empty(0, dtype=torch.long)
        while codes.numel() < n:
            extra = torch.randint(0, space, (int(1.1 * (n - codes.numel())) + 16,), generator=gen)
            codes = torch.unique(torch.cat([codes, extra]))
        order = torch.randperm(codes.numel(), generator=gen)
        return codes[order[:n]]

    def sample(self, batch_size: int) -> torch.Tensor:
        """Returns fact indices drawn i.i.d. from the Zipf distribution."""
        u = torch.rand(batch_size, generator=self._gen, device=self.device, dtype=torch.float64)
        idx = torch.searchsorted(self._cdf, u)
        return idx.clamp_(max=self.n_facts - 1)

    def uniform(self, shape) -> torch.Tensor:
        return torch.rand(shape, generator=self._gen, device=self.device)

    def decode(self, i: int) -> tuple[str, str]:
        row = self.tokens[i].tolist()
        name = "".join(LETTERS[t - LETTER_BASE] for t in row[1 : 1 + NAME_LEN])
        number = "".join(str(t - DIGIT_BASE) for t in row[self.answer_start :])
        return name, number

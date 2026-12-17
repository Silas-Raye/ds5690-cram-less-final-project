# Topic selection: testing "Cram Less to Fit More"

This note compares three candidate directions for the DS 5690 final project and
recommends one. It covers what the source paper already tests, what it leaves
open, and a revised experiment design for the recommended direction. It does
not cover implementation; that goes in the code once the direction is final.

**Audience:** the project author, and course staff who review the project scope.

**Status:** Decided. The author chose Option 2 with the revisions below on
December 16, 2026. Section and table numbers refer to arXiv 2604.08519v1.

## What the paper already tests

Ye, Feldman, and Talwar (2026) run the following experiments:

- **Synthetic phonebook pretraining.** GPT-2-style models from 42M to 1.4B
  parameters learn (6-letter name, 22-digit number) facts. Fact frequencies
  follow a power law with exponent β ∈ {0, 0.5, 1.0} (Section 3.2, Appendix B).
- **Two online selection rules.** At each step, LossH and LossHF compute the
  α lower-percentile τ of per-fact *summed* loss under the current model and
  keep only facts with loss ℓ ≤ τ. LossHF also keeps each such fact with
  probability ℓ/τ, which thins the very-low-loss head (Algorithm 1).
- **Oracle baselines.** Head, Flattened, and Head-Flattened use the true fact
  frequencies instead of loss (Appendix D.1, Table 2).
- **LoRA fine-tuning.** Llama-3.2-1B with LoRA ranks 4, 8, 16, and 32, on
  synthetic phonebooks and on arXiv title–author facts (Appendix B.3 and C.2).
- **Wikipedia pretraining.** GPT-2 110M, 335M, and 1.3B on a fact-annotated
  Wikipedia corpus, plus a random fact-pruning baseline (Section 4.2, Table 1).

## What the paper leaves open

The paper does not test the following:

- Loss reweighting, such as focal loss, inverse-frequency weights, or soft
  weights, as an alternative to sampling.
- Whether sampling-based selection and weight-based selection differ at equal
  compute.
- Architectures other than dense transformers. The conclusion names
  mixture-of-experts (MoE) and memory architectures as future work.

## Evaluation of the three options

The following table compares the options:

| Option | Novel relative to the paper? | Main risk | Compute | Verdict |
| --- | --- | --- | --- | --- |
| 1. LoRA capacity wall | Low. Appendix C.2 already sweeps LoRA ranks 4–32 with LossHF on Llama-3.2-1B. | Fails the "cannot be identical" condition. | Medium (1B base model). | Not recommended as written. |
| 2. Pruning vs. loss reweighting | High. The paper never compares against reweighting. | Two of the four conditions mislabel the paper's method (see below). | Low (small models, synthetic data). | **Recommended, with revisions.** |
| 3. Dense vs. MoE vs. SSM | High. The paper names it as future work. | Parameter-matching confound, Mamba kernel setup, and many from-scratch runs that each need tuning. | High. | Viable, but risky for a solo project. |

### Option 1: LoRA capacity wall

Appendix B.3 reports that LoRA reaches about 2 bits per trainable parameter,
the same as full pretraining. Table 4 then reports that LossHF raises arXiv
fact accuracy at every rank, for example from 0.2% to 7.9% at rank 4 and from
3.6% to 55.5% at rank 32. Conditions 1, 3, and 4 of the original idea repeat
those experiments. Condition 4, the rank sweep, is also an experimental axis
rather than a method.

### Option 3: Dense vs. MoE vs. SSM

Prior work already answers part of the MoE question. Jelassi et al. (2025)
find that adding experts at a fixed active-parameter count keeps improving
memorization while reasoning saturates. Two consequences follow:

- An MoE matched on *active* FLOPs has more total parameters, so it gains
  capacity by construction. That result would not be new.
- An MoE matched on *total* parameters has no extra capacity in theory. The
  interesting question is whether routing reduces interference between facts.
  Testing that needs a routing analysis on top of the training runs.

The idea that routing "isolates frequent facts into specific experts" also
needs a mechanism. Routers assign tokens, and a frequent fact's name tokens
look no different from a rare fact's. This note has not yet surveyed
bits-per-parameter results for state-space models (SSMs).

## Problems with Option 2 as first written

Option 2 has three problems to fix before building it:

1. **The paper's method is online.** Algorithm 1 recomputes the threshold on
   every batch with the current model. An offline prune is a different method.
2. **Focal loss and "drop once learned" point the other way.** Both shift
   weight toward high-loss facts. The paper's head selection keeps low-loss
   (learnable) facts and drops high-loss (rare) ones. These conditions are
   opposites of LossH, not alternatives to it.
3. **Inverse-frequency weighting is an oracle.** It needs the true fact
   frequencies, which real corpora don't provide. Label it as an oracle.

Problem 2 makes for a strong test. The paper's oracle Flattened baseline
down-weights frequent facts but keeps every tail fact, which is what
inverse-frequency weighting does. Flattened collapses once the data exceeds
capacity. With 10.24M uniform facts, Flattened answers 0.00M facts correctly
while LossHF answers 2.11M (Table 2). The paper's own account therefore
predicts that focal loss and inverse-frequency weighting fail above capacity.
Option 2 can test that prediction directly.

## Recommended design

### Research questions

The project asks the following questions:

1. Does the gain from loss-based pruning come from deleting data, or from the
   direction of the weighting?
2. Can a soft loss weight that keeps every fact match the paper's hard rule?
3. At equal compute, does sampling (the paper) or weighting do better?

### One framing for every condition

Every condition assigns each fact a weight w(ℓ) from its current per-fact
summed loss ℓ. This framing puts all conditions on one axis, lets one training
loop run them all, and gives the presentation a single plot of the weight
curves. Weights are normalized within each batch so that the gradient scale
matches standard training.

The following table lists the conditions. τ is the per-batch α lower-percentile
of ℓ, as in Algorithm 1.

| ID | Condition | Weight rule | Predicted result above capacity |
| --- | --- | --- | --- |
| C1 | Standard training | w = 1 | Well below the capacity limit. |
| C2 | LossHF, reimplemented | Keep with probability ℓ/τ if ℓ ≤ τ, else drop. | Near the capacity limit. |
| C3 | Focal loss | w = (1 − e^(−ℓ))^γ, γ ∈ {1, 2} | At or below C1. |
| C4 | Inverse frequency (oracle) | w ∝ f^(−λ), λ ∈ {0.5, 1}, where f is true fact frequency | Collapses, like the paper's Flattened. |
| C5 | Soft LossHF (new) | w = w_min + (1 − w_min) · (ℓ/τ) · σ((τ − ℓ)/T) | Matches C2 when w_min ≈ 0; falls as w_min rises. |

C3 covers the original "drop examples once learned" idea, because both push
weight onto high-loss facts. C5 is the "tunable knob" from the original idea,
pointed in the direction the paper's theory supports. Its floor w_min tests
whether a small leftover gradient on tail facts is enough to destroy the gain.
Sanyal et al. (2025) up-weight low-loss samples to reduce forgetting during
fine-tuning. C5 applies a related rule to a different goal: capacity-limited
fact memorization.

### Experimental axes

Run each condition across the following axes:

- **Facts relative to measured capacity:** 0.5×, 1×, 2×, and 4×. The paper's
  effects appear only above 1×.
- **Power-law exponent β:** 0 (sanity check), 0.5, and 1.0.
- **Seeds:** 3 per cell. The paper reports high variance near the capacity
  threshold and uses 10 runs there.

### Metrics

Report the following metrics:

- **Accurate fact count.** The sum over facts of P(answer | name) under
  stochastic decoding (Definition 3.4), plus greedy exact match.
- **Accuracy by frequency decile.** Shows which facts each condition gives up.
- **Weighted fact accuracy.** Each fact weighted by its training frequency, as
  in Table 3.
- **Compute.** Forward and backward FLOPs. LossHF at ratio α needs about 1/α
  forward passes per step to fill a batch, while weighting needs one. Compare
  conditions at equal steps and at equal FLOPs.

### Scale

The paper trains 110M-parameter models for 800,000 steps with batches of up to
10,240 records. One consumer GPU can't match that. This project uses models of
about 1–5M parameters and proportionally fewer facts. Allen-Zhu and Li (2025)
report 2 bits per parameter only for sufficiently trained models, so the first
experiment measures the small model's capacity on uniform data. Later
experiments set fact counts relative to that measured value, not to the
2 bits/parameter figure.

### Demonstration

A Gradio app on Hugging Face Spaces can offer two views:

- **Weight explorer.** Sliders for α, γ, T, and w_min plot each condition's
  w(ℓ) curve and the resulting data-use histogram by fact rank.
- **Model probe.** Pick a name from the head, middle, or tail of the
  distribution, and see each trained model's predicted number with per-digit
  probabilities.

Models this small run on the free CPU tier.

## Differences from the paper's setup

The reimplementation follows Algorithm 1 for LossH and LossHF: per-batch
α-percentile of summed loss, acceptance probability ℓ/τ below τ, and batch
accumulation until b facts are kept. It differs from the paper's setup in the
following ways:

| Area | Paper | This project | Reason |
| --- | --- | --- | --- |
| Model size | 42M–1.4B parameters | About 0.05M–10M parameters | One consumer GPU and a 48-hour deadline. |
| Fact format | 22-digit numbers (73 bits) | 10-digit numbers (33 bits) | More facts per parameter, shorter sequences. |
| Training loss | Every token of the record | Answer (digit) tokens only | Spends capacity on facts, not on memorizing the set of names. |
| Selection score | Summed loss over the record | Summed loss over the answer | Same reason; the paper's Wikipedia variant (Algorithm 2) also scores answers. |
| Architecture | Sinusoidal positions, ReLU | Learned positions, GELU, pre-LayerNorm | Standard small-GPT recipe; affects every condition equally. |
| α tuning | Grid search per setting | One pilot (β = 1, 2× capacity, seed 0), applied to every cell | Compute budget. |
| Hyperparameters | Batch size and learning rate tuned per run | One learning rate and batch size from profiling | Compute budget. |

## Constraints

- **Hardware:** one NVIDIA RTX 3080 Ti (12 GB), an AMD Ryzen 5 5600GT CPU (6
  cores, 12 threads), and 32 GB of RAM. This sets the model sizes (about 0.4M to 10M parameters) and the grid.
- **Deadline:** the repository and video are due 48 hours after the design was
  approved, so the main grid must finish overnight on the first night.
- **Order of work:** a short profiling batch measures speed first, then a pilot
  picks α, then the uniform and main grids run.

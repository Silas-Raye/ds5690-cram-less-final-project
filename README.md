# Cram Less to Fit More: does reweighting match pruning?

**DS 5690 (Generative AI), Vanderbilt University, Fall 2026 · Silas Raye (solo project)**

- **Video:** <https://www.youtube.com/watch?v=CYPptjJ3kvY> (slides in
  [`docs/presentation.pptx`](docs/presentation.pptx), script in
  [`docs/video-script.md`](docs/video-script.md))
- **Demo:** runs on your own computer, with the trained models included. See
  [Run the demo](#7-run-the-demo).

Ye, Feldman, and Talwar (2026) show that a language model memorizes more facts
when it trains on *fewer* of them. Their loss-based pruning rule (LossHF)
skips facts the model finds hard and thins out over-repeated ones. This project
asks whether the gain comes from deleting data or from the *direction* of the
weighting. It compares the paper's rule with four loss-weighting rules that keep
every fact, on synthetic phonebooks, with small GPT models trained on one GPU.

**Main findings** (403K-parameter model, power-law exponent β = 1):

- **Pruning works.** With full training at twice the model's capacity, LossHF
  memorizes 15,278 facts, 2.1× standard training's 7,264.
- **It costs compute.** LossHF uses 13.0× the FLOPs of standard training. At
  standard training's compute budget, LossHF has memorized only about 1,700
  facts.
- **Weighting toward hard facts hurts.** Fact-level focal loss and inverse
  frequency weighting do worse than standard training in every setting.
  Inverse frequency memorizes almost nothing.
- **Soft weighting doesn't reproduce the gain.** A soft version of LossHF that
  keeps every fact (C5) matches standard training at 2× capacity (0.86×) and
  beats it modestly at 4× (1.26×), at no extra compute.

These results support the paper's claim at small scale. They also suggest that
LossHF's gain needs both its weighting direction *and* the full batch of
selected facts that its extra compute buys.

## Contents

1. [Purpose](#1-purpose)
2. [Methods](#2-methods)
3. [Evaluation](#3-evaluation)
4. [Results](#4-results)
5. [Discussion](#5-discussion)
6. [Conclusions](#6-conclusions)
7. [Run the demo](#7-run-the-demo)
8. [Reproduce the results](#8-reproduce-the-results)
9. [Sources, licenses, and citations](#9-sources-licenses-and-citations)
10. [Contributions](#10-contributions)

## 1. Purpose

Language models store facts in their parameters, but each parameter holds a
limited amount of information. Allen-Zhu and Li (2025) measure this capacity at
about 2 bits per parameter for facts seen about 1,000 times in training. Morris
et al. (2025) report a similar figure of about 3.6 bits per parameter for GPT
models.

Ye, Feldman, and Talwar (2026) show that models fall short of this limit when
the training facts hold more information than the model can store. Real
corpora make the gap worse, because fact frequencies follow a power law: a few
facts repeat constantly, and most appear rarely. The model spends capacity on
the repeated head and fails to finish learning the tail. The paper's fix is
online, loss-based data selection (Algorithm 1). For each candidate batch it
computes τ, the α lower percentile of each fact's current loss, and then
applies one of two rules:

- **LossH** keeps facts with loss ℓ ≤ τ and drops the rest.
- **LossHF** keeps each such fact with probability ℓ/τ, which also thins the
  head facts the model already knows.

Candidate batches accumulate until the rule has kept b facts. On synthetic
phonebooks these rules reach the capacity limit. On Wikipedia facts, a 110M GPT-2
trained with LossHF memorizes 1.3× more facts, matching a 1.3B model trained on
all the data.

### Research question

Can loss *reweighting*, which keeps every fact in the batch, match the paper's
loss-based *pruning*? The answer separates two explanations for the paper's
result:

- **Deletion:** the gain comes from removing facts from training.
- **Direction:** the gain comes from weighting easy-but-unlearned facts up and
  hard or already-learned facts down. Any rule with that shape would then
  work.

Popular reweighting rules point the opposite way. Focal loss (Lin et al.,
2017) and inverse frequency weighting push weight *toward* hard or rare
examples. Sanyal et al. (2025) find that upweighting easy samples helps in a
related fine-tuning setting. If direction is what matters, focal and inverse
frequency weighting should do worse than standard training, and a soft version
of LossHF should match LossHF.

The course instructor approved the paper as the topic on one condition: the
project must run substantive new experiments rather than repeat the paper's
work. [`docs/topic-selection.md`](docs/topic-selection.md) records the design
process, including two rejected directions.

## 2. Methods

### Data

Each fact is a synthetic phonebook record: a random 6-letter name and a random
10-digit number, written as `<bos> n a m e x y | d1 … d10`. Names are unique,
and digits are independent and uniform. Each fact therefore holds exactly
10 × log2(10) = 33.2 bits. During training, fact i is sampled with probability
proportional to 1 / (i + 1)^β (Zipf's law):

- β = 0 gives uniform sampling.
- β = 0.5 gives a mild power law.
- β = 1 gives a strong power law, close to word frequencies in text.

Code: [`src/cramless/data.py`](src/cramless/data.py).

### Model

The model is a small GPT with learned position embeddings, GELU activations,
and pre-LayerNorm. Every reported run uses size `xs`: 2 layers, model width
128, 4 attention heads, and 403,456 parameters. At 2 bits per parameter it can
hold 24,290 facts, which this README calls **1× capacity**. A grid cell at 2×
capacity trains on 48,581 facts, and one at 4× on 97,162.

Code: [`src/cramless/model.py`](src/cramless/model.py).

### Conditions

Every condition gives each fact a weight w(ℓ) from its current summed answer
loss ℓ, computed under the current model. Weighting conditions normalize the
weights by their sum within each batch, so only relative weights matter. The
project compares the following five conditions:

| ID | Condition | Rule | Prediction above capacity |
| --- | --- | --- | --- |
| C1 | Standard | w = 1 | Well below the limit |
| C2 | LossHF (the paper) | Keep with probability ℓ/τ if ℓ ≤ τ; resample until b facts are kept | Near the limit |
| C3 | Focal, fact level | w = (1 − e^(−ℓ))^γ, γ = 2 | At or below C1 |
| C4 | Inverse frequency (uses the true frequencies) | w ∝ p_i^(−λ), λ = 1 | Collapses, like the paper's "Flattened" baseline |
| C5 | Soft LossHF (new) | w = w_min + (1 − w_min) · min(ℓ/τ, 1) · σ((τ − ℓ)/(0.1τ)) | Matches C2 at w_min = 0 |

C5 is this project's new condition. With w_min = 0 it has the same shape as
LossHF's keep probability, but it keeps every fact and smooths the cutoff at τ.
[`results/main/fig_weight_curves.png`](results/main/fig_weight_curves.png)
plots the weight curves.

The main grid also runs the following four variants:

- **C3 token level:** focal loss applied to each digit token, as in Lin et al.
  (2017).
- **C4 with λ = 0.5:** a milder inverse frequency weight.
- **C5 with w_min = 0.1 and 0.3:** soft LossHF with a floor. The floor tests
  whether a small leftover gradient on hard facts erases the gain.

Code: [`src/cramless/methods.py`](src/cramless/methods.py).

### Training

All runs share the following settings, chosen from a profiling batch
([`results/profile/profile_summary.md`](results/profile/profile_summary.md)):

| Setting | Value | Reason |
| --- | --- | --- |
| Optimizer | AdamW, weight decay 0.1, gradient clipping at 1.0 | Standard small-GPT recipe |
| Learning rate | 3e-3, 2.5% linear warmup, cosine decay to 10% | Best of 3e-4, 1e-3, 3e-3, and 1e-2 in profiling |
| Batch size | 4,096 facts | Near-peak throughput; 16,384 was only 5% faster |
| Steps | 6,000 (main grid); 12,000 or 24,000 (follow-up) | About 1,000 exposures per fact at 1× capacity |
| Loss | Cross-entropy on the 10 answer digits only | Spends capacity on numbers, not on memorizing names |
| Precision | bfloat16 autocast, `torch.compile` on | Compile saved about 15% per step |
| α (selection ratio) | 0.9 for C2, 0.8 for C5 | Chosen by the pilot grid |

### Experiment grids

The project ran five grids. Every grid uses size `xs`.

| Grid | Runs | Design | Purpose |
| --- | --- | --- | --- |
| `pilot_alpha` | 7 | C1, plus C2 and C5 at α ∈ {0.8, 0.9, 0.95}; β = 1, 2×, seed 0 | Choose α for C2 and C5 |
| `uniform` | 8 | C1 and C2; β = 0; 0.5×, 1×, 2×, 4× | Calibrate capacity without a power law |
| `main` | 108 | 9 conditions × β ∈ {0.5, 1} × {1×, 2×, 4×} × 2 seeds | Main comparison |
| `followup_r2` | 6 | C1, C2, C5; β = 1, 2×, 12,000 steps, 2 seeds | Full training at 2× |
| `followup_r4` | 6 | C1, C2, C5; β = 1, 4×, 24,000 steps, 2 seeds | Full training at 4× |

The follow-up grids exist because the main grid gives every run 6,000 steps.
That budget gives each fact about 1,000 exposures at 1× capacity, but only 506
at 2× and 253 at 4×. The follow-up scales steps with the number of facts.

All grids ran on one NVIDIA RTX 3080 Ti (12 GB). The pilot, uniform, and main
grids took 4 hours 23 minutes, and the follow-up took about 2 hours 20 minutes for both seeds.

### Differences from the paper

The reimplementation follows Algorithm 1 for LossHF: the per-batch α-percentile
of summed loss, the acceptance probability ℓ/τ below τ, and batch accumulation
until b facts are kept. It differs from the paper in the following ways:

| Area | Paper | This project |
| --- | --- | --- |
| Model size | 42M–1.4B parameters | 403K parameters |
| Fact format | 22-digit numbers (73 bits) | 10-digit numbers (33.2 bits) |
| Loss and selection score | Every token of the record | Answer digits only |
| Architecture | Sinusoidal positions, ReLU | Learned positions, GELU, pre-LayerNorm |
| α tuning | Grid search per setting | One pilot cell (β = 1, 2×), applied everywhere |
| Other hyperparameters | Tuned per run | One learning rate and batch size for all runs |

### Connections to the course

The project applies the following course topics:

- **Transformer language models:** a decoder-only GPT trained with
  next-token prediction.
- **Training objectives and loss design:** five rules for weighting the
  training loss, including focal loss.
- **Data curation and selection:** online, loss-based data pruning, compared
  with reweighting.
- **Scaling and capacity:** memorization measured against a bits-per-parameter
  capacity limit.
- **Compute accounting:** comparisons at equal training steps and at equal
  FLOPs.

## 3. Evaluation

After training, the evaluation scores every fact in the phonebook, not a
sample. It reports the following metrics:

| Metric | Definition | Role |
| --- | --- | --- |
| **Accurate facts** (headline) | Sum over facts of P(correct 10-digit answer \| name) under sampling (paper, Definition 3.4) | Expected number of facts answered exactly |
| Exact match | Facts for which greedy decoding gives the exact answer | Deterministic version of accurate facts |
| Weighted accuracy | Accuracy weighted by sampling frequency p_i | What a user who asks frequent questions sees |
| Memorized bits per parameter | Loss-based lower bound (paper, Corollary A.7) | Information stored, including partly learned facts |
| Accuracy by exposure | Accuracy grouped by the expected number of times a fact appears in a standard run | Which facts each condition learns |
| Effective batch share | Kish effective sample size, (Σw)² / Σw², divided by batch size | How much of each batch drives the update |
| Total FLOPs | Training FLOPs plus LossHF's extra forward passes on candidates | Compute cost |

The comparison is fair on the following points:

- **Same model and data.** Every condition in a grid cell uses the same model
  size, the same facts, and the same frequency distribution.
- **Same steps.** Every condition trains for the same number of steps on
  batches of 4,096 facts.
- **Equal compute.** The project also compares conditions at equal FLOPs,
  because LossHF spends extra forward passes choosing its batches.
- **Baselines.** Standard training (C1) is the main baseline. The 2 bits per
  parameter limit is the reference ceiling.
- **Seeds.** The main and follow-up grids run two seeds. Tables report the
  mean ± standard deviation.

Code: [`src/cramless/evaluate.py`](src/cramless/evaluate.py) and
[`scripts/analyze.py`](scripts/analyze.py).

## 4. Results

The following sections show the β = 1 results first, because the power law
is strongest there and the paper's effect is clearest. Full tables for every
grid are in `results/<grid>/summary.md`.

### Main grid (6,000 steps)

The following table gives accurate facts for the five primary conditions at
β = 1, as the mean ± standard deviation of two seeds:

| Condition | 1× capacity | 2× capacity | 4× capacity |
| --- | --- | --- | --- |
| C1 standard | 6,485 ± 323 | 5,665 ± 15 | 4,733 ± 41 |
| C2 LossHF | **12,684 ± 5** | **8,909 ± 10** | 3,273 ± 167 |
| C3 focal | 4,712 ± 134 | 3,710 ± 65 | 3,232 ± 246 |
| C4 inverse frequency | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| C5 soft LossHF | 3,654 ± 30 | 6,095 ± 22 | **8,984 ± 141** |

![Accurate facts as a share of the 2 bits/parameter limit at beta 1. LossHF leads at 1x and 2x; soft LossHF leads at 4x.](results/main/fig_acc_vs_ratio_beta1.png)

At 1× capacity, the only fully trained column, LossHF memorizes 1.96× as many
facts as standard training. The two seeds differ by only 10 facts. The 2× and
4× columns are undertrained, as the figure's caption notes. The follow-up
below retrains those cells.

### Full training at 2× and 4× capacity

The following table compares the main grid with the follow-up, which scales
steps to give each fact about 1,000 exposures. All values are means over
seeds 0 and 1.

| Condition | 2×, 6,000 steps | 2×, 12,000 steps | 4×, 6,000 steps | 4×, 24,000 steps |
| --- | --- | --- | --- | --- |
| C1 standard | 5,665 | 7,264 | 4,733 | 7,850 |
| C2 LossHF | 8,909 | **15,278** (2.10× C1) | 3,273 | 4,678 (0.60× C1) |
| C5 soft LossHF | 6,095 | 6,235 (0.86× C1) | 8,984 | **9,878** (1.26× C1) |

With full training, LossHF's lead at 2× grows from 1.57× to 2.10× standard
training. Soft LossHF's lead mostly disappears: it falls below standard
training at 2× and drops from 1.90× to 1.26× at 4×. Standard training gains far
more from the extra steps than soft LossHF does. LossHF still loses at 4×.

### Which facts each condition learns

![Share of facts answered correctly, grouped by how often each fact appears. LossHF learns more mid-frequency facts and gives up some frequent ones.](results/main/fig_exposure_beta1_r2.png)

LossHF trades a little accuracy on the most frequent facts for much more
accuracy on the middle of the distribution. At 2× capacity it answers 86% of
the 2,161 facts seen more than 1,000 times, against 95% for standard training.
In exchange it answers 32% of the 19,457 facts seen 100 to 1,000 times, against
18%. Almost no facts among the 26,963 seen fewer than 100 times are learned: LossHF answers 3% of them, and the other conditions none. Because
LossHF gives up frequent facts, its weighted accuracy (0.790) equals standard
training's (0.793), even though it memorizes 57% more facts.

### Compute

![Accurate facts against total FLOPs at beta 1 and 2x capacity, full training. LossHF overtakes standard training only after about 10^16 FLOPs.](results/followup_r2/fig_flops_beta1_r2.png)

LossHF draws many candidate facts for each fact it keeps. At β = 1, its total
FLOPs are 5.3× to 14.9× those of standard training, depending on the cell. The
following table compares LossHF with standard training at standard training's
final compute budget, averaged over seeds 0 and 1:

| Cell (β = 1) | C1 at its final FLOPs | C2 at the same FLOPs | C2 total FLOPs ÷ C1 |
| --- | --- | --- | --- |
| 1×, 6,000 steps | 6,485 | 2,048 | 14.9× |
| 2×, 12,000 steps | 7,264 | 1,706 | 13.0× |
| 4×, 24,000 steps | 7,850 | 1,418 | 6.5× |

At equal compute, standard training memorizes 3 to 6 times as many facts as
LossHF. These LossHF values come from points partway through a run with a
cosine learning rate schedule, so a run tuned to that smaller budget might do
somewhat better.

### Variants

![Variant sweeps at beta 1. Token-level focal does worse than fact-level focal; lambda 0.5 still collapses; floors make soft LossHF behave like standard training.](results/main/fig_variants_beta1.png)

The variants answer three narrower questions:

- **Token-level focal loss** does worse than fact-level focal loss in every
  cell, and worse than standard training.
- **A milder inverse frequency weight** (λ = 0.5) memorizes 1,838 facts at 1×
  but collapses as capacity rises, to 48 facts at 4×.
- **A floor on soft LossHF** makes it behave like standard training. With
  w_min = 0.1 or 0.3, accuracy stays near 6,000 facts in every cell, and the
  effective batch share rises from 0.08 to over 0.6.

### β = 0.5 and uniform facts

With a milder power law (β = 0.5), no condition reliably beats standard
training, and LossHF does worse than standard training in every cell. Soft
LossHF reached 13,136 facts at 1× capacity with seed 0 but about 3,550 with seed
1, so that cell is unstable. α was tuned only at β = 1, which may explain part
of LossHF's weak result. See [`results/main/summary.md`](results/main/summary.md).

On uniform facts (β = 0), standard training memorizes 96% of facts at 0.5×
capacity, storing 1.0 bits per parameter, the most possible there. At 1×
capacity it stores 1.28 bits per parameter but answers only 2,977 of 24,290
facts exactly, because its knowledge is spread across many partly learned
facts. See [`results/uniform/summary.md`](results/uniform/summary.md).

### α pilot

![Accurate facts against the selection ratio alpha. LossHF peaks at alpha 0.9; soft LossHF peaks at 0.8.](results/pilot_alpha/fig_alpha.png)

LossHF memorizes the most facts at α = 0.9 (10,832), close to the paper's 0.927
for β = 1. It collapses at 0.95 (3,474). Soft LossHF peaks at α = 0.8 (6,105).
Profiling showed that α = 0.5 stalls LossHF at β = 1: once the model learns
the head facts, they fill more than half of each batch, so τ falls among facts
the model already knows.

## 5. Discussion

### What the results establish

The results support the paper's central claim at small scale. Online,
loss-based pruning memorizes about twice as many facts as standard training
when the data exceeds capacity, at β = 1 with full training at 1× and 2×. The
two seeds agree closely.

The results also confirm the predicted *direction* of the effect. Rules that
push weight toward hard or rare facts hurt. Fact-level focal loss does worse
than standard training in every β = 1 cell. Inverse frequency weighting
collapses to near zero, as the paper's oracle "Flattened" baseline does.
Pushing weight toward hard facts makes the model spread its capacity over
facts it can't finish learning.

### Why soft LossHF falls short

Soft LossHF has the same weight shape as LossHF but doesn't match it. The
effective batch share explains much of the gap. LossHF fills every batch with
4,096 selected facts, at the cost of 5 to 15 times more compute. Soft LossHF
keeps the natural batch, so most facts get weights near zero, and only about
8% of each batch (about 330 facts) drives the update. At equal steps, soft
LossHF therefore trains on about 12 times fewer effective samples.

This explanation means the project can't cleanly separate deletion from
direction. Soft LossHF has LossHF's direction but not its effective sample
count. A fair test would give soft LossHF a 12× larger natural batch, so its
effective batch matches LossHF's, at roughly LossHF's compute cost.

### Why LossHF loses at 4× capacity

LossHF does worse than standard training at 4× capacity, even with full
training. The α pilot suggests a cause. LossHF trains only on facts below the
α-percentile of loss. With 97,162 facts and a strong power law, the
already-learned head fills more of each batch, so τ sits lower and LossHF
trains on fewer new facts. α was tuned at 2× capacity; a lower α might work
better at 4×. This explanation is untested.

### What the results don't establish

The results don't establish the following:

- **Behavior at the paper's scale.** The model has 403K parameters, against
  the paper's 42M to 1.4B.
- **Reaching the capacity limit.** No condition reached 2 bits per parameter.
  The best run (LossHF, 2×, 12,000 steps) reached 64% of the 2-bit
  reference. Even the 12,000-step standard run was still improving when it
  ended.
- **Robust conclusions at β = 0.5.** α was tuned only at β = 1, and one β = 0.5
  cell varies widely across seeds.
- **A LossHF advantage at equal compute.** Within the budgets tested, standard
  training wins at equal FLOPs.

## 6. Conclusions

### Summary

Loss-based pruning beats standard training by about 2× on power-law data
above capacity. Reweighting toward hard or rare facts does worse than standard
training. A soft version of the paper's rule that keeps every fact doesn't
reproduce the gain, apparently because it trains on far fewer effective samples
per step.

### Limitations

The project has the following limitations:

- **Small models.** One model size (403K parameters) was used for every run.
- **Few seeds.** Two seeds per cell; the β = 0.5, 1× soft LossHF cell is
  unstable.
- **Limited tuning.** α was tuned in one cell, and one learning rate and batch
  size were used everywhere.
- **Undertrained main grid.** The main grid's 2× and 4× cells are
  undertrained; only β = 1 has full-training follow-up runs.
- **Confounded C5 comparison.** Soft LossHF's effective batch is much smaller
  than LossHF's, so C2 versus C5 doesn't isolate deletion from direction.
- **Bits-per-parameter metric.** The loss-based bound reads 0 for LossHF and
  soft LossHF. These conditions become overconfident and wrong on tail facts
  they never train on, so total loss exceeds the uniform baseline and the
  bound clips to 0. Accurate fact count is the headline metric for this
  reason.
- **Equal-FLOPs comparison.** LossHF's equal-FLOPs values come from partway
  through cosine-scheduled runs, not from runs tuned to that budget.

### Next steps

The following experiments would extend the project:

1. Give soft LossHF a batch large enough that its effective batch matches
   LossHF's, to separate deletion from direction.
2. Tune α per cell, especially at 4× capacity and β = 0.5.
3. Run the comparison at larger model sizes (3M and 10M parameters), with more
   seeds.
4. Train long enough to reach the capacity limit, and compare conditions there.

## 7. Run the demo

The demo is a small web app that runs on your own computer. It doesn't need a
GPU, and the trained models it uses are in [`demo/models/`](demo/models/), so
you don't have to train anything. It has the following three tabs:

- **Weight explorer:** sliders that show how each condition weights frequent
  and rare facts.
- **Ask the models:** pick a frequent, middle, or rare fact, and see which
  trained models answer it correctly.
- **Results:** the result figures and summary table.

You need Python 3.10 or later and about 1 GB of disk space for PyTorch and
Gradio. To run the demo, take the following steps:

1. Clone the repository and create a virtual environment:

   ```bash
   git clone https://github.com/Silas-Raye/ds5690-cram-less-final-project.git
   cd ds5690-cram-less-final-project
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, activate the environment with `.venv\Scripts\activate`
   instead.

2. Install the CPU build of PyTorch, then the project and Gradio:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -e ".[demo]"
   ```

   The CPU build is much smaller than the default GPU build. If you already
   have PyTorch installed, skip the first command.

3. Start the demo:

   ```bash
   python demo/app.py
   ```

4. Open <http://127.0.0.1:7860> in a web browser. To stop the demo, press
   **Ctrl+C** in the terminal.

The **Experiment cell** menu in the "Ask the models" tab offers three sets of
models, all at β = 1 with seed 0:

| Cell | Conditions | What it shows |
| --- | --- | --- |
| `beta1_r2_seed0_6000steps` | C1 to C5 | Main grid at 2× capacity, all five conditions |
| `beta1_r2_seed0_12000steps` | C1, C2, C5 | Full training at 2× capacity, where LossHF memorizes 2.1× as many facts as standard training |
| `beta1_r4_seed0_24000steps` | C1, C2, C5 | Full training at 4× capacity, where soft LossHF beats LossHF |

## 8. Reproduce the results

### Requirements

- Linux with an NVIDIA GPU. The project used an RTX 3080 Ti (12 GB) with
  driver 595 and CUDA 13.2.
- Python 3.10 or later. The project used Python 3.14.4 and PyTorch 2.15.0.
- About 6.7 hours of GPU time for every grid, on hardware like the above.

### Set up

1. Clone the repository and create a virtual environment:

   ```bash
   git clone https://github.com/Silas-Raye/ds5690-cram-less-final-project.git
   cd ds5690-cram-less-final-project
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch
   pip install -e ".[dev]"
   ```

2. Confirm that PyTorch sees the GPU:

   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

   If this prints `False`, install the PyTorch build that matches your NVIDIA
   driver from <https://pytorch.org/get-started/locally/>.

3. Run the tests (about 10 seconds):

   ```bash
   python -m pytest -q tests
   ```

### Run the experiments

1. Optional: measure speed and memory on your GPU (about 40 minutes):

   ```bash
   python scripts/profile_gpu.py
   ```

2. Run the pilot, uniform, and main grids with the settings used here. The
   pipeline picks α from the pilot, writes `configs/*_tuned.json`, and builds
   the tables and figures:

   ```bash
   WORKERS=1 SET="size=xs steps=6000 lr=0.003 compile=true" bash scripts/run_all.sh
   ```

3. Run the follow-up grids:

   ```bash
   for r in 2 4; do
     python scripts/run_grid.py configs/followup_r$r.json
     python scripts/analyze.py runs/followup_r$r
   done
   ```

Every grid skips runs that already have a `final.json`, so you can rerun a
command after an interruption. Runs and model weights go to `runs/`, which git
ignores. Tables and figures go to `results/`. To preview a grid without
training, add `--dry-run` to `run_grid.py`.

To train one run by hand, use the training module:

```bash
python -m cramless.train --method losshf --size xs --n-facts 48581 --beta 1.0 \
    --steps 6000 --lr 0.003 --alpha 0.9 --out-dir runs/example
```

Run `python -m cramless.train --help` to list every option.

### Update the demo models

The demo includes models from the original runs. To replace them with models
from your own runs, take the following steps:

1. Copy the trained models from three β = 1 cells into the demo. The labels
   keep the main grid and the follow-up apart:

   ```bash
   python scripts/export_demo.py runs/main --beta 1 --ratio 2 --label 6000steps
   python scripts/export_demo.py runs/followup_r2 --beta 1 --ratio 2 --label 12000steps
   python scripts/export_demo.py runs/followup_r4 --beta 1 --ratio 4 --label 24000steps
   ```

2. Start the demo as described in [Run the demo](#7-run-the-demo).

### Repository layout

The repository has the following layout:

| Path | Contents |
| --- | --- |
| `src/cramless/` | Data, model, weighting and selection rules, training, and evaluation |
| `configs/` | Grid definitions; `*_tuned.json` files are generated by `scripts/pick_alpha.py` |
| `scripts/` | Profiling, grid runner, α picker, pipeline, analysis, and demo packaging |
| `results/` | Tables (`summary.md`, `summary.csv`) and figures for each grid |
| `demo/` | Gradio demo app and its trained models |
| `tests/` | Fast CPU tests |
| `docs/topic-selection.md` | Design rationale and rejected directions |
| `docs/presentation.pptx` | Slides for the recorded presentation, with the script as speaker notes |
| `docs/video-script.md` | Script for the recorded presentation |
| `docs/course/` | Course requirements for the project |
| `paper/` | Source paper details; `scripts/fetch_paper.sh` downloads the PDF |
| `CONTRIBUTIONS.md` | Who did what, including generative AI assistance |

## 9. Sources, licenses, and citations

### Model and data sources

The project uses no pretrained models or external datasets.
[`src/cramless/data.py`](src/cramless/data.py) generates every fact from a
random seed, and every model trains from scratch.

### Licenses

- **Code:** MIT License (see [LICENSE](LICENSE)).
- **Source paper:** the arXiv version is distributed under
  [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The
  repository doesn't include the PDF. Run `bash scripts/fetch_paper.sh` to
  download it. See [paper/README.md](paper/README.md).
- **Course requirements page:** keeps its own terms.

### References

BibTeX entries are in [`references.bib`](references.bib).

- Allen-Zhu, Z., and Li, Y. (2025). Physics of Language Models: Part 3.3,
  Knowledge Capacity Scaling Laws. *ICLR 2025*. arXiv:2404.05405.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., and Dollár, P. (2017). Focal
  Loss for Dense Object Detection. *ICCV 2017*.
- Morris, J. X., Sitawarin, C., Guo, C., Kokhlikyan, N., Suh, G. E., Rush,
  A. M., Chaudhuri, K., and Mahloujifar, S. (2025). How Much Do Language Models
  Memorize? arXiv:2505.24832.
- Sanyal, S., Prairie, H., Das, R., Kavis, A., and Sanghavi, S. (2025).
  Upweighting Easy Samples in Fine-Tuning Mitigates Forgetting.
  arXiv:2502.02797.
- Ye, J., Feldman, V., and Talwar, K. (2026). Cram Less to Fit More: Training
  Data Pruning Improves Memorization of Facts. *Proceedings of the 43rd
  International Conference on Machine Learning*, PMLR 306:148262–148292.
  arXiv:2604.08519.

## 10. Contributions

This is a solo project. Silas Raye designed the investigation, ran the
experiments, and is responsible for the results. The instructor approved the
use of generative AI. [CONTRIBUTIONS.md](CONTRIBUTIONS.md) logs each use of AI
assistance and how it was checked.

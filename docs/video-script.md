# Video script: Cram Less to Fit More

A script for the 10 to 15 minute recorded presentation. Spoken text is plain
paragraphs. Lines in brackets are cues for slides, the demo, and timing, and
aren't read aloud. At about 140 words per minute, the spoken text runs about
13 minutes.

Before recording, start the demo with `python demo/app.py` and open
<http://127.0.0.1:7860> in a browser tab.

## 1. Purpose (0:00 to 2:30)

[Slide: title. "Cram Less to Fit More: does reweighting match pruning?"
DS 5690, Silas Raye.]

Hi, I'm Silas Raye, and this is my final project for DS 5690. It's about how
language models memorize facts, and whether you can get more facts into a
model by changing which data it trains on.

[Slide: capacity. "About 2 bits per parameter."]

A model can only store so much. Allen-Zhu and Li measured the limit at about
2 bits of information per parameter for facts the model sees around a thousand
times. So each model has a fixed budget for facts.

The paper I built on is "Cram Less to Fit More," by Ye, Feldman, and Talwar,
from 2026. Their observation is that models fall well short of that limit when
the training data holds more facts than the model can fit. Real text makes this
worse, because fact frequencies follow a power law. A few facts show up
constantly, and most show up rarely. The model keeps spending capacity on facts
it already knows and never finishes learning the rest.

[Slide: LossHF in three steps.]

Their fix is a data selection rule called LossHF. For every batch, it computes
each fact's current loss and takes a threshold, tau, at the alpha percentile of
those losses. Any fact above tau is dropped, because it's too hard right now.
A fact below tau is kept with probability equal to its loss divided by tau, so
facts the model has already nailed mostly get skipped too. It keeps drawing
candidates until it has a full batch. On Wikipedia facts, a 110 million
parameter GPT-2 trained this way memorized 1.3 times as many facts, as many as
a 1.3 billion parameter model trained on all the data.

[Slide: research question. "Deletion or direction?"]

My instructor approved this paper on the condition that I run new experiments
rather than repeat theirs. LossHF throws data away, and I wanted to know
whether the deletion is what helps, or the direction of the weighting, toward
facts that are easy but not yet learned. If direction is what matters, a rule
that keeps every fact and just reweights the loss with the same shape should
work as well.

The popular reweighting rules point the other way. Focal
loss and inverse frequency weighting both push weight toward hard or rare
examples. Under the direction explanation, those should do worse than
plain training.

## 2. Methods (2:30 to 5:00)

[Slide: a phonebook fact. "a b c d e f | 0 1 2 3 4 5 6 7 8 9"]

To measure memorization exactly, I used synthetic data, the same way the paper
does. Each fact is a phonebook entry: a random six-letter name, then a random
ten-digit number. Every fact holds exactly 33.2 bits, so I know precisely how
much information the model is being asked to store. During training, facts are
drawn from a power law with exponent beta. Beta of 1 is a strong skew, close
to word frequencies in real text, and beta of 0.5 is milder.

The model is a small GPT: two layers, width 128, about 403,000 parameters. At
2 bits per parameter, it can hold about 24,000 of these facts. I call that 1×
capacity. Then I train on 1×, 2×, and 4× that many facts.

[Slide: the five conditions table.]

I compared five training conditions. C1 is standard training, where every fact
counts the same. C2 is the paper's LossHF, which I reimplemented from their
Algorithm 1. C3 is focal loss and C4 is inverse frequency weighting, the two
rules that push toward hard and rare facts. C5 is the new one: soft LossHF.
It gives each fact a weight with the same shape as LossHF's keep probability,
but it never drops anything. Every fact stays in the batch with some weight.

[Slide: weight curves figure, results/main/fig_weight_curves.png.]

This plot shows the weight each condition gives a fact as a function of its
loss. You can see C5 tracking LossHF's shape, with a smooth cutoff at tau
instead of a hard one.

[Slide: compute plan. "39 hours planned, about 6.7 hours run."]

Everything ran on one RTX 3080 Ti. Before running the main experiments, I
profiled the code, and it showed the original plan would take about 39 hours.
A big part of that was LossHF at alpha of 0.5. At beta of 1, once the model
learns the frequent facts, they fill most of each batch, so tau drops to a
loss the model has already reached, and the rule rejects almost everything.
It ran nearly 17 times slower. I ran a small pilot to choose alpha instead,
and it picked 0.9 for LossHF and 0.8 for soft LossHF. With the settings from
profiling, the full set of experiments took about 6.7 hours of GPU time.

## 3. Evaluation (5:00 to 6:00)

[Slide: metrics.]

After training, I score every fact in the phonebook, not a sample. The main
metric is accurate facts, which comes from the paper: the expected number of
facts the model answers exactly, summed over all facts. I also track which
facts each model learns, grouped by how often they appeared in training, and
how many FLOPs each condition used. That last one matters because LossHF does
extra forward passes to choose its batches.

To keep it fair, every condition in a comparison uses the same model, the same
facts, the same number of steps, and the same batch size. The main
experiments ran with two seeds, and I also compare at equal compute.

## 4. Results (6:00 to 9:30)

[Slide: accurate facts by capacity, results/main/fig_acc_vs_ratio_beta1.png.]

Here are the main results at beta of 1. At 1× capacity, LossHF memorized about
12,700 facts, against about 6,500 for standard training. That's 1.96 times as
many, and the two seeds differed by only 10 facts, so the paper's effect
reproduces at this small scale.

Focal loss did worse than standard training everywhere. Inverse frequency
weighting memorized essentially zero facts in every cell. That fits the
direction story: pushing weight toward hard facts makes the model spread its
capacity over facts it can't finish learning.

Looking at these results, I found a problem: every run got 6,000
steps. At 1× capacity that's about a thousand exposures per fact, but at 2×
it's only about 500, and at 4× about 250. Those columns were undertrained, so
I ran a follow-up that scaled the steps, 12,000 at 2× and 24,000 at 4×, for
standard training, LossHF, and soft LossHF.

[Slide: follow-up table.]

With full training at 2× capacity, LossHF memorized about 15,300 facts
against about 7,300 for standard training, or 2.1 times as many. At 4×, the
picture flips. LossHF dropped below standard training, and soft LossHF came
out ahead, at about 9,900 facts against 7,850.

[Slide: which facts each condition learns,
results/main/fig_exposure_beta1_r2.png.]

This figure shows where LossHF's extra facts come from, in the 6,000-step run
at 2× capacity. It gives up a little on the most frequent facts. It gets 86% of the facts seen more than a thousand
times, against 95% for standard training. In exchange, it learns 32% of the
facts in the middle, against 18%. Almost nothing seen fewer than 100 times gets
learned by any condition.

[Slide: compute figure, results/followup_r2/fig_flops_beta1_r2.png.]

LossHF draws extra candidates for every fact it keeps, so at 2× capacity it
used 13 times the FLOPs of standard training. If you stop
LossHF at the compute standard training used, it has memorized only about
1,700 facts. Across the cells I tested, standard training memorizes 3 to 6
times as many facts as LossHF at equal compute.

## 5. Demo (9:30 to 11:00)

[Demo: switch to the browser, tab "1. Weight explorer".]

This is the demo app. The first tab shows how each condition spreads its
training signal, using a simulated loss for each fact. With alpha at 0.9, tau
is about 22 nats, and about 38% of the facts fall below it.

[Demo: drag the alpha slider to 0.5.]

If I drop alpha to 0.5, tau falls to about 1.6, and only 1% of the facts are
below it. That's the stall I saw in profiling, where the rule ends up training
only on facts the model already knows.

[Demo: tab "2. Ask the models". Choose cell "beta1_r2_seed0_12000steps",
bucket "Middle", Random pick 3, then click Ask.]

The second tab asks the trained models real questions. This is the 2×
capacity cell with full training. I'll pick a fact from the middle of the
distribution. This one appeared about 300 times in training. LossHF gets the
number exactly right, and standard training and soft LossHF both get it
wrong. The dots mark the wrong digits.

[Demo: switch the bucket to "Head", click Ask, then "Tail", click Ask.]

Every model gets this frequent fact right, and every model gets this rare one
wrong, so the conditions differ on the facts in the middle.

[Demo: tab "3. Results". Scroll through the figures, then show the
"Look at one experiment cell" menu.]

The third tab has every figure from the project, with captions, and a menu to
look at any single experiment cell.

## 6. Discussion (11:00 to 12:45)

[Slide: "Why soft LossHF falls short."]

On deletion versus direction, the results support direction for half of the
question. Rules that push weight toward hard facts hurt, as the direction
explanation predicts. But soft LossHF has the same direction as LossHF and
still falls well short of it at 1× and 2×.

I think the reason is effective batch size. LossHF fills every batch with
4,096 facts it has chosen. Soft LossHF keeps the natural batch, so most facts
get weights near zero, and only about 8% of each batch, around 330 facts,
actually drives the update. Per step, soft LossHF trains on about 12 times
fewer effective samples, so my experiment can't cleanly separate deletion
from direction. A fair test would give soft LossHF a batch about 12
times larger, which would cost about as much compute as LossHF.

Why LossHF loses at 4× is less clear. My guess is the same mechanism as the
alpha stall. With 97,000 facts and a strong power law, the learned frequent
facts fill more of each batch, so tau sits lower. Alpha was tuned at 2×, and a
lower alpha might work better at 4×. I haven't tested that.

[Slide: limitations.]

I used one model size, 403,000 parameters, where
the paper went from 42 million to 1.4 billion. I ran two seeds, and one cell at
beta 0.5 swung from about 13,100 facts with one seed to about 3,550 with the
other. Alpha was tuned in one cell and used everywhere. And no condition
reached the capacity limit. The best run got to about 64% of the 2 bits per
parameter reference.

## 7. Conclusions (12:45 to 13:30)

[Slide: conclusions.]

To sum up: loss-based pruning memorizes about twice as many facts as standard
training on power-law data above capacity, and that reproduces at small scale.
Reweighting toward hard or rare facts makes things worse. A soft version of
the paper's rule that keeps every fact doesn't reproduce the gain, most likely
because it trains on far fewer effective samples per step. At equal compute,
standard training still wins in every cell I compared.

The next experiment I'd run is soft LossHF with a batch large enough to match
LossHF's effective batch, which would answer the deletion question directly.

[Slide: links to the GitHub repository and the demo instructions.]

The code, every result, and instructions for running the demo are in the
GitHub repository on this slide. Thanks for watching.

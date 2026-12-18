# Video script: Cram Less to Fit More

The script for the recorded presentation, written for a general audience. It
explains the five training conditions as five ways to study flashcards.

- **Recording:** <https://www.youtube.com/watch?v=CYPptjJ3kvY>
- **Slides:** [`presentation.pptx`](presentation.pptx). Each slide's speaker
  notes hold its part of this script.

Spoken text is plain paragraphs. Lines in brackets are cues for slides and the
demo, and aren't read aloud. At about 140 words per minute, the spoken text
runs about 12 minutes. To present the demo live, start it with
`python demo/app.py` and open <http://127.0.0.1:7860> in a browser tab.

## 1. Purpose (0:00 to 2:30)

[Slide: cover page.]

Hi, I'm Silas Raye, and this is my final project for DS 5690. It's about
cramming: what happens when you ask a language model to memorize more facts
than it has room for. Studying for an exam turns out to be a good way to think
about it, so I've set this presentation up like an exam.

[Slide: Question 1, how much can a model memorize?]

A language model stores what it learns in its parameters, the numbers inside
it that training adjusts. Researchers have measured how much those numbers can
hold: about 2 bits of information per parameter, if the model sees each fact
around a thousand times. You can think of it as a notebook with a fixed number
of pages.

Real data isn't spread evenly. A few facts show up constantly, like the topics
a teacher repeats in every class, and most facts show up only a handful of
times. This pattern is called a power law. A model trained the normal way
keeps rereading the facts it already knows, and it runs out of room before it
learns the rarer ones.

[Slide: Question 2, the paper's trick.]

My project builds on a 2026 paper called "Cram Less to Fit More," by Ye,
Feldman, and Talwar. Their fix is a rule called LossHF, which decides which
facts the model studies at each step. It works like sorting flashcards into
three piles. Cards the model already knows mostly get skipped. Cards that are
far too hard right now get skipped too. The model spends its time on the cards
it's close to getting right. To sort them, the rule checks how wrong the model
currently is on each card. That measure is called the loss.

On real Wikipedia facts, this rule let a small GPT-2 model memorize 1.3 times
as many facts, as many as a model more than ten times its size trained the
normal way.

[Slide: Question 3, why does it work?]

My instructor asked me to run new experiments rather than repeat the paper's,
so I asked why LossHF works. There are two possible answers. One is that
skipping cards is what helps, which means deleting data from training. The
other is that it's about where the model focuses: on the cards it's close to
learning, and away from the ones it can't learn yet. If focus is what matters,
you shouldn't need to throw any cards away. You could keep every card and
change how much attention each one gets.

## 2. Methods (2:30 to 5:30)

[Slide: the test, phonebook flashcards.]

To grade memorization exactly, I used made-up phonebook entries, the same way
the paper does. Each card has a random six-letter name on the front and a
random ten-digit phone number on the back. The numbers are random, so the
model can't work them out. It either memorized the number or it didn't.

The student is a tiny language model with about 400,000 parameters. By the
2-bit rule, it has room for about 24,000 of these cards. I gave it exactly
that many, then two times and four times that many, so that it had to cram.
Some cards came up far more often than others, following the power law.

[Slide: five study methods.]

Then I compared five study methods.

Method one is standard training: study the cards as they come up, all with
equal effort.

Method two is the paper's LossHF: skip what you know and what's too hard, and
study what you're close to.

Method three is focal loss. It's a popular rule from computer vision that
gives the most weight to the examples the model gets most wrong. As a study
habit, that's drilling your hardest cards.

Method four is inverse frequency weighting. It weights each card by how rarely
it comes up, so the rare cards get the most attention. People use it to keep a
model from ignoring rare categories. As a study habit, that's spending the
most time on material that will hardly ever be on the test.

Method five is my own: soft LossHF. It has the same preferences as LossHF, but
it keeps every card in the pile. Instead of skipping a card, it gives that card
very little attention.

If focus is what matters, methods three and four should do worse than
standard training, because they focus on the hardest and rarest cards. Method
five should do about as well as LossHF.

## 3. Evaluation (5:30 to 6:15)

After training, I quiz the model on every card and count how many phone
numbers it gets exactly right. I also measure how much computing each method
used, because LossHF does extra work to sort its cards. Every method got the
same model, the same cards, and the same number of study sessions. I ran the
main experiments twice, with different random starting points, and everything
ran on one graphics card in under 7 hours.

## 4. Results (6:15 to 9:00)

[Slide: report card, when the cards just fit.]

Here's the report card for the case where the cards just fit. LossHF
memorized about 12,700 cards. Standard training memorized about 6,500, so
LossHF got almost twice as many, and the two runs agreed to within 10 cards.

Drilling the hardest cards did worse than standard training, at about 4,700.
Focusing on the rarest cards memorized none at all, because the model spread
its attention over cards it could never finish. That's what the focus
explanation predicts. Soft LossHF memorized only about 3,700, so keeping every
card didn't match LossHF.

[Slide: bigger piles, more study sessions.]

I also noticed that the bigger piles didn't get enough study sessions. With
twice as many cards and the same number of sessions, each card came up only
half as often. So I reran the 2× and 4× piles with more sessions.

With twice as many cards as fit, LossHF memorized about 15,300 against 7,300
for standard training, more than twice as many. With four times as many, the
result reversed. LossHF fell behind standard training, and soft LossHF came
out on top, with about 9,900 against 7,850.

[Slide: which cards does LossHF learn?]

LossHF's extra cards come from the middle of the pile. It gets a little worse
on the most common cards, 86% against 95% for standard training. In exchange,
it learns far more of the middle cards, the ones seen a hundred to a thousand
times: 32% against 18%. The rare cards stay mostly unlearned, whatever the
method.

[Slide: sorting the cards costs time.]

LossHF's sorting costs extra computing. To pick each card it studies, it has to
quiz itself on many candidates first. With twice as many cards as fit, that
took 13 times the computing of standard training. With the same computing
budget, standard training wins by a lot: about 7,300 cards against 1,700 for
LossHF.

## 5. Demo (9:00 to 10:30)

[Demo: switch to the browser, tab "1. Weight explorer".]

This is the demo. The first tab shows how each method spreads its attention
across common and rare cards. This slider is LossHF's alpha setting, which
decides how much of the pile counts as not too hard. At 0.9, about 38% of the
cards are worth studying.

[Demo: drag the alpha slider to 0.5.]

At 0.5, only 1% are left. The model ends up studying only cards it already
knows, which is why LossHF stalled at that setting in my early tests.

[Demo: tab "2. Ask the models". Choose cell "beta1_r2_seed0_12000steps",
bucket "Middle", Random pick 3, then click Ask.]

The second tab quizzes the trained models. This is the pile with twice as many
cards as fit. I'll pick a card from the middle, one that came up about 300
times in training. LossHF gets the phone number exactly right, and the other
two methods get it wrong. The dots mark the wrong digits.

[Demo: switch the bucket to "Head", click Ask, then "Tail", click Ask.]

Every method gets this common card right, and every method gets this rare one
wrong, so the methods differ on the cards in the middle.

[Demo: tab "3. Results". Scroll through the figures.]

The last tab has all the result charts.

## 6. Discussion (10:30 to 12:00)

[Slide: why didn't method five work?]

On skipping versus focus, the answer is partly focus. The methods that drill
the hardest or rarest cards hurt, as the focus explanation predicts. But soft
LossHF has the same focus as LossHF, and it still fell well short when the
cards fit and when there were twice as many.

The likely reason is the size of the stack. LossHF throws out cards and keeps
refilling the stack until it has 4,096 cards worth studying. Soft LossHF keeps
the original stack of 4,096, but gives most of those cards almost no
attention. Only about 330 cards in each stack really count, so each session,
it studies about 12 times less. That means my test can't fully separate
skipping from focus. A fairer test would give soft LossHF a much bigger stack.

Why LossHF fell behind with four times the cards is less clear. My guess is
that the common cards it already knows crowd the stack, and that the alpha
setting I picked for the 2× pile doesn't suit the 4× pile. I haven't tested
that.

[Slide: the fine print.]

My model is tiny, with 400,000 parameters, while the paper went up to 1.4
billion. I ran each test twice, and in one setting with a milder power law,
the two runs disagreed a lot. I tuned the settings in one place and used them
everywhere. And no method filled the notebook: the best run reached about 64%
of the 2-bit limit.

## 7. Conclusions (12:00 to 12:45)

[Slide: answer key.]

Here's the answer key. Skipping cards the paper's way memorizes about twice as
many facts when there's too much to learn. Drilling the hardest or rarest
cards makes things worse. Keeping every card with the same preferences didn't
match LossHF, most likely because it ends up studying far fewer cards per
session. And with the same computing budget, standard training still wins.

The next experiment I'd run gives soft LossHF a stack big enough to match
LossHF's, which would show whether skipping matters.

[Slide: extra credit.]

The code, the results, and the demo are all in the GitHub repository on this
slide. Thanks for watching.

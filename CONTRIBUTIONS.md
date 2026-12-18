# Contributions

This is a solo project. Silas Raye owns every part of the investigation and is
responsible for its results.

## Work log

| Area | Owner | Notes |
| --- | --- | --- |
| Topic selection and experiment design | Silas Raye | See `docs/topic-selection.md`. |
| Data generation | Silas Raye | Synthetic phonebook facts in `src/cramless/data.py`. |
| Training and evaluation code | Silas Raye | Code in `src/cramless/`, with tests in `tests/`. |
| Running experiments (local GPU) | Silas Raye | All grids ran on one RTX 3080 Ti. |
| Analysis, figures, and write-up | Silas Raye | Results in `results/`; report in `README.md`. |
| Interactive demonstration | Silas Raye | Gradio app in `demo/`. |
| Recorded presentation | Silas Raye | [Video](https://www.youtube.com/watch?v=CYPptjJ3kvY); slides in `docs/presentation.pptx`. |

## Generative AI assistance

The instructor approved the use of generative AI for this project. Record each
use here so reviewers can see what the AI produced and what the author checked.

| Date | Tool | What it produced | How the author verified it |
| --- | --- | --- | --- |
| 2026-12-16 | Claude (Anthropic) | Repository scaffold, `docs/topic-selection.md` draft | Silas reviewed and edited the design document. |
| 2026-12-16 | Claude (Anthropic) | Experiment code (`src/cramless/`), tests, profiling, grid, analysis, and demo scripts | Silas reviewed the code and ran the tests. |
| 2026-12-16 | Claude Code (Opus 5.5) | Environment setup, test run, GPU profiling analysis (`results/profile/`), a 5-run xs check of learning rate and alpha, and the overnight settings: size xs, 6,000 steps, lr 3e-3, compile on, 1 worker, pilot alpha {0.8, 0.9, 0.95}. Raised the steps of `test_standard_training_memorizes_small_phonebook` from 600 to 1,000, because at 600 steps the test passed or failed by seed. | Silas reviewed the profiling report and approved the settings before launch. |
| 2026-12-17 | Claude Code (Opus 5.5) | Found that the main grid's 2x and 4x cells are undertrained at a fixed 6,000 steps (about 500 and 250 exposures per fact), and wrote the follow-up grids `configs/followup_r2.json` (12,000 steps) and `configs/followup_r4.json` (24,000 steps) for C1, C2 and C5 at beta 1. | Silas approved the follow-up on 2026-12-17. |
| 2026-12-17 | Claude Code (Opus 5.5) | Revised the figures in `scripts/analyze.py`: legends moved outside the plots, undertraining caption added, "All facts correct" line and alpha end labels removed. Ran the seed-1 follow-up. Drafted `README.md` as the project report and checked its numbers against `results/`. | Silas reviewed the figures and asked for these changes. |
| 2026-12-17 | Claude Code (Opus 5.5) | Exported 11 demo models, added `--label` to `scripts/export_demo.py`, set the demo's alpha slider to start at 0.9 and moved its legends below the plots, and wrote the README's "Run the demo" section. Checked that the demo models reproduce their recorded accuracy within 1.2% and that the README steps work from a fresh clone. | Silas ran the demo locally and asked for a clearer Results tab, which was then rebuilt. |
| 2026-12-17 | Claude Code (Opus 5.5) | Video script, first in technical language and then in a plain-language version that explains the five conditions as study methods (`docs/video-script.md`), and an exam-styled slide draft with the script as speaker notes. | Silas read both, asked for the plain-language rewrite, edited the slides, and recorded the video from them. |

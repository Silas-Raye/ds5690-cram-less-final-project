# Contributions

This is a solo project. Silas Raye owns every part of the investigation and is
responsible for its results.

## Work log

Update this table as the project proceeds. The course requires each member's
contributions to be documented in the repository.

| Area | Owner | Notes |
| --- | --- | --- |
| Topic selection and experiment design | Silas Raye | See `docs/topic-selection.md`. |
| Data generation | Silas Raye | |
| Training and evaluation code | Silas Raye | |
| Running experiments (local GPU) | Silas Raye | |
| Analysis, figures, and write-up | Silas Raye | |
| Interactive demonstration | Silas Raye | |
| Recorded presentation | Silas Raye | |

## Generative AI assistance

The instructor approved the use of generative AI for this project. Record each
use here so reviewers can see what the AI produced and what the author checked.

| Date | Tool | What it produced | How the author verified it |
| --- | --- | --- | --- |
| 2026-12-16 | Claude (Anthropic) | Repository scaffold, `docs/topic-selection.md` draft | |
| 2026-12-16 | Claude (Anthropic) | Experiment code (`src/cramless/`), tests, profiling, grid, analysis, and demo scripts | |
| 2026-12-16 | Claude Code (Opus 5.5) | Environment setup, test run, GPU profiling analysis (`results/profile/`), a 5-run xs check of learning rate and alpha, and the overnight settings: size xs, 6,000 steps, lr 3e-3, compile on, 1 worker, pilot alpha {0.8, 0.9, 0.95}. Raised the steps of `test_standard_training_memorizes_small_phonebook` from 600 to 1,000, because at 600 steps the test passed or failed by seed. | Silas reviewed the profiling report and approved the settings before launch. |
| 2026-12-17 | Claude Code (Opus 5.5) | Found that the main grid's 2x and 4x cells are undertrained at a fixed 6,000 steps (about 500 and 250 exposures per fact), and wrote the follow-up grids `configs/followup_r2.json` (12,000 steps) and `configs/followup_r4.json` (24,000 steps) for C1, C2 and C5 at beta 1. | Silas approved the follow-up on 2026-12-17. |
| 2026-12-17 | Claude Code (Opus 5.5) | Revised the figures in `scripts/analyze.py`: legends moved outside the plots, undertraining caption added, "All facts correct" line and alpha end labels removed. Ran the seed-1 follow-up. Drafted `README.md` as the project report and checked its numbers against `results/`. | |
| 2026-12-17 | Claude Code (Opus 5.5) | Exported 11 demo models, added `--label` to `scripts/export_demo.py`, set the demo's alpha slider to start at 0.9 and moved its legends below the plots, and wrote the README's "Run the demo" section. Checked that the demo models reproduce their recorded accuracy within 1.2% and that the README steps work from a fresh clone. | |

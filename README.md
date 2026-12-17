# Cram Less to Fit More: DS 5690 final project

This repository holds a DS 5690 (Generative AI) final project at Vanderbilt
University. The project runs new experiments around the claims in Ye, Feldman,
and Talwar (2026), *Cram Less to Fit More: Training Data Pruning Improves
Memorization of Facts*. The experiments must differ from the paper's own work.

**Status:** Profiling. The project tests whether loss *reweighting* can match
the paper's loss-based *pruning* (the five conditions in
[docs/topic-selection.md](docs/topic-selection.md)). The code for all
conditions is in `src/cramless/`. The next step is the GPU profiling batch.

**Author:** Silas Raye (solo project).

## Repository layout

The repository uses the following layout. Folders marked *planned* appear once
the project direction is final.

| Path | Contents |
| --- | --- |
| `README.md` | Project narrative and entry point (this file). |
| `docs/course/Final_Project_Requirements.html` | Course requirements for the final project. |
| `docs/topic-selection.md` | Comparison of candidate directions and the recommended experiment design. |
| `paper/` | Source paper PDF and citation details. |
| `scripts/fetch_paper.sh` | Downloads the source paper PDF from arXiv. |
| `references.bib` | BibTeX entries for the source paper and related work. |
| `CONTRIBUTIONS.md` | Who did what, including generative AI assistance. |
| `pyproject.toml` | Package definition and dependencies. |
| `src/cramless/` | Data generation, model, weighting methods, training, and evaluation. |
| `scripts/profile_gpu.py` | Profiling batch: speed, memory, learning check, concurrency. |
| `scripts/run_grid.py` | Runs an experiment grid; resumes after interruptions. |
| `scripts/analyze.py` | Turns a grid's runs into tables and figures. |
| `scripts/export_demo.py` | Copies trained models into the demo. |
| `scripts/build_space.sh` | Assembles a Hugging Face Space from the demo. |
| `configs/` | Grid definitions: `pilot_alpha.json`, `uniform.json`, `main.json`. |
| `demo/app.py` | Interactive Gradio demonstration. |
| `tests/` | Fast CPU checks for the code. |
| `results/` | Tables and figures, one folder per grid. |
| `runs/` | Raw run outputs and model weights (not committed). |

## Run the profiling batch

The profiling batch measures speed and memory on your GPU, then runs short
learning checks for each method. It takes about 15–25 minutes and shows a
progress bar for each phase.

1. Create a virtual environment and install the package:

   ```bash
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

3. Run the tests (about 15 seconds):

   ```bash
   python -m pytest -q tests
   ```

4. Run the profiler:

   ```bash
   python scripts/profile_gpu.py
   ```

5. Commit and push `results/profile/`, or paste
   `results/profile/profile_summary.md` into the chat.

To train a single run by hand, use the training module. For example:

```bash
python -m cramless.train --method losshf --size s --n-facts 96000 --beta 1.0 \
    --steps 10000 --out-dir runs/example
```

Run `python -m cramless.train --help` to list every option.

## Run the experiments

To run the whole pipeline unattended, for example overnight, use one command.
It runs the pilot, picks α, runs the uniform and main grids, and builds every
table and figure. Set `WORKERS` from the profiling results:

```bash
WORKERS=2 bash scripts/run_all.sh
```

To change a shared setting for every grid, add `SET`, for example
`SET="steps=8000 compile=true"`. The log goes to `runs/run_all.log`.

To run the steps one at a time instead, run the grids in the following order. Each grid skips runs that already have a
`final.json`, so you can stop and restart a grid at any time. Runs go in seed
order, so a stopped grid still has complete seed-0 results.

1. Choose the selection ratio α for C2 and C5:

   ```bash
   python scripts/run_grid.py configs/pilot_alpha.json
   python scripts/analyze.py runs/pilot_alpha
   ```

   Open `results/pilot_alpha/fig_alpha.png`, then set `alpha` for C2 and C5 in
   `configs/main.json` and `configs/uniform.json` to the best value for each.

2. Calibrate capacity on uniform facts:

   ```bash
   python scripts/run_grid.py configs/uniform.json
   ```

3. Run the main comparison. Set `--workers` from the profiling results:

   ```bash
   python scripts/run_grid.py configs/main.json --workers 2
   ```

4. Build the tables and figures:

   ```bash
   python scripts/analyze.py runs/uniform
   python scripts/analyze.py runs/main
   ```

5. Commit `results/`. Git ignores `runs/` because it holds model weights.

To preview a grid without training, add `--dry-run`. To change a shared setting
for one invocation, add `--set KEY=VALUE`, for example `--set steps=8000`.

## Run the demonstration

The demo has three tabs: a weight explorer, a probe that asks the trained
models about head, middle, and tail facts, and the result figures.

1. Copy models from one grid cell into the demo:

   ```bash
   python scripts/export_demo.py runs/main --beta 1 --ratio 2 --seed 0
   ```

2. Run it locally:

   ```bash
   pip install -e ".[demo]"
   python demo/app.py
   ```

3. Host it on Hugging Face Spaces. Create a Gradio Space with free CPU
   hardware at <https://huggingface.co/new-space>, then run:

   ```bash
   bash scripts/build_space.sh
   hf auth login
   hf upload YOUR_HF_USERNAME/cram-less-demo build/space . --repo-type space
   ```

## Set up the repository

These steps assume a Linux machine with `git` and the GitHub CLI (`gh`)
installed and signed in.

1. Unzip the scaffold and enter the folder:

   ```bash
   unzip ds5690-cram-less-final-project.zip
   cd ds5690-cram-less-final-project
   ```

2. Download the source paper into `paper/`:

   ```bash
   bash scripts/fetch_paper.sh
   ```

3. Create the first commit:

   ```bash
   git init -b main
   git add .
   git commit -m "Add project scaffold, requirements, and source paper"
   ```

4. Create a private GitHub repository and push:

   ```bash
   gh repo create ds5690-cram-less-final-project --private --source . --push
   ```

5. Before you submit, give the instructor and teaching assistant read access.
   Replace `USERNAME` with each person's GitHub user name:

   ```bash
   gh api -X PUT "repos/{owner}/ds5690-cram-less-final-project/collaborators/USERNAME" -f permission=pull
   ```

## Source paper

Ye, J., Feldman, V., and Talwar, K. (2026). Cram Less to Fit More: Training
Data Pruning Improves Memorization of Facts. *Proceedings of the 43rd
International Conference on Machine Learning*, PMLR 306:148262–148292.

- arXiv: <https://arxiv.org/abs/2604.08519>
- PMLR: <https://proceedings.mlr.press/v306/ye26e.html>

The arXiv version is distributed under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). This
repository includes an unmodified copy for noncommercial, educational use with
attribution. See [paper/README.md](paper/README.md).

## Contributions

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## License

Code in this repository uses the MIT License (see [LICENSE](LICENSE)). The
source paper and the course requirements page keep their own terms.

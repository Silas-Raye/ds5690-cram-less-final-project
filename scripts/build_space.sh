#!/usr/bin/env bash
# Assembles a Hugging Face Space (Gradio) in build/space/ from the demo,
# the cramless package, exported models, and the result figures.
#
# Usage:
#   bash scripts/build_space.sh
#   hf auth login
#   hf upload YOUR_HF_USERNAME/cram-less-demo build/space . --repo-type space
#
# Create the Space first at https://huggingface.co/new-space (SDK: Gradio,
# hardware: free CPU). Older installs use `huggingface-cli` instead of `hf`.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${root}/build/space"
rm -rf "${out}"
mkdir -p "${out}/results"

cp "${root}/demo/app.py" "${out}/app.py"
cp -r "${root}/src/cramless" "${out}/cramless"
find "${out}/cramless" -name '__pycache__' -prune -exec rm -rf {} +

if [[ -d "${root}/demo/models" ]]; then
  cp -r "${root}/demo/models" "${out}/models"
else
  echo "Warning: demo/models/ is missing. Run scripts/export_demo.py so the 'Ask the models' tab has models." >&2
fi

for grid in main followup_r2 followup_r4 pilot_alpha; do
  if compgen -G "${root}/results/${grid}/fig_*.png" > /dev/null; then
    mkdir -p "${out}/results/${grid}"
    cp "${root}"/results/${grid}/fig_*.png "${out}/results/${grid}/"
    cp "${root}/results/${grid}/summary.md" "${out}/results/${grid}/" 2>/dev/null || true
  else
    echo "Warning: results/${grid}/ has no figures. Run scripts/analyze.py runs/${grid} first." >&2
  fi
done

gradio_version="$(python -c 'import gradio; print(gradio.__version__)' 2>/dev/null || echo "5.0.0")"

cat > "${out}/requirements.txt" <<'EOF'
--extra-index-url https://download.pytorch.org/whl/cpu
torch
numpy
matplotlib
EOF

cat > "${out}/README.md" <<EOF
---
title: Cram Less or Weigh Less
emoji: 📒
colorFrom: blue
colorTo: pink
sdk: gradio
sdk_version: ${gradio_version}
app_file: app.py
pinned: false
license: mit
---

Interactive demo for a DS 5690 (Vanderbilt) final project that tests loss
reweighting against the loss-based data pruning of Ye, Feldman, and Talwar
(2026), *Cram Less to Fit More: Training Data Pruning Improves Memorization of
Facts*.

Code, results, and the full report: https://github.com/Silas-Raye/ds5690-cram-less-final-project
EOF

du -sh "${out}"
echo "Space folder ready: ${out}"

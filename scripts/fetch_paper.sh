#!/usr/bin/env bash
# Downloads the source paper (arXiv 2604.08519v1) into paper/.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${repo_root}/paper/Ye_Feldman_Talwar_2026_Cram_Less_to_Fit_More.pdf"
url="https://arxiv.org/pdf/2604.08519v1"

if [[ -s "${out}" ]]; then
  echo "Paper already present: ${out}"
  exit 0
fi

echo "Downloading ${url}"
curl --fail --location --silent --show-error --output "${out}" "${url}"

if ! head -c 5 "${out}" | grep -q '%PDF-'; then
  rm -f "${out}"
  echo "Download did not return a PDF. Open ${url} in a browser and save the file as ${out}." >&2
  exit 1
fi

echo "Saved ${out}"

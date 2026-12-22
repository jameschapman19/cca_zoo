#!/usr/bin/env bash
# Regenerate every benchmark result and figure. Resumes from results.jsonl;
# delete it to start over.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
pip_install="uv run --extra deep --extra tree --with tabicl==2.2.1 --with rdata --with h5py --with matplotlib --with pandas"
$pip_install python research/bench.py
rm -f research/extras.jsonl
$pip_install python research/extras.py
$pip_install python research/figures.py

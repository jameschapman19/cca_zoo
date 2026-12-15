# Imputation workloads

Every held-out row misses its own random cells; each task scores 16, 64 or 256
such rows against 64 or 256 context rows (23 tables, `evaluate_missing.py`).
Scores are nats per missing cell, as the median over tables of each scorer's
lead over the Gaussian copula. `summarise_missing.py` writes `summary.json` and
`missing.png`.

First pass, 256 held-out rows and 256 context rows:

| Scorer | Lead over copula | CPU s per task |
|---|---|---|
| chained TabPFN, refit per cell* | 0.27 | ~2,800 |
| kernel head (own body) | 0.16 | 0.3 |
| TabPFN marginals + kernel | 0.11 | 10 |
| anchored head (own body) | 0.09 | 0.2 |
| chained TabPFN, NaN (8 orders) | 0.04 (0.06) | 119 |
| TabPFN marginals + copula | 0.03 | 10 |

\* Refit was scored at 16 held-out rows in `results/missing`; it is placed here
through its per-table lead over the NaN chain there, and its cost scaled by
the number of missing cells.

The NaN chain's cost grows with the workload (33 to 119 s at 256 context rows)
while the joints stay under a second, and its densities move by 0.18 to 0.25
nats per missing cell between column orders. TabJoint is scored in a second
pass (`*_tabjoint*.json`), paired with these tasks by the copula's scores.

TabJoint pass (fine-tuned TabJoint from `results/tabjoint_gpu`), 256 held-out
rows and 256 context rows: +0.22 over the copula in 1.3 s per task, +0.24 as
a four-pass ensemble in 5.3 s, against +0.04 for the NaN chain in 119 s and
+0.27 for refit in about 2,800 s. Its cost stays flat as the workload grows.

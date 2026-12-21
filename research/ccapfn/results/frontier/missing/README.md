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
the number of missing cells. **This accuracy projection was wrong** (see the
third pass): it adds a gap measured on one set of tasks to a lead measured on
another. Measured on the same tasks at 16 held-out rows, refit leads the copula
by 0.37 at 256 context rows, not 0.27.

The NaN chain's cost grows with the workload (33 to 119 s at 256 context rows)
while the joints stay under a second, and its densities move by 0.18 to 0.25
nats per missing cell between column orders. TabJoint is scored in a second
pass (`*_tabjoint*.json`), paired with these tasks by the copula's scores.

TabJoint pass (fine-tuned TabJoint from `results/tabjoint_gpu`), 256 held-out
rows and 256 context rows: +0.22 over the copula in 1.3 s per task, +0.24 as
a four-pass ensemble in 5.3 s, against +0.04 for the NaN chain in 119 s and
+0.27 for refit in about 2,800 s. Its cost stays flat as the workload grows.

## Third pass: the cluster head

The cluster head (`results/tabjoint_longer/low64`) is scored on the same tasks;
the copula's scores match the first pass exactly. Refit's accuracy is now
reported only where it was measured, at 16 held-out rows on these same tasks.
Its accuracy per missing cell does not depend on the workload, so the figure's
left panel uses that workload. Its cost, which grows with the cells to fill,
is still scaled to the larger workloads.

| 16 held-out rows, 256 context rows | Lead over copula | CPU s per task |
|---|---|---|
| chained TabPFN, refit per cell | 0.366 | 171 |
| cluster head, 4 passes | 0.249 | 4.8 |
| first TabJoint, 4 passes | 0.208 | 5.1 |
| cluster head | 0.207 | 1.2 |
| chained TabPFN, NaN, 8 orders | 0.057 | 33 |
| chained TabPFN, NaN, 1 order | −0.009 | 33 |

At 64 context rows the order is the same: refit 0.315, cluster head 0.232,
first TabJoint 0.152, NaN chain 0.033 over 8 orders. At 256 held-out rows the
cluster head reaches 0.313 at an unchanged 5.1 s, while refit's cost scales to
about 2,800 s. Every scorer's median lead is higher at larger workloads, by
about 0.05; per-cell leads are right-skewed, so medians of small-sample means
sit low. Compare scorers within a workload, not across.

The chain run in several column orders, at the same number of TabPFN fits as
the joint, is far behind: averaging 8 orders lifts it from −0.009 to 0.057,
against 0.249 for the cluster head. Only refitting TabPFN for every missing
cell beats the joint, by 0.12 nats per cell, at 35 times its cost on 16 rows
and about 550 times on 256. The cluster head leads refit on 3 of 23 tables.

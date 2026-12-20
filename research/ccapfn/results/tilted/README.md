# TabCensus test 5: tilted clusters, and test 4

Design and pre-registered criteria A–E: `../../TABCENSUS.md`, test 5. The GPU
session ran `kaggle_tilted_gpu.py` at 6a56125: three arms on test 1's recipe
and task stream (2,893 updates, warm from v0's K = 1 checkpoint), differing in
the head alone. Test 4 (`kaggle_census_eval_real.py` at a6f9414, three CPU
shards in `../census/evalreal_*.json`) scored test 1's heads on the real
tables. `summarise.py` scores both and draws `tilted.png`.

A *tilted* cluster is a full-covariance Gaussian on normal scores, fitted by
EM with missing data; the network corrects its centre, per-column spread and
weight. *Independent-column* clusters (census64) are test 1's.

![test 5](tilted.png)

## Synthetic tables (64 fresh tasks per setting; gap to the truth, nats per cell)

| Model | All | Linear | Monotone | Flow | Minutes on a T4 |
|---|---|---|---|---|---|
| Gaussian copula | 0.197 | 0.061 | 0.225 | 0.305 | |
| 64 independent-column clusters, 3 EM rounds (census64) | 0.134 | 0.073 | 0.125 | 0.202 | 9 |
| same, 5 EM rounds (rounds5) | 0.134 | 0.073 | 0.125 | 0.203 | 9 |
| 16 tilted clusters | 0.107 | 0.049 | 0.105 | 0.166 | 9 |
| 64 tilted clusters | 0.105 | 0.048 | 0.104 | 0.164 | 12 |
| Anchored head | **0.104** | **0.048** | **0.103** | **0.162** | |

| Criterion | Result | |
|---|---|---|
| A. better tilted arm within 0.01 of anchored | 0.0013 behind | pass |
| B. better tilted arm beats census64 by 0.01 | by 0.028 | pass |
| C. five EM rounds beat three by 0.005 | 0.0002 worse | fail |
| D. tilted drift ≤ anchored's | 0.0044 against 0.0042 | fail, within noise |
| E. tilted16 within 0.005 of tilted64 | 0.0011 behind | pass |

Drift on this GPU run's tasks: anchored 0.0042, census64-like rounds5 0.0042,
tilted64 0.0044, tilted16 0.0058; test 1's CPU rerun measured anchored at
0.0036, so differences of 0.0005 are within run-to-run noise. Every model is
exactly self-consistent (order gap ≤ 0.0004).

## Real tables (23 OpenML-CTR23 tables, 8 columns, 32–256 rows)

Median per-table gain in joint log-likelihood over the Gaussian copula:

| Model | Median gain | Ahead of the copula on |
|---|---|---|
| Anchored head | +0.061 | 22 of 23 |
| 64 tilted clusters | +0.054 | 22 of 23 |
| 16 tilted clusters | +0.048 | 20 of 23 |
| 64 independent-column clusters | +0.040 | 15 of 23 |
| 256 independent-column clusters | +0.039 | 15 of 23 |
| 64, five EM rounds | +0.038 | 15 of 23 |
| plain EM, 64 clusters | +0.028 | 14 of 23 |

Tilted64 against anchored, table by table: median −0.003, ahead on 8 of 23,
with the largest gaps either way on diamonds (+0.10), naval propulsion
(+0.05), miami housing (−0.03) and fifa (−0.02).

## Decision

A passes, so by TABCENSUS.md's rules tilted clusters become the head and the
next step is the full version on TabPFN's body. More EM rounds do nothing (C),
so three stays. Sixteen tilted clusters are nearly as good as 64 on synthetic
tables but give up 0.006 on real ones; 64 is the default.

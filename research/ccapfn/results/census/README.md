# TabCensus tests 1–3

Design and pre-registered criteria: `../../TABCENSUS.md`. The GPU session ran
`kaggle_census_gpu.py` at a4f64fb; the real-table sweep ran
`kaggle_census_real.py` at 4cedeb4 as three CPU shards. The drift check
crashed on the T4 (`cholesky_solve` has no kernel for that GPU in Kaggle's
torch build) and was rerun on CPU from the downloaded checkpoints with the
same arguments. `summarise.py` scores everything and draws `census.png`.

Plain words: a *cluster* is one component of the mixture (TABCENSUS.md calls
it an atom). *Independent-column* clusters have a centre and a spread per
column and no correlation inside the cluster; *tilted* clusters carry a full
covariance.

![tests 1–3](census.png)

## Test 1: the trained models on synthetic tables

Mean gap to the true density over linear, monotone and flow tables at
32–256 rows (nats per cell, lower is better), 64 fresh tasks per setting:

| Model | All | Linear | Monotone | Flow |
|---|---|---|---|---|
| Gaussian copula | 0.197 | 0.061 | 0.225 | 0.305 |
| Plain EM, 64 clusters (em64) | 0.162 | 0.097 | 0.151 | 0.239 |
| Learned EM, 64 clusters (census64) | 0.133 | 0.073 | 0.125 | 0.202 |
| Learned EM, 256 clusters (census256) | 0.128 | 0.070 | 0.120 | 0.195 |
| Anchored head | **0.104** | **0.048** | **0.103** | **0.162** |

| Criterion | Result | |
|---|---|---|
| 1. census64 within 0.01 of anchored | 0.029 behind | **fail** |
| 2. census64 beats em64 by ≥ 0.005 | by 0.029 | pass |
| 3. census256 beats census64 by ≥ 0.005 | by 0.0050 | pass, on the line |
| 4. census64 drift ≤ anchored's | 0.0041 against 0.0036 | fail, by about the noise floor |
| 5. no collapse (effective clusters > 8) | 62.4 of 64 in use | pass |

All three cluster models are exactly self-consistent (order gap ≤ 0.0004
nats per cell, the same as the anchored head). Training had nearly
plateaued: census64's validation moved from 0.1316 to 0.1288 over its last
900 of 2,893 steps. The learned M-step closes 0.029 of plain EM's gap,
nearly as much as plain EM gains over the copula (0.035), but the gap to
anchored is largest on
linear tables (0.073 against 0.048), where the anchored head borrows each
row's tilt from its neighbours and independent-column clusters have to
build it from many small clusters.

Drift is the change in predictive density per cell when the model is given
k imagined rows drawn from itself instead of none (zero for an exact
Bayesian predictive), averaged over linear, monotone and flow tables at
32–128 rows, 16 tasks each. census64 drifts 0.0041, anchored 0.0036 and
census256 0.0009, against a re-run noise floor of 0.0002–0.0005 and a gain
of 0.030–0.033 from k real rows. So criterion 4 fails narrowly, and
census256 is the most coherent model we have measured: a quarter of
anchored's drift.

## Test 2: can independent-column clusters describe real tables?

EM fitted to up to 16,000 rows of each of the 23 OpenML-CTR23 tables, scored
on held-out rows as gain per cell over the Gaussian copula. The best
independent-column fit with at most 256 clusters beats the copula on the
median table: by 0.137 at up to 8 columns (23 tables) and by 0.165 on the 12
tables also cut at 16 columns. **Test 2 passes.** It fails on space_ga and
Moneyball at the narrow width, and grid_stability and
geographical_origin_of_music at the wide one.

But 4–16 tilted clusters beat the best independent-column fit with up to 256
on 15 of 23 tables (narrow) and 9 of 12 (wide), with a median gain of 0.216
and 0.200 over the copula.

## Test 3: the same fits on synthetic tables with known truth

With 16,000 rows, independent-column clusters bottom out at a gap of 0.046 to
the truth (4 columns) and 0.095 (8 columns), averaged over kinds. Tilted
clusters reach 0.027 and 0.052 with only 16 clusters, and get worse beyond
that as EM overfits. My earlier low-rank clusters (top eigenvectors only)
were no better than independent ones.

## Decision

TABCENSUS.md's rule for "test 2 passes, criterion 1 fails" is that the family
is fine and the network places clusters badly, so try more EM rounds or
longer training. Tests 2 and 3 qualify that: the family is fine in the sense
that it beats the copula, but tilted clusters reach the same accuracy with
about a tenth as many clusters, and the gap to anchored is concentrated where
tilt matters. The plateaued learning curve makes longer training alone an
unlikely fix.

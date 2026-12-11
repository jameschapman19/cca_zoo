# A causal prior that looks like real tables

The CCA prior draws every table from a few shared Gaussian factors that link the
two views, then warps or bends them. Real tables have structure that family
never produces: columns that are near-exact functions of others, noise that
changes size with other columns, non-monotone relations, right-skewed amounts,
and much stronger dependence. `scm.py` is a second prior built for the joint
heads, alongside the CCA prior rather than replacing it.

![how it works](how_it_works.png)

Each table is a random sparse directed acyclic graph over its columns, made in
a random topological order. Each column is its parents' typical value `f` (a
line, sinusoid-plus-quadratic per parent, or a small random network of all of
them, mixed with random weights that favour the line 3 to 1), plus noise of
size `σ` relative to `f`'s spread, shifted per hidden group `o`, scaled by `h`
of the parents, and shaped by `e` (sinh-arcsinh: skewed, heavy- or light-
tailed; or a two-component mixture). Then, per column in half the tables, a
random monotone warp, tilted towards convex so columns skew right, and a random
scale and shift. The full specification is the docstring of `scm.py`.

Every step inverts, so each table's density is exact. `test_scm.py` checks that
a column's conditional given the rest, and the first view's marginal,
integrate to one and put uniformly distributed mass below each sample, on grids
that resolve noise down to 1e-6 of a column's spread. Training and validation
need that exact density: the joint heads are trained and scored in nats over
the truth.

## Calibrated against real tables

`prior_coverage.py` measures the same six statistics on 144 cuts of the 23
OpenML-CTR23 tables (up to 8 continuous columns, 256 rows) and on 150 tables
from each prior at 8 columns:

![coverage](coverage.png)

| statistic (10th / 50th / 90th percentile) | real tables | CCA prior | causal prior |
|---|---|---|---|
| quantile skew per column | −0.20 / +0.10 / +0.51 | −0.39 / 0.00 / +0.38 | −0.41 / +0.05 / +0.54 |
| log tail ratio over a Gaussian's | −0.58 / −0.07 / +0.54 | −0.32 / −0.01 / +0.68 | −0.55 / −0.04 / +0.69 |
| log10(1 − R²) of a column from the rest | −2.23 / −0.45 / −0.01 | −0.43 / −0.13 / 0.00 | −2.40 / −0.93 / −0.05 |
| share of columns with R² above 0.99 | 12.1% | 0% | 16.3% |
| noise that varies: R² of the absolute residual | 0.00 / 0.02 / 0.26 | 0.00 / 0.00 / 0.08 | 0.00 / 0.03 / 0.29 |
| mean absolute rank correlation per table | 0.10 / 0.37 / 0.67 | 0.11 / 0.18 / 0.27 | 0.15 / 0.35 / 0.58 |

The first uncalibrated draft already beat the CCA prior on every statistic but
had real tables' dependence at half strength, a tenth of their near-
deterministic columns and no right skew. Denser graphs, less noise per edge, a
noise level shared by each table, more near-deterministic nodes, a stronger
pull towards linear mechanisms and the warp's tilt closed those gaps. What
remains: the causal prior's columns are a little more predictable than real
ones in the middle of the range (median R² of 0.88 against 0.64), and its most
dependent tables stop short of real tables' (0.58 against 0.67 mean rank
correlation at the 90th percentile). A prior should cover the data rather than
match it exactly, and it now covers every range.

## Training on it

`train_joint.py --causal 0.5` draws half of each batch from this prior and adds
causal tasks to validation. The joint heads' least component variance is now
1e-4 rather than 1e-3, so they can represent columns whose noise is 1% of their
spread; at the old floor no head could. Before any training on it, the ten-hour
anchored head is 1.53 nats per cell above the truth on causal tasks, against
the copula's 1.70: near-deterministic columns make the true density far
sharper than anything either has learned. The ten-hour run on the mix is the
Kaggle CPU kernel ccapfn-causal-cpu (`kaggle_joint_cpu.py`, `RUN = "causal"`).

Reproduce: `python prior_coverage.py results/causal_prior`,
`python draw_causal_prior.py results/causal_prior/how_it_works.png`,
`python -m pytest test_scm.py`.

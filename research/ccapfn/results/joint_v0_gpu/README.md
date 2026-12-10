# Joint head, version 0: quick GPU run

Two runs on Kaggle's 2×T4 (script `kaggle_joint_gpu.py`, code at 814bc39), one
per GPU, 68 training minutes each, warm-started from the 12-layer CCAPFN body
(`results/tpu12/ccapfn.pt`): K=1 (10,043 steps) and K=4 (9,959 steps) mixture
components, rank 16, widths 4 and 8 per view, 32–256 context rows, joint NLL
only. `train_log_k*.json` are the training logs; `evaluation.json` is
`evaluate_joint.py` on the final checkpoints, 64 tasks per cell (seed 2468).
The checkpoints stay in the Kaggle run's output.

Excess is nats per cell above each task's exact density, averaged over view
widths. Lead is nats per predicted cell above the cross-validated Gaussian
copula fitted to the same context; positive means the model is better.

## Against the pass criteria

| Criterion | Result | |
|---|---|---|
| Consistency gap < 1e-4 nats | 3.3e-5 (K=1), 2.5e-5 (K=4) | pass |
| K=1 beats the copula at 32 rows, linear and monotone | +0.022 and +0.153 | pass |
| K=1 within 0.01 nats/cell of the copula at 256 rows | −0.004 (linear), +0.092 (monotone) | pass |
| K=4 beats K=1 on flow by ≥ 0.02 | +0.003 to +0.006 | fail |

## What else it shows

- Overall excess: copula 0.193, K=1 0.112, K=4 0.108. Most of the lead on
  monotone and flow tasks is in the marginals: the model knows the prior's
  family of warps, which kernel-density marginals cannot learn from 32 rows.
- On linear tasks the conditional queries fall behind the copula as context
  grows: at 256 rows, −0.011 for view 2 given view 1 and −0.024 for one column
  given the rest, although whole rows are within 0.004. Joint NLL spends its
  effort on the whole row, not on any one conditional.
- K=4 puts weight on three components, but they overlap: their centres sit
  0.3–0.5 standard deviations apart on flow tasks, and the observed cells
  barely sharpen which one explains a query row (effective components 2.6
  before, 2.4 after). The mixture fattens the tails rather than bending the
  conditionals.
- Both runs were still improving slowly at 68 minutes.

## Room for the mixture

`mixture_ceiling.py` fits K-component mixtures directly to 12,000 rows from
each task's true density, after mapping each column to normal scores through
its empirical CDF, and scores 4,000 more (8 tasks per kind and width). With the
marginals exact, any gain from extra components is in the dependence structure.

| Kind | K = 2 | K = 4 | K = 8 | K = 16 |
|---|---|---|---|---|
| linear, monotone | ≤ 0 | ≤ 0 | ≤ 0 | ≤ 0 |
| flow, 4 columns per view | +0.021 | +0.031 | +0.039 | +0.041 |
| flow, 8 columns per view | +0.013 | +0.029 | +0.037 | +0.039 |

Gains are held-out nats per cell over K = 1, with standard errors of
0.004–0.013 across tasks. Linear and monotone dependence is exactly Gaussian, as
built, so extra components only overfit. On flow, four components have room
for about 0.03 nats per cell with unlimited data; the trained K = 4 model
gained 0.004–0.005, about a sixth of it. So the family is not the limit; the
network does not reach the best mixture. With 32–256 context rows the
attainable gain is below the unlimited-data figure, by an amount not measured
here.

An earlier version of this test used kernel-smoothed marginals. The prior's
piecewise-linear warps give marginal densities with jumps that smoothing
blurs, and extra components then patched the marginals: it showed gains on
monotone tasks, where none are possible. Rank-based marginals remove that.

Figures: `excess.png` (excess per kind), `leads.png` (lead per query, averaged
over kinds), `training.png` (validation excess against training minutes).
Regenerate with
`python plot_joint.py results/joint_v0_gpu/evaluation.json results/joint_v0_gpu K1=results/joint_v0_gpu/train_log_k1.json K4=results/joint_v0_gpu/train_log_k4.json`.

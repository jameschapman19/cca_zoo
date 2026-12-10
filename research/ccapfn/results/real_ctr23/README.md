# Joint heads on real tables (OpenML-CTR23)

Do the anchored head's gains on synthetic tasks (`results/anchored_cpu_allkinds/`)
carry over to real data, which doesn't come from our prior?

## Setup

The two checkpoints from the all-kinds CPU comparison, anchored K = 4 and the
column K = 1 control, with no further training, scored by `evaluate_real.py` on
the 35-table OpenML-CTR23 regression suite.

- Each table keeps its continuous-looking numeric columns (at least 50 distinct
  values, none over 5% of rows), less OpenML's ignored and row-id columns and
  rank copies of earlier columns (|Spearman| > 0.999), standardised. 23 tables
  keep at least four columns and are used at width 4 (2 to 4 columns per view);
  the 10 with at least ten are also used at width 8 (5 to 8 per view).
- A task draws random columns, splits them into two views, and draws random
  context rows (32 to 256) and 256 held-out rows. 64 tasks per table, width and
  context size.
- Real tables have no known density, so each model is scored by its held-out
  log-likelihood minus the cross-validated copula's: the difference between
  their KL divergences from the truth. Positive is better.

## Results

![Median lead over the copula](leads.png)

![Each table at 256 rows](tables.png)

Lead over the copula at width 4, median over 23 tables, nats per cell, with the
number of tables where the model is ahead:

| context rows | anchored, whole rows | control, whole rows | anchored, view 2 \| view 1 | control, view 2 \| view 1 | anchored, one column | control, one column |
|---|---|---|---|---|---|---|
| 32 | +0.064 (18) | +0.057 (18) | +0.067 (18) | +0.050 (18) | +0.075 (18) | +0.042 (17) |
| 64 | +0.055 (21) | +0.036 (17) | +0.063 (21) | +0.027 (17) | +0.065 (21) | +0.014 (14) |
| 128 | +0.055 (22) | +0.031 (16) | +0.064 (22) | +0.012 (15) | +0.081 (22) | +0.005 (12) |
| 256 | +0.061 (22) | +0.017 (13) | +0.084 (22) | +0.011 (13) | +0.085 (22) | −0.003 (11) |

- At 256 rows the anchored head is ahead of the copula on 22 of 23 tables,
  every one by more than two standard errors, and ahead of the control on all 23.
- The synthetic scaling result carries over. The anchored head's lead holds or
  grows with rows; the control's shrinks to nothing, as the copula catches up
  with a covariance the control can't refine.
- At width 8, 256 rows: the anchored head leads the copula on 9 of 10 tables
  (median +0.069), the control on 2 (median −0.067).
- The exception is naval_propulsion_plant (−0.04 at width 4, −0.11 at width 8;
  the control loses 0.8 to 1.0). Its columns are near-deterministic functions of
  a few settings, so rows lie close to a curve. The prior never makes data like
  that, and the head's noise floor stops it concentrating enough.
- The small-context weakness at width 8 shows again: pumadyn32nh at 32 rows
  (−0.027).

The copula is a strong classical baseline but not the best density estimator
available; this shows the prior transfers, not that the head is state of the art.

## Reproduce

```
python evaluate_real.py --model anchored=arm_anchored/joint.pt \
    --model ctrlK1=arm_k1/joint.pt --tasks 64 --out eval
python plot_real.py eval/evaluation.json leads.png tables.png
```

# Ten hours on the causal prior

This run continues the ten-hour anchored head (`results/kaggle_cpu_10h/anchored.pt`, K = 4, its own CCAPFN body) on a half-and-half mix of the CCA prior and the causal prior (`scm.py`). It ran for ten hours on a Kaggle CPU with seed 5: 16,114 steps after the warm start's 12,390. The result is `causal.pt`, with training log `train_log.json`.

Both models were scored on the same tasks, with their forwards seeded per task chunk:

- **Synthetic tasks** (`evaluation.json`): `evaluate_joint.py`, 64 tasks per cell, 64 held-out rows.
- **Real tables** (`real_evaluation.json`): `evaluate_real.py` on the 23 OpenML-CTR23 tables, 16 tasks per cell, 64 held-out rows. These tasks match `results/real_baselines`, so the scores pair with chained TabPFN's.

The plot `causal_vs_anchored.png` comes from `summarise.py`.

![causal prior against the anchored head](causal_vs_anchored.png)

## Synthetic tasks

Excess over the true density is in nats per cell, on whole rows, averaged over widths and context sizes.

| Kind | Anchored head | Causal-prior run |
|---|---|---|
| linear | 0.045 | 0.048 |
| monotone | 0.100 | 0.106 |
| flow | 0.152 | 0.155 |
| causal | 1.504 | 1.288 |

Causal tasks improve by 0.15–0.25 at every context size, a 14% cut. The three CCA kinds get 0.003–0.006 worse, a cost of 3–7% for spending half the training on another prior. Causal tasks are still far from solved. Their excess of about 1.3 comes from near-deterministic relations that make the true density very sharp. The head's Gaussian components can only approximate that, however much they're trained.

Consistency holds for both models: the largest gap between a marginal computed two ways is 5e-5 nats.

## Real tables

On whole rows, as the per-table mean over settings, the causal-prior run beats the anchored head on 16 of the 23 tables. Its median lead over the classical copula rises from 0.059 to 0.084 nats per cell. View 2 given view 1 rises from 0.062 to 0.116, and one column from the rest from 0.077 to 0.168.

The gains are where the coverage check said the old prior was missing something:

| Table | Gain |
|---|---|
| naval_propulsion_plant | +0.66 |
| miami_housing | +0.28 |
| superconductivity | +0.15 |
| diamonds | +0.14 |
| video_transcoding | +0.07 |
| forest_fires | +0.07 |

These are the tables with near-deterministic or heavily discrete columns. The losses are small, 0.01–0.03, on tables the CCA prior already fitted well: california_housing, pumadyn32nh, wave_energy, kin8nm and Moneyball. It still beats the copula on 22 of the 23 tables. The exception is pumadyn32nh, where they tie at −0.002.

Chained TabPFN's median lead per table falls from 0.137 over the anchored head to 0.124 over this run. That's the statistic `results/tabjoint_gpu/DESIGN.md` uses as its main measure.

## What it means

Broadening the prior towards real tables' structure pays off on exactly the tables it targets, and costs little elsewhere. That supports training the TabJoint GPU run on the same half-and-half mix, which its launcher already does. The rest of the gap to TabPFN is mostly on the same few tables: naval still trails by 1.19 and video_transcoding by 1.62. That points at the head's family rather than the prior. A Gaussian mixture on normal scores can't concentrate along a curve, however well it's trained.

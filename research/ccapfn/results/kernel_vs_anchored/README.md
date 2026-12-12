# Kernel head against anchored head

![Kernel against anchored](kernel_vs_anchored.png)

**Setup.** Two heads on the same CCAPFN body, trained the same way: warm-started from `joint_gpu/run_k1`, 70 minutes on CPU, seed 0, half CCA and half causal tasks, context rows 32–256, 4 or 8 columns per view. The anchored head is a 4-component Gaussian mixture fitted by two exact EM steps. The kernel head puts one Gaussian on every context row's normal scores, with a covariance the network shapes per row (manifold Parzen windows). Both give one exact joint per table. `kernel.pt` is the kernel head's checkpoint.

## Synthetic grid (`synthetic.json`)

64 tasks per setting, 64 held-out rows, excess over the true density in nats per cell on whole rows.

| Kind | Anchored | Kernel |
|---|---|---|
| Linear, monotone, flow (mean) | 0.112 | 0.111 |
| Causal, 32 rows | 1.496 | 1.405 |
| Causal, 256 rows | 1.161 | 0.938 |
| Grid mean | 0.415 | 0.377 |

The heads tie on the CCA-type tasks. On causal tasks the kernel head's lead grows with the context, from 0.09 at 32 rows to 0.22 at 256: each extra row is another kernel, so the density's resolution grows with the data, while four components cannot. The kernel head wins 24 of 32 settings. Both heads' consistency gaps are numerical (anchored 3.9e-4, kernel 2.0e-4).

## Real tables (`real.json`)

The 23 OpenML-CTR23 tables, 16 tasks per setting, 64 held-out rows, the same tasks as `results/real_baselines`, so every score pairs with chained TabPFN's.

The kernel head beats the anchored head on 17 of 23 tables and in 105 of 132 settings, 79 of them by more than two standard errors. The gains are largest where dependence is local or near-deterministic: naval propulsion +0.23 nats per cell, video transcoding +0.20, miami housing +0.17, superconductivity +0.15. It loses by 0.01–0.015 on Moneyball, fifa, white wine and space_ga, small or near-Gaussian tables where pooling a few covariances over many rows is the better estimate.

Chained TabPFN's lead on whole rows:

| Model | Median over tables | Mean |
|---|---|---|
| Anchored, 70 min | 0.150 | 0.306 |
| Kernel, 70 min | 0.148 | 0.257 |
| Anchored, 10 h | 0.138 | 0.352 |
| Anchored + causal prior, 10 h more | 0.124 | 0.290 |

After 70 minutes the kernel head already has a smaller mean gap than the model trained for twenty hours. The median hardly moves, because the typical table is near-Gaussian and both heads already fit it.

## Copying (`privacy.json`)

Each draw is scored by whether its nearest context row is nearer than its nearest holdout row; fresh rows from the table give one half. Mean over tables:

| Context rows | Fresh rows | Context + noise | Gaussian fit | Anchored | Kernel |
|---|---|---|---|---|---|
| 64 | 0.496 | 0.962 | 0.539 | 0.583 | 0.614 |
| 256 | 0.495 | 0.931 | 0.511 | 0.529 | 0.584 |

Neither head copies rows: near-exact copies are 0% and 0.03%, against 2.8% for fresh rows, since real tables repeat rows. The kernel head's draws sit closer to the context than the anchored head's, as a kernel estimate must, but far from a copier's.

## Decision

The kernel head is the main design. The anchored mixture becomes the ablation.

# TabJoint GPU run: design

Written before the run. Launcher: `kaggle_tabjoint_gpu.py`.

## Question

How much accuracy does an exactly consistent joint density give up against chained TabPFN, when both use TabPFN v2's pretrained network? And is the frozen network's representation what limits it?

## Model

TabJoint has three parts:

1. **Marginals.** Frozen TabPFN v2 gives each column's density as a bar distribution, so each column has a warp to normal scores.
2. **Cards.** TabPFN runs once over the context, with the context's leading principal component as its target, and its feature embedding of each cell (192 numbers) is that cell's card.
3. **Head.** An adapter (two row-and-column attention layers) passes the cards to the kernel head: one Gaussian per context row on the normal scores, with a centre and a covariance the network shapes per row. The head's conditionals are attention over context rows.

The result is one density per table, so every marginal and conditional is exact and the order gap is zero by construction. The network sees only the context. Discrete columns, found from the context alone, get interval probabilities on their lattice. Missing context cells are allowed.

## Why these choices

Each was tested before the run:

| Choice | Evidence |
|---|---|
| Kernel head, not the anchored mixture | Same body and 70 minutes of training: wins 17 of 23 real tables and 24 of 32 synthetic settings; its lead on causal tasks grows with the context. `results/kernel_vs_anchored` |
| One-pass cards | Matched 35-minute CPU runs against one pass per column; see the cards comparison in `results/tabjoint_cpu` |
| Half causal tasks | Ten hours on the causal prior improved 16 of 23 real tables. `results/causal_cpu_10h` |
| A quarter of tasks with discrete columns | 21 of 35 suite tables have discrete columns; without these tasks the head never sees a lattice |
| Missing cells in the context | Real tables have them; the missing-pattern benchmark scores them |
| Scored as a powered four-member ensemble | +0.014 nats per cell over one pass on whole rows, 15 of 16 settings; chained TabPFN ensembles too |
| Context rows 32–256 in training | The benchmarks score up to 256; extrapolation to 512 and 1,024 is checked separately |

## Arms

The two arms differ in one factor.

| | frozen | tuned |
|---|---|---|
| TabPFN making the cards | frozen | trainable copy, peak learning rate 1e-5 |
| TabPFN making the marginals | frozen | frozen (the same) |
| Adapter and head | peak learning rate 1e-3 | the same |

Both arms share everything else: the task stream (seed 0), 20,000 cells per step, fp16 autocast with the head in fp32, and 420 minutes on one T4 each, with snapshots at 60 and 180 minutes. The tuned arm takes fewer, costlier steps in the same time, and the snapshots show whether that matters.

**Why this factor.** TabPFN's cards were pretrained to serve one target column, so they may not carry the joint structure the head needs. Fine-tuning the copy that makes them tests that directly. The marginals come from the frozen original in both arms, so only the dependence model differs.

## What we know going in

Decomposition shards 0 and 1 cover 14 tables. Whole-row leads over the classical copula, in nats per cell, mean over settings:

| Table | Chained TabPFN | TabPFN marginals + Gaussian copula | Kernel head, own body, 70 min |
|---|---|---|---|
| Moneyball | 0.007 | −0.005 | −0.040 |
| QSAR fish toxicity | 0.060 | 0.004 | 0.047 |
| california housing | 0.320 | 0.064 | 0.110 |
| cpu activity | 0.462 | 0.355 | 0.326 |
| fifa | 0.093 | −0.013 | 0.009 |
| geographical origin of music | 0.084 | 0.047 | 0.055 |
| kin8nm | 0.075 | 0.062 | 0.031 |
| miami housing | 1.094 | 0.002 | 0.441 |
| naval propulsion plant | 1.941 | 0.023 | 0.953 |
| pumadyn32nh | 0.073 | 0.075 | 0.012 |
| red wine | 0.084 | 0.040 | 0.069 |
| superconductivity | 0.809 | 0.149 | 0.418 |
| wave energy | 0.166 | 0.132 | 0.076 |
| white wine | 0.092 | 0.021 | 0.053 |

The two halves win on different tables. TabPFN's marginals carry cpu activity, kin8nm, pumadyn and wave energy, where our own body's warps are weaker. Our kernel head's dependence carries QSAR, california, miami, naval, superconductivity and white wine, where a Gaussian copula on TabPFN's marginals recovers almost nothing. Taking the better of the two per table, chained TabPFN's median lead on these 14 tables is 0.037; against either alone it's 0.064–0.073. TabJoint has both halves, so a median near 0.04–0.06 is a fair expectation. That per-table maximum is optimistic, because it picks the winner after the fact.

## Endpoints

All comparisons are paired task by task. Real-table tasks are seeded by table, width and context size, identically to `results/real_baselines` and the decomposition shards. Missing-pattern and discrete tasks match their baseline shards.

**Primary.** Chained TabPFN's lead over TabJoint (powered four-member ensemble) on whole rows, in nats per cell. It's the median over the 23 tables of each table's mean over its settings (up to 2 widths × 4 context sizes), the same statistic as in `results/real_baselines/README.md`. Our best model so far trails by 0.124 (anchored head, 20 hours) on it; the 70-minute kernel head by 0.148.

Each arm gets its own primary score. The headline arm is the one with the lower synthetic validation excess at the end of training, chosen on synthetic tasks, not on the real tables.

| Primary lead | Reading | Next step |
|---|---|---|
| ≤ 0.05 | Consistency is nearly free at TabPFN's scale | Write up |
| 0.05–0.15 | A modest, measured price | The case rests on missing patterns, discrete columns and exact derived quantities |
| > 0.15 | TabPFN's features don't transfer to the joint | Fine-tune further or train the body on the joint prior |

**Secondary.**

1. **Tuned against frozen.** Paired, per table. Fine-tuning matters if the tuned arm wins by more than two standard errors on most tables. The 60 and 180-minute snapshots separate "fewer steps" from "worse".
2. **Attribution.** TabJoint against TabPFN marginals plus a Gaussian copula (decomposition shards). The marginals are identical, so this measures the dependence model alone: on each table where chained TabPFN leads that copula by more than 0.05, the fraction of the gap TabJoint closes.
3. **Ensemble gain.** The ensemble against one pass, expected about 0.01–0.02.
4. **Missing patterns.** Accuracy per missing cell against seconds per task, compared with chained TabPFN refitted per cell and with chained TabPFN taking unknowns as NaN. TabJoint earns its place if it beats NaN, which costs about the same, and comes within 0.05 of refit at a tenth of refit's compute or less.
5. **Discrete columns.** Log probability per discrete cell against chained TabPFN's level probabilities, on the 30 tables that keep discrete columns.
6. **Synthetic grid.** Excess over the true density, against the 70-minute kernel head's 0.377 grid mean, with causal tasks reported separately.
7. **Copying.** The share of draws nearer the context than a holdout, against the own-body kernel head's 0.584 at 256 rows; near-exact copies should stay near zero.
8. **Consistency check.** The integral gap should be about 1e-4 or less. That's a sanity check, not a result.

**Expected failures.** Named in advance: naval propulsion plant, video transcoding, miami housing and superconductivity, where chained TabPFN leads every model of ours by 0.4–1.4. They stay in the primary median and are reported per table.

## Schedule and checks

1. **Smoke run, about 50 minutes.** Each arm trains for 6 minutes, then every stage runs on one or two tables and a few tasks. Pass requires every stage to exit 0 on both arms, the tuned arm's peak memory under 14 GB per T4, and both arms' step rates recorded. The stage times set the full run's scoring budget.
2. **Full run, pushed as soon as the smoke run passes.** 420 minutes of training, then scoring in order of priority: real tables, missing patterns, synthetic grid, discrete columns, copying, snapshots. Every stage stops at 11.5 hours, inside Kaggle's 12-hour limit, so outputs are saved even if the last stages don't finish.

# TabJoint GPU run: design

Written before the run. Launcher: `kaggle_tabjoint_gpu.py`.

## Question

How much accuracy does an exactly consistent joint density give up against chained TabPFN, when both use TabPFN v2's pretrained network? And is the frozen network's representation what limits it?

## Model

TabJoint has three parts:

1. **Marginals.** Frozen TabPFN v2 gives each column's density as a bar distribution, so each column has a warp to normal scores.
2. **Cards.** TabPFN runs once with each column as the target and the others as features. Its per-cell embeddings (192 numbers per cell) are the cards.
3. **Head.** An adapter (two row-and-column attention layers) passes the cards to the anchored head: a Gaussian mixture with 16 components on the normal scores. Two exact EM steps fit it on the context. The cards set each row's shares and the shrinkage.

The result is one density per table, so every marginal and conditional is exact and the order gap is zero by construction. The network sees only the context.

## Arms

The two arms differ in one factor.

| | frozen | tuned |
|---|---|---|
| TabPFN making the cards | frozen | trainable copy, peak learning rate 1e-5 |
| TabPFN making the marginals | frozen | frozen (the same) |
| Adapter and head | peak learning rate 1e-3 | the same |

Both arms share everything else:

- **Components:** 16.
- **Task stream:** seed 0, half CCA prior and half causal prior.
- **Step size:** 20,000 cells per step.
- **Precision:** fp16 autocast.
- **Budget:** 450 minutes on one T4 each, with snapshots at 60 and 180 minutes.

The tuned arm takes fewer, costlier steps in the same time, and the snapshots show whether that matters.

**Why this factor.** The main risk is that TabPFN's cards were pretrained to serve one target column, so they may not carry the joint structure the head needs. Fine-tuning the copy that makes them tests that directly. Because the marginals come from the frozen original in both arms, the two arms' marginals are identical and only the dependence model differs.

## What we know going in

Decomposition shard 0 covers 5 tables. Its whole-row leads over the classical copula, in nats per cell at 256 context rows, are:

| Table | Chained TabPFN | TabPFN marginals + Gaussian copula | + kernel mixture | Our anchored head (own body) |
|---|---|---|---|---|
| Moneyball | 0.005 | −0.001 | −0.030 | 0.008 |
| pumadyn32nh | 0.07–0.08 | 0.07 | −0.04–0.02 | 0.04–0.06 |
| wave_energy | 0.20–0.23 | 0.15–0.16 | 0.14–0.15 | 0.09 |
| california_housing | 0.33 | 0.08 | 0.12 | 0.11 |
| miami_housing | 1.57–1.72 | 0.00 | 0.33–0.39 | 0.04–0.05 |

Where a table has two values, they're for 4 and 8 columns per view.

On three of these five tables, TabPFN's marginals plus a plain Gaussian copula recover 70–100% of chained TabPFN's lead. The rest of TabPFN's advantage sits in a few tables whose dependence is sharply non-Gaussian: geography in the two housing tables, and near-deterministic or discrete columns. A Gaussian mixture on normal scores can only partly represent that.

So we expect TabJoint to come close to chained TabPFN on most tables and to lose heavily on a handful. The median is the honest summary. The mean will be dominated by those few tables.

## Endpoints

All comparisons are paired task by task. Real-table tasks are seeded by table, width and context size, identically to `results/real_baselines` and the decomposition shards. Missing-pattern tasks match the `evaluate_missing` shards.

**Primary.** Chained TabPFN's lead over TabJoint on whole rows, in nats per cell. It's the median over the 23 tables of each table's mean over its settings (up to 2 widths × 4 context sizes), the same statistic as in `results/real_baselines/README.md`. On it, our anchored head with its own body currently trails by 0.138.

Each arm gets its own primary score. The headline arm is the one with the lower synthetic validation excess at the end of training. That's chosen on synthetic tasks, not on the real tables.

| Primary lead | Reading | Next step |
|---|---|---|
| ≤ 0.05 | Consistency is nearly free at TabPFN's scale | Write up |
| 0.05–0.15 | A modest, measured price | The case rests on the missing-pattern benchmark and exact derived quantities |
| > 0.15 | The head's family is the bottleneck, not training | Richer head (more components, per-component warps, circuits) before more compute |

**Secondary.**

1. **Tuned against frozen.** Paired, per table. Fine-tuning matters if the tuned arm wins by more than two standard errors on most tables. The 60 and 180-minute snapshots separate "fewer steps" from "worse".
2. **Attribution.** TabJoint against TabPFN marginals plus a Gaussian copula. The marginals are identical, so this measures the dependence model alone. On each table where chained TabPFN leads that copula by more than 0.05, we compute the fraction of that dependence gap TabJoint closes: (TabJoint − copula) / (chained − copula). This needs decomposition shards 1 and 2.
3. **Missing patterns.** Accuracy per missing cell against seconds per task, compared with chained TabPFN refitted per cell and with chained TabPFN taking unknowns as NaN. TabJoint earns its place if it beats NaN, which costs about the same, and comes within 0.05 of refit at a tenth of refit's compute or less. We also report the chained variants' order gaps.
4. **Synthetic grid.** Excess over the true density, against our anchored head's 0.102 and the oracle floor of 0.031, with causal tasks reported separately.
5. **Consistency check.** The integral gap should be about 1e-4 or less. That's a sanity check, not a result.

**Expected failures.** We name these in advance: naval_propulsion_plant, video_transcoding, miami_housing and superconductivity. These are the tables with discrete or near-deterministic columns where chained TabPFN already leads by 0.7–1.9. They stay in the primary median and are reported per table.

## Schedule and checks

1. **Smoke run, 00:05 UTC Saturday, about 30 minutes.** Each arm trains for 6 minutes, then every evaluation runs on one table and two tasks. Pass requires three things: the tuned arm's peak memory stays under 14 GB per T4, both arms' step rates are recorded, and every stage exits 0. If the tuned arm runs out of memory, halve `TRAINED_CELLS` and rerun the smoke run.
2. **Full run, pushed as soon as the smoke run passes.** About 7.5 hours of training and roughly 2 hours of scoring, inside Kaggle's 12-hour session limit.

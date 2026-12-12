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
| Kernel settings follow power laws in the number of context rows | Neutral at 32–256 rows; better on causal tasks at 512 and 1,024 (about 0.04 nats per cell at 1,024). `results/kernel_rates` |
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

**Whole rows and conditionals** (`results/decomposition`, all 23 tables). Chained TabPFN leads the copula by a median 0.27 nats per cell on whole rows. Swapping TabPFN's marginals into the copula recovers only 0.03 of that, so most of TabPFN's lead is in its dependence model. The best consistent model per table, of TabPFN marginals with a copula, TabPFN marginals with a kernel, and our own-body kernel head, trails chained TabPFN by a median 0.142 on whole rows and 0.224 on view 2 given view 1. Our kernel head is that best model on 15 of 23 tables, so a learned dependence model is worth more than TabPFN's marginals.

An earlier reading from the first 14 tables put that median at 0.037. Those were mostly easy tables; the last 9 are where chained TabPFN leads most.

**Missing patterns** (`results/missing`). Refitting TabPFN for every missing cell leads our 10-hour anchored head by a median 0.15 nats per missing cell at 64 rows and 0.22 at 256, at about 1,000 times the compute. TabPFN with unknowns as NaN, at roughly TabJoint's cost, trails the copula and has an order gap of 0.22–0.24.

**Expectation.** TabJoint has TabPFN's marginals and a trained dependence model on TabPFN's cards, so it should beat the best of those three per table: a primary lead of about 0.08–0.14 on whole rows. Below 0.08 would mean TabPFN's cards carry most of what its chained conditionals know.

## Endpoints

All comparisons are paired task by task. Real-table tasks are seeded by table, width and context size, identically to `results/real_baselines` and the decomposition shards. Missing-pattern and discrete tasks match their baseline shards.

**Primary.** Chained TabPFN's lead over TabJoint (powered four-member ensemble) on whole rows, in nats per cell. It's the median over the 23 tables of each table's mean over its settings (up to 2 widths × 4 context sizes), the same statistic as in `results/real_baselines/README.md`. Our best model so far trails by 0.124 (anchored head, 20 hours) on it; the 70-minute kernel head by 0.148; the best consistent model per table by 0.142.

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

**Expected failures.** Named in advance: video transcoding, naval propulsion plant, miami housing, forest fires, superconductivity and diamonds, where chained TabPFN leads every consistent model by 0.26–1.36 on whole rows. They stay in the primary median and are reported per table.

## Schedule and checks

1. **Smoke run, about 50 minutes.** Each arm trains for 6 minutes, then every stage runs on one or two tables and a few tasks. Pass requires every stage to exit 0 on both arms, the tuned arm's peak memory under 14 GB per T4, and both arms' step rates recorded. The stage times set the full run's scoring budget.

   What the smoke runs found so far:

   - **Run 1:** failed at the first update. Kaggle's current image ships PyTorch built for CUDA 13, which has no kernels for the T4. The launcher now installs the CUDA 12.8 build of the same PyTorch version and, before training, runs every linear-algebra and special-function operation the head uses on each GPU.
   - **Run 2:** the frozen arm passed every stage: about 80 steps a minute, peak memory 0.66 GB, validation excess 0.467 falling to 0.412 in 476 steps, each scoring stage under a minute on the smoke subset. The tuned arm ran out of T4 memory within its first ten steps.
   - **Run 3:** the same, with the tuned arm's batches backpropagated in 4,000-cell slices. The frozen arm passed again (76 steps a minute, at most 0.64 GB at every shape).
   - **The cause** was a leak, found on CPU by counting live tensors after each step. TabJoint reads TabPFN's last block through a forward hook. When gradients flow, that pass sits inside a checkpoint, and PyTorch stops a checkpoint's recompute early by raising, so the hook was never removed: every step left hooks that kept appending block outputs, with their graphs. A separate GPU probe measured one tuned update at 0.2–0.7 GB for every shape. With the hook removed in a `finally`, live memory stays flat across steps, and the tuned arm takes whole batches like the frozen one. Only tuned training was affected; no tuned results existed.
   - **Run 4:** passed. Every stage exited 0 on both arms. The tuned arm trained at 38 steps a minute with peak memory at most 0.97 GB (at 256 rows × 4 columns), against the frozen arm's 68 steps a minute and 0.60 GB, so in 420 minutes the tuned arm makes about 16,000 updates and the frozen arm about 28,000. Validation excess after 6 minutes: tuned 0.459 → 0.425 in 227 steps, frozen 0.466 → 0.420 in 408. Scaling the smoke stage times to the full grid puts scoring at roughly 2.5 hours per arm, inside the 4 hours left after training.
2. **Full run, pushed as soon as the smoke run passes.** 420 minutes of training, then scoring in order of priority: real tables, missing patterns, synthetic grid, discrete columns, copying, snapshots. Every stage stops at 11.5 hours, inside Kaggle's 12-hour limit, so outputs are saved even if the last stages don't finish.

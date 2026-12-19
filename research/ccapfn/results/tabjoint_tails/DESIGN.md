# t-kernel head with the centre pull restored: design, fixed before the run

**Question.** Does putting back the centre pull keep the heavy-tail gains of `results/tabjoint_simple` while recovering the near-Gaussian tables it lost?

**Change against the simplified run.** One factor: `--head tails` is `--head simple` with each kernel's pull towards the table's centre restored. Same start (`results/tabjoint_gpu/tuned/joint.pt`), same task stream, learning rates, 420 minutes per seed on one T4 each, seeds 0 and 1. Against the control of `results/tabjoint_realistic` the head differs in three ways: t kernels with a learned tail weight, equal row weights, no learned row-count slopes.

**Primary measure.** Chained TabPFN's median whole-row lead over the four-pass ensemble, paired task by task, on 23 continuous and 30 discrete-kept tables, against the control (0.068 continuous, 0.160 discrete).

**Pass, decided on seed 0 and confirmed on seed 1:**
- the median lead falls on both benchmarks, by at least 0.01 on one;
- the hard tables (video transcoding, fps benchmark, airfoil, naval propulsion, energy efficiency) keep at least half of the simplified run's average gain of 0.117 on the discrete benchmark;
- the near-Gaussian tables the simplified run lost (pumadyn, grid stability, kin8nm) are within 0.01 of the control on average;
- the synthetic grid's excess over the truth is no more than 0.01 above the control's 0.361.

**Reported either way:** the mean lead, per-table changes against both the control and the simplified run, learned degrees of freedom per table, the 60- and 180-minute snapshots, and the seed-to-seed spread.

**If it passes,** this head becomes the default, and the next step is scoring it once on a fixed list of unseen tables outside CTR23. **If it fails,** the gains and losses don't combine, and the control head stays the default.

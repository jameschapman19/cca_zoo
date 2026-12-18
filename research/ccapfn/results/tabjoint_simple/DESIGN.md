# Simplified head with Student t kernels: design, fixed before the run

**Question.** Does the simplified kernel head with t kernels (`--head simple`, `results/ablation/MODEL.md`) narrow the gap to chained TabPFN on real tables when it is trained, as the headroom test's upper bound suggests?

**Change against the control.** One factor: the head. The control is `results/tabjoint_realistic/control`, which trained the full kernel head for 420 minutes from `results/tabjoint_gpu/tuned/joint.pt`. Both arms here start from the same checkpoint and train for the same 420 minutes on one T4 each. They use the same task stream (half CCA, half causal, a quarter with discrete columns, missing cells on) and the same learning rates (TabPFN copy 1e-5, the rest 1e-3). Relative to the control, the head:
- drops the centre pull, the learned row weights and the row-count slopes, each of which cost under 0.01 in the ablation;
- uses multivariate t kernels, with degrees of freedom read per table from the pooled column representations, starting at 28;
- learns per-column widths, which start at one. This was already true of the control's head, whose checkpoint predates them.

The arms differ only in seed: seed 0, matching the control, and seed 1. The difference between them is a noise floor for every comparison below.

**Primary measure.** Chained TabPFN's median lead on whole rows over the four-pass ensemble (the control's discrete results exist only for it), paired task by task: 16 tasks per setting, 23 continuous tables and 30 with discrete columns kept. The control's numbers come from its `real.json` and `discrete.json`.

**Pass, decided on seed 0 and confirmed on seed 1:**
- the median lead falls by at least 0.02 on one benchmark, and rises by no more than 0.01 on the other;
- the near-deterministic tables (video transcoding, fps benchmark, airfoil, naval propulsion, energy efficiency) improve on average;
- the synthetic grid's excess over the exact density rises by no more than 0.02.

**Reported either way:**
- the mean lead, and the single model on continuous tables;
- per-table changes;
- the learned degrees of freedom and per-column widths by table;
- the 60- and 180-minute snapshots;
- the seed-to-seed spread.

**If it passes,** the simplified head becomes the default, and the next step is scoring it once on tables outside CTR23 with a list fixed beforehand. **If it fails,** the headroom gain is not realisable by training on the current prior, and the head stays as the ablation left it.

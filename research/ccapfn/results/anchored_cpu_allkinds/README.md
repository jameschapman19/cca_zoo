# Row-anchored joint head, CPU test on every task kind

Does the anchored head's gain on flow tasks (`results/anchored_cpu/`) hold on
linear and monotone tasks, where extra mixture components can't help?

## Setup

Two arms, trained on the same seed and the same batches drawn from all three
task kinds, each warm-started from v0's K = 1 GPU checkpoint
(`results/joint_v0_gpu/`), 70 minutes on 2 CPU threads with an 8000-cell budget
per step:

- **anchored K = 4**: `train_joint.py --head anchored --components 4`, fixed
  orthogonal slots, 2893 steps.
- **control K = 1**: `train_joint.py --head columns --components 1`, 2926 steps.

`evaluate_joint.py` then scored both on 64 fresh tasks per cell (three kinds,
widths 4 and 8 per view, 32–256 context rows) against each task's exact density
and the cross-validated copula.

## Results

![Excess over the truth by kind](allkinds.png)

Gain of anchored K = 4 over control K = 1 on whole rows, in nats per cell
(positive is better):

| context rows | linear w4 | linear w8 | monotone w4 | monotone w8 | flow w4 | flow w8 |
|---|---|---|---|---|---|---|
| 32 | +0.004 | −0.004 | +0.004 | −0.007 | +0.006 | +0.004 |
| 64 | +0.006 | −0.002 | +0.012 | +0.008 | +0.009 | +0.020 |
| 128 | +0.009 | +0.011 | +0.013 | +0.021 | +0.016 | +0.030 |
| 256 | +0.010 | +0.015 | +0.018 | +0.027 | +0.019 | +0.040 |

- The gain holds on every kind and grows with rows. On linear tasks a mixture
  can't help even with unlimited data, so the gain there comes from how the head
  builds its covariance: an exact responsibility-weighted average over context
  rows with learned shrinkage, where the column head has the network write the
  covariance out. The control's linear excess flattens past 128 rows
  (0.092, 0.053, 0.039, 0.028); the anchored head's keeps falling
  (0.092, 0.051, 0.029, 0.015).
- The anchored head beats the copula in all 24 cells for whole rows, the second
  view given the first, and single columns. The control trails it on linear
  tasks from 128 rows, by up to 0.039 on single columns at 8 columns and 256 rows.
- Every loss is at 8 columns per view with 64 rows or fewer, worst on the second
  view given the first (−0.018, monotone, 32 rows): too few rows per covariance
  for the learned shrinkage.
- Single-column prediction gains most: up to +0.081 over the control (flow, w8,
  256 rows).
- Consistency gaps stay below 1e-4: anchored 3.9e-5, control 3.6e-5.

One seed at CPU scale; the TPU and Colab runs repeat the comparison at full size.

## Reproduce

`W` is v0's K = 1 checkpoint, from the Kaggle GPU run's `run_k1` output (not
committed; checkpoints are ignored).

```
W=run_k1/joint.pt
COMMON="--warm-joint $W --cells 8000 --minutes 70 --validate-every 400 --save-every 400 --checks 16"
python train_joint.py --head anchored --components 4 $COMMON --out arm_anchored
python train_joint.py --head columns --components 1 $COMMON --out arm_k1
python evaluate_joint.py --model anchored=arm_anchored/joint.pt --model ctrlK1=arm_k1/joint.pt --tasks 64 --out eval
python plot_allkinds.py eval/evaluation.json allkinds.png
```

## How close to the oracle

`oracle_floor.py` draws the same evaluation tasks and hands an oracle every
true nonlinear map (warps and couplings), so it only has to learn the
correlations: a normal-inverse-Wishart predictive in canonical coordinates,
centred on the true means and unit variances, with its strength tuned per cell
in hindsight. It is a generous reference, not a bound: it also knows the
canonical basis. `how_close.png` adds it to the all-kinds plot; the shaded band
is the anchored head's remaining excess over it.

At 128–256 rows on linear tasks the anchored head is at the oracle (within
0.003 nats per cell). On monotone tasks at 256 rows the oracle reaches
0.011–0.018 and the head 0.051–0.060: since K > 1 buys nothing there, the
remaining 0.04 is the cost of learning the warps. On flow tasks at 256 rows the
gap is 0.08–0.09, of which the mixture ceiling attributes at least 0.010 to
K = 4 itself (the K = 16 ceiling gain over K = 4 with unlimited rows).

Reproduce: `python oracle_floor.py oracle_floor.json` (seconds on one thread),
then `python plot_allkinds.py evaluation.json how_close.png --floor oracle_floor.json`.

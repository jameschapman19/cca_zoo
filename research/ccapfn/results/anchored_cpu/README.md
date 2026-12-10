# Row-anchored joint head, CPU test on flow tasks

Does anchoring the mixture's components to soft clusters of context rows let
four components capture the nonlinear structure that v0's column head missed?

## Setup

Two arms, trained on the same seed and the same batches, flow tasks only, each
warm-started from v0's K = 1 GPU checkpoint (`results/joint_v0_gpu/`), 70 minutes
on 2 CPU threads with an 8000-cell budget per step:

- **anchored K = 4**: `train_joint.py --head anchored --components 4 --kind flow`,
  2718 steps. The slots were learned in this run; they moved 1–3% from their
  random start, so the head now uses fixed orthogonal slots (d548409).
- **control K = 1**: the v0 column head with one component, 2759 steps. It
  separates the anchored head's gain from the extra flow training.

`evaluate_joint.py --kinds flow` then scored both, plus v0's K = 1 and K = 4,
on 64 fresh tasks per cell (widths 4 and 8 per view, 32–256 context rows),
against each task's exact density and the cross-validated copula.

## Results

Gain of anchored K = 4 over control K = 1, in nats per cell (positive is better):

| context rows | whole rows, w4 | whole rows, w8 | view 2 \| view 1, w4 | view 2 \| view 1, w8 |
|---|---|---|---|---|
| 32 | +0.004 | +0.003 | +0.006 | −0.013 |
| 64 | +0.012 | +0.014 | +0.013 | +0.001 |
| 128 | +0.016 | +0.030 | +0.018 | +0.030 |
| 256 | +0.021 | +0.035 | +0.029 | +0.038 |

- At 256 rows the whole-row gain averages 0.028, against 0.030 for the best
  four-component mixture given unlimited data (`results/joint_v0_gpu/mixture_ceiling.json`).
  v0's K = 4 gained 0.002–0.005 over its K = 1.
- Control K = 1 matches v0's K = 1, so the gain is the head's, not the training's.
- Consistency gaps stay below 1e-4: anchored 2.0e-5, control 7.2e-5.
- Single-column prediction improves most: the lead over the copula at 8 columns
  and 256 rows is +0.162 against +0.064 for the control.

`anchored.png` plots the whole-row and view-2-given-view-1 excess over the truth,
and the gain from four components against the ceiling.

## Caveats

- One seed, CPU scale, flow-only training, 64 tasks per cell.
- At 8 columns with 32 rows, view 2 given view 1 is 0.013 worse than the control:
  with 16 columns and 32 rows, the components' covariances are probably not shrunk
  enough.
- The gain at 8 columns and 256 rows (0.035) slightly exceeds that width's measured
  ceiling (0.029). The ceiling's EM fits used two restarts and may sit a little low,
  or part of the gain comes from better warps and shrinkage rather than the mixture.

## Reproduce

```
python plot_anchored.py results/anchored_cpu/evaluation.json \
    results/joint_v0_gpu/mixture_ceiling.json results/anchored_cpu/anchored.png
```

## Sixteen components against four

A second matched pair, on the same flow setup but with fixed orthogonal slots
(d548409): anchored K = 16 (2750 steps) against anchored K = 4 (2820 steps),
scored on the same 64 fresh tasks per cell (`evaluation_k16.json`).

Sixteen components beat four by 0.0002–0.0025 nats per cell on whole rows, in
every cell, against the 0.004–0.035 that four gain over one. With 256 rows or
fewer, there is too little data to use more than four components. Fixed slots
reproduce the learned slots' gain over K = 1 (0.021 and 0.035 at 256 rows).

The heads spread their weight over more components as rows grow. The exponential
of the weights' entropy rises from 2.0 to 3.4 for K = 4 and from 7 to 11 for
K = 16, at 8 columns per view from 32 to 256 rows. That counts weights, not
distinct components, so it overstates how many are really in use.

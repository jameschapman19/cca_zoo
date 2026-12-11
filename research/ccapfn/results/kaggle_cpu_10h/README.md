# Ten hours of training: anchored head against the masked baseline

Both heads trained for 600 minutes each on free Kaggle CPU sessions
(`kaggle_joint_cpu.py`, kernels ccapfn-anchored-cpu and ccapfn-masked-cpu), on
one cosine schedule, continuing from their matched-update checkpoints:

| head | starting checkpoint | updates in 600 min |
|---|---|---|
| anchored K = 4 | `results/anchored_cpu_allkinds/joint.pt` (70 min) | 12,390 |
| masked, chained | `results/masked_cpu/joint.pt` (70 min) | 23,351 |

`anchored.pt` and `masked.pt` are the ten-hour checkpoints; `train_log_*.json`
their logs.

## Synthetic tasks

`evaluation.json` scores both starting points, both ten-hour checkpoints and the
K = 1 control on the same fresh tasks: 64 per cell, 64 held-out rows each, over
every kind, view width (4, 8) and context size (32 to 256). Excess nats per cell
over the exact density, averaged over all 24 cells:

| | anchored 70 min | anchored 10 h | control K = 1 | masked 70 min | masked 10 h | copula |
|---|---|---|---|---|---|---|
| whole rows | 0.102 | **0.099** | 0.114 | 0.162 | 0.124 | 0.194 |
| view 2 given view 1 | 0.123 | **0.119** | 0.136 | 0.198 | 0.151 | 0.219 |
| one column given the rest, lead on copula | +0.092 | **+0.097** | +0.063 | −0.013 | +0.046 | |

![ten hours](ten_hours.png)

Ten more hours moved the anchored head little (0.102 to 0.099 on whole rows;
0.056 to 0.054 at 256 rows), so for it the remaining error is not a matter of
steps. The masked head gained much more (0.162 to 0.124) but still beats the
anchored head in none of the 24 cells, trails it most at 256 rows (0.089 against
0.054), and its answers still depend on the order it chains columns in: the two
orders differ by 0.035 nats per cell on average (0.030 linear, 0.034 monotone,
0.042 flow). The anchored head's consistency gaps stay at float-rounding size
(3e-5). On a single column, where the masked head reads its histogram directly,
it closes most of the gap to the copula (from −0.013 to +0.046) but stays behind
the anchored head (+0.097).

The real-table comparison of these four checkpoints runs as a Kaggle CPU
session (`kaggle_eval_real.py`), since the masked heads need a pass per column
for each whole row.

Reproduce (the K = 1 control's checkpoint is not in the repository; its column
comes from the run logged in `../anchored_cpu_allkinds/train_log_control.json`):

```
python evaluate_joint.py --model anchored=../anchored_cpu_allkinds/joint.pt \
    --model anchored10h=anchored.pt \
    --model masked=../masked_cpu/joint.pt --model masked10h=masked.pt \
    --tasks 64 --held-out 64 --out eval
python plot_allkinds.py eval/evaluation.json ten_hours.png \
    --models anchored,anchored10h,masked,masked10h
```

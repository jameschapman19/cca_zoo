# Does the head learn a bandwidth per column? Not in this run.

The control TabJoint's head was trained alone for 240 minutes on a Kaggle CPU session (kernel `ccapfn-shape-cpu`, launcher `kaggle_shape_cpu.py`, commit 7a8e546), with the new per-column bandwidth starting at one and every other weight frozen, on the control's task mix. Both the trained head and the control were then scored on the same eight tasks per setting, paired with chained TabPFN's scores for those tasks.

## Result

The pass rule was a median move of at least 0.02 nats per cell. It moved by about 0.001.

| Benchmark | Control | Learned bandwidth | Median per-table gain | Tables improved |
|---|---|---|---|---|
| Continuous (23 tables) | 0.069 | 0.069 | 0.000 | 10 of 23 |
| Discrete kept (30 tables) | 0.174 | 0.175 | 0.001 | 17 of 30 |

The hard tables moved the right way, but by a few hundredths where the headroom test found up to a nat: video transcoding 0.017 (continuous) and 0.040 (discrete), fps benchmark 0.039, energy efficiency 0.029, airfoil 0.018, naval propulsion 0.004.

![shape_cpu](shape_cpu.png)

## Why

The bandwidth layer barely moved. It ended with weight norm 0.16, so across tables the learned bandwidths sit within about 8% of one, where the headroom test's tuned values differ from one by large factors on the near-deterministic tables. Two things limit it:

- **Few updates.** Kaggle's CPU managed 1,812 updates in four hours, at a peak rate of 3e-4 with a cosine decay.
- **Weak signal in the training tables.** Synthetic validation didn't change (0.3585 before and after). If our prior rarely produces columns that need very different bandwidths, training on it can't teach the head to set them, however long it runs.

So this doesn't show the bandwidth is unlearnable, but it shows it isn't learned cheaply from the current prior.

## Caveats

Eight tasks per setting rather than 16–32, one run, one seed. The discrete baseline doesn't store copula scores, so its task alignment is assumed from the shared task seeds rather than checked; the continuous alignment is checked.

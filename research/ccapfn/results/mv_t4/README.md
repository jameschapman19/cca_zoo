# Multiview CCAPFN, first run (two views, Kaggle T4 x2)

Trained for 7 hours (44,329 steps) on two-view tasks from the prior at commit
55ec71c, warm-started from the toy's run 4, with `kaggle_train.py`. The model is
`CCAPFN(d=128, layers=6, heads=4)`.

- `train_log.json`, `training.png`: losses, and held-out first-pair correlation
  on 32 fixed check tasks per kind (8 features per view, 64 rows) against ridge
  CCA at shrinkage 0.1.
- `evaluation.json`, `heldout_correlation.png`, `spectrum_error.png`: the full
  grid from `evaluate.py` at commit a6cdbed (128 tasks per cell, 256 held-out
  rows), on the prior with random smooth monotone warps, which this model never
  trained on. Baselines choose their shrinkage by 5-fold cross-validation on
  the context rows (solid) or on the held-out rows (dashed, optimistic).
- `evaluation_named_warps.json`: the same grid on the training prior's named
  warps, against the optimistic baselines only.

The spectrum head's error in the first canonical correlation is 60% of 5-fold
cross-validated rank-Gaussian CCA's on average over the grid, and about half
where rows are scarce; its 80% intervals cover the truth 65% of the time. Its
held-out projections match or beat the cross-validated baselines at 0.5 to 1
context rows per feature and trail them by up to 0.08 from 2 rows per feature
up.

`width_extrapolation.json` and `width_extrapolation.png` score the same model at
64 and 128 features per view, beyond its training width of 32, with an ad hoc
copy of the evaluation loop (32 tasks per cell, 128 held-out rows, linear and
flow tasks, context rows within the training range). The plot shows the
model's held-out correlation minus the better cross-validated baseline at every
width. The model is level with or ahead of the baselines up to about 1 context
row per feature at every width, and falls behind as rows per feature grow, the
more so the wider the views. Its estimate of the first canonical correlation
stays better than cross-validation at every width.

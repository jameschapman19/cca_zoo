# Kumo-Tabular small fine-tuned as a CCAPFN, two views, Kaggle 2×T4

`kaggle_kumo.py` at 8613639: `--body kumo --views 2 --minutes 270 --cells 60000
--lr 1e-4 --score-warmup 1000 --amp`, 28,308 steps. Evaluated on CPU with
`evaluate.py` at 63426d8 (128 tasks per cell, 256 held-out rows).

The comparison is with the multiview CCAPFN in `../mv_t4`, re-evaluated on the
same tasks for per-component numbers (`../mv_t4/evaluation_components.json`).
That checkpoint predates 813a8d1, which changed how held-out rows are laid
out, so it has to run on the model code at 96aa603: on today's code its scores
fall by about 0.09.

Kumo is behind in 34 of 36 cells, by 0.023 on average (linear 0.026, monotone
0.021, flow 0.023). It ties at 8 columns per view and falls further behind as
views widen and context grows: 0.07 behind at 32 columns and 256 rows.
The spectrum head is slightly worse too (median-quantile error 0.14 to 0.17
against 0.13 to 0.15), though both beat cross-validated copula CCA's estimate
(0.22 to 0.27).

![](heldout_vs_ccapfn.png)

# The 6-layer CCAPFN grown to 12 layers, two views, Kaggle TPU v5e-8

`kaggle_tpu.py` at ec71c9f (code at 926af83): `train_tpu.py --views 2 --layers 12
--rows 32,64,128,256 --widths 4,8,16,32 --cells 100000 --minutes 480
--score-warmup 0 --warm-from mv_t4/ccapfn.pt`, 16,432 steps. The six new layers
start as the identity, so step 0 is the 6-layer model on today's held-out layout
(813a8d1), which it was never trained for. The checkpoint (10 MB) stays in the
Kaggle notebook's version 13 output rather than in git.

Evaluated on CPU with `evaluate.py` at d7d23d0 (128 tasks per cell, 256 held-out
rows). The comparison is with the 6-layer checkpoint run on the code it was
trained with (`../mv_t4/evaluation_components.json`) and with fine-tuned Kumo
(`../kumo_t4/evaluation.json`), on the same tasks.

The 12-layer model is ahead of the 6-layer one in 29 of 36 cells. Against the
better of ridge and copula ridge CCA with cross-validated shrinkage, its mean gap
is −0.013, against −0.022 for the 6-layer model and −0.045 for Kumo, and it beats
that bar in 9 cells against 7. The gain is spread over linear (0.008), monotone
(0.012) and flow (0.007) tasks, and is smallest at 32 columns per view (0.005).
The spectrum head barely moves (median-quantile error 0.134 against 0.139) and
its 80% intervals still cover only 65% of the time.

Both models beat the bar at 32 context rows and fall behind as context grows,
reaching −0.028 (12 layers) and −0.040 (6 layers) at 256 rows: classical CCA
uses extra rows better than either. On flow tasks the oracle that knows the
nonlinear maps sits 0.10 above the bar, so most of what a learned nonlinear
method could gain there is still unclaimed.

This does not separate depth from training: the 12-layer model had 16k steps on
today's layout and the 6-layer one none. On the fixed validation suite it passed
the 6-layer checkpoint by step 6k and gained only about 0.005 over the last 10k.

![](heldout_vs_6layer.png)

![](validation.png)

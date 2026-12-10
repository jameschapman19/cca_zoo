# Masked-head baseline against the joint heads (CPU, matched updates)

The masked head is the TabPFN-style alternative to an exact joint. It shares
the anchored head's body and starting point (the v0 GPU column-head checkpoint)
and trained for the same 2,893 updates on every task kind
(`--head masked --queries 32 --cells 8000 --steps 2893 --seed 0`, 60 minutes on
four CPU threads). A held-out row passes through the body with a random subset
of its cells hidden, and a 128-bin histogram with half-normal tails predicts
each hidden cell. A multi-cell question is answered by chaining one pass per
hidden cell in a random order, so two orders can give two answers.

`evaluation.json` scores the anchored K = 4 and control K = 1 all-kinds
checkpoints (`results/anchored_cpu_allkinds`) and the masked head on the same
fresh tasks: 64 per cell, 64 held-out rows each (`evaluate_joint.py --tasks 64
--held-out 64`). Excess is nats per cell over the exact density.

| averaged over all 24 cells | anchored K = 4 | control K = 1 | masked | copula |
|---|---|---|---|---|
| whole rows, excess | **0.102** | 0.114 | 0.163 | 0.194 |
| view 2 given view 1, excess | **0.123** | 0.135 | 0.197 | 0.219 |
| one column given the rest, lead over copula | **+0.092** | +0.064 | −0.013 | 0 |
| order gap (two chaining orders) | 3e-5 | 4e-5 | 0.038 | 0 |

![three heads](masked_vs_anchored.png)

- The masked head beats the copula on whole rows in 15 of 24 cells and never
  beats the anchored head. On linear tasks its error stops falling past 128
  rows, like the K = 1 column head: a learned histogram per cell cannot keep
  refining a covariance the way moments computed from the rows can.
- Its two chaining orders disagree by 0.025–0.055 nats per cell, a third of its
  own distance from the truth on linear tasks at 256 rows. The joint heads'
  disagreement is rounding error.
- Predicting one column from all the others, the case TabPFN is built for, is
  the masked head's weakest query: it trails the copula at 128 and 256 rows on
  every kind.

This is a matched-update comparison at a small budget, which favours the head
with more built-in structure: TabPFN-style heads are trained for orders of
magnitude longer. It shows the anchored head learns faster, not yet what
consistency costs once both are well trained. Ten-hour runs of each head on
identical Kaggle CPU sessions are the compute-matched follow-up.

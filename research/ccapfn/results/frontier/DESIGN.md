# The frontier suite: many questions, one consistent answer

## The claim

Chained TabPFN answers every question by multiplying one-column regressions.
It has two ways to answer many questions about one table:

- **Refit:** one fit per missing cell per row. This is the most accurate, and
  its cost grows with the number of questions.
- **NaN:** one fit per column, with unknown cells passed as NaN. This costs
  about what a joint costs, but it is less accurate and its answers depend on
  the column order.

A consistent joint (our heads, TabJoint) fits once per table, answers every
question exactly from that fit, and gives one answer whatever the order.

The claim is a frontier, not a leaderboard. At equal compute the joint is more
accurate than TabPFN's cheap mode and gives one answer. TabPFN's expensive mode
is more accurate, at a cost that grows with the workload, and still gives
order-dependent answers. Three scenarios test this, each where it should bite.

## Scenarios

### 1. Imputation workload against compute (`evaluate_missing.py`)

**Question.** At what compute does each scorer answer a workload of rows that
each miss their own cells, and how accurately?

**Setup.**
- **Data:** the 23 OpenML-CTR23 tables (continuous columns), widths 4 + 4, 64
  and 256 context rows, 8 tasks per table.
- **Workloads:** 16, 64 and 256 held-out rows per task, each missing a random
  1 to c−1 of its c cells.
- **Score:** log p(x_M | x_O) per missing cell, as a lead over the copula.

**Scorers.**
- **Consistent joints:** the copula; our own-body kernel head (`kernel.pt`,
  with the power laws in n) and the 10-hour causal-prior anchored head; the
  TabPFN-marginal copula and kernel densities; TabJoint, added from the GPU
  run.
- **Chained TabPFN, NaN mode:** run in 8 column orders. Extra orders cost no
  extra fits, so its 2-, 4- and 8-order ensembles show how far averaging
  over orders gets it at the same number of fits.
- **Chained TabPFN, refit mode:** taken from results/missing, which used the
  same seeds and 16 held-out rows, so it pairs task by task. Its cost is
  exactly one fit per missing cell, linear in the workload, so it is not
  rerun at 64 and 256.

**Measures.**
- Lead per missing cell.
- Seconds and TabPFN fits per task and per answered row.
- The NaN chain's order gap.

**Expectation.** The joints beat the single-order NaN chain at the same
compute. The 8-order NaN ensemble narrows the gap without closing it. Refit
stays ahead on accuracy, at roughly 10 to 100 times the fits per answered row,
growing with the workload.

**Would refute.** The 8-order NaN ensemble matching our joints at equal
compute: then TabPFN's cheap mode is not dominated.

### 2. Anomaly ranking under column order (`evaluate_anomaly.py`)

**Question.** Does an anomaly ranking depend on the column order the chain
uses, and what does averaging over orders cost?

**Setup.**
- **Data:** the same tables, 256 context rows and 256 held-out rows per task,
  8 tasks per table.
- **Anomalies:** 10% of held-out rows get a contextual anomaly. One random cell
  is replaced by the same column's value from another held-out row. Every
  marginal is unchanged, so only a model of the dependence can find it.
- **Score:** each row's whole-row log density; anomalies should score low.

**Scorers.**
- The joints above, one score per row.
- Chained TabPFN in 8 random column orders, one fit per column per order.

**Measures.**
- AUROC per scorer, per single chain order, and for 2-, 4- and 8-order
  ensembles. TabPFN's unsupervised extension averages over orders the same
  way.
- Between single orders: the Jaccard overlap of the lowest 10% of rows (the
  flagged set) and the Spearman correlation of the scores. Both are exactly 1
  for a joint.
- Seconds and fits.

**Expectation.** Flagged sets differ noticeably between orders. Averaging
orders raises the chain's AUROC at proportional cost. The joints give one
ranking at one fit, and TabJoint should approach the chain's single-order
AUROC.

**Would refute.** Order pairs agreeing almost perfectly (Jaccard near 1):
then the order gap is real but irrelevant to ranking.

### 3. Mutual information with exact truth (`evaluate_mi.py`)

**Question.** Can each method estimate the dependence between two views, and
do its answers respect the symmetry I(X1; X2) = I(X2; X1)?

**Setup.**
- **Tasks:** synthetic two-view linear, monotone and flow tasks, width 4 per
  view, 32 to 256 context rows, 16 tasks per cell.
- **Truth:** each factor correlates one canonical coordinate per view at
  strength r_k, and every view's maps are invertible within the view, so
  I(X1; X2) = −½ Σ log(1 − r_k²) exactly. This matches Monte Carlo on the
  prior's own density to within its standard error.
- **Plug-in estimates:** density-based estimators are averaged over 256 fresh
  rows of the same task.

**Scorers.**
- **Joints:** the plug-in log p(x1, x2) − log p(x1) − log p(x2), all from the
  one fitted joint.
- **Chained TabPFN:** log p(x2 | x1) − log p(x2) and the reverse, each a chain
  of regressions, 2(w1 + w2) fits.
- **Classical, from the context alone:** Gaussian MI from linear CCA, from
  CCA on rank normal scores (the nonparanormal), and KSG with k = 3.

**Measures.**
- Bias and mean absolute error against the truth, by kind and context size.
- The chain's asymmetry, |I₁₂ − I₂₁|.
- Seconds.

**Expectation.** The chain's two directions differ by a sizeable fraction of
the truth. The nonparanormal is hard to beat on monotone tasks (it is the
right model class there) and loses on flow tasks. Linear CCA is biased under
nonlinearity, and KSG is biased downward as MI grows.

**Would refute.** The chain's directions agreeing within estimation noise.

## Compute matching

All scorers run in the same Kaggle CPU sessions, on the same tasks, with
seconds and TabPFN fits recorded per task. A fit is one TabPFN fit-and-predict.
TabJoint costs one TabPFN pass per column for its marginals plus one for its
cards, so it sits at the NaN chain's number of fits, not refit's.

## Runs

`kaggle_frontier.py`, five CPU sessions: missing ×2 shards, anomaly ×2, MI ×1.
They score the copula, `kernel.pt`, the causal head and the TabPFN baselines.
Once the GPU run's TabJoint checkpoint is collected, a second pass scores only
the copula and TabJoint (BASELINES off). The copula's scores check that the
tasks pair.

`kernel.pt` here is the own-body kernel head with the power laws in n:
results/kernel_vs_anchored's 70-minute kernel head, continued for 40 minutes
(results/kernel_rates, "new").

## Third pass: the cluster head (fixed before launch, 21 December)

The checkpoint is `results/tabjoint_longer/low64/joint.pt`: heavy-tailed
tilted clusters on TabPFN's body, with the low variance floor, 930 minutes of
training. It is 0.029 nats per cell behind chained TabPFN on the median
real table, against 0.074 for the TabJoint scored in the second pass. Labels:
`clusters` (one pass) and `clusters_x4` (four-pass ensemble). As in the second
pass, only the copula and the new model run; everything else pairs task by
task with the first pass, and the copula's scores confirm the pairing.

The competitor that matters is the chain run in several column orders. A
mixture over orders is a valid joint too, so the case for one exact joint has
to be made against it, at matched compute.

**Criteria.**

1. **Imputation:** at 256 context rows and 256 held-out rows, `clusters_x4`'s
   median lead over the copula is at least 0.02 above the second pass's
   TabJoint (0.24), closing at least half of the gap to refit (0.27). Its
   cost per task stays flat in the workload.
2. **Anomaly ranking:** `clusters_x4`'s median AUROC reaches the own-body
   kernel head's 0.677. Beating the 8-order chain (0.698) would be the
   result that matters; tying the kernel head means better densities now
   carry over to ranking.
3. **Mutual information:** `clusters_x4`'s pooled error is at most the
   chain's 0.141, with no asymmetry by construction.

**Expectation.** Criterion 1 passes, at about 0.26. Criterion 2 fails, at
about 0.67: the cluster head's gains are on near-exact tables, and the swapped
cells this benchmark plants are rarely what decides those tables. Criterion 3
is a tie at about 0.14, because every posterior-predictive plug-in shares the
same downward bias. If all three hold, the paper's claim is imputation at
refit's accuracy for a small fraction of its cost, with one answer instead of
one per order; anomaly ranking stays an open weakness.

**Verdict (21 December).**

1. **Imputation: passes on its first and third parts, fails on the second
   once refit is measured properly.** The four-pass cluster head leads the
   copula by 0.313 at 256 context and 256 held-out rows, 0.07 above the
   second pass's TabJoint, and its cost stays at 5 s per task across
   workloads. The refit reference of 0.27 was a flawed projection. Measured on
   the same tasks at 16 held-out rows, refit leads by 0.366 against 0.249 for
   the cluster head and 0.208 for the first TabJoint: a quarter of the gap is
   closed, not half.
2. **Anomaly ranking: fails.** Median AUROC 0.646 against the 0.677 required.
   Paired by table it is slightly ahead of the kernel head (+0.008, 15 of 23
   tables), but the chain is ahead on 21 of 23 tables.
3. **Mutual information: passes narrowly.** Pooled error 0.137 against the
   chain's 0.141; the nonparanormal's 0.125 is still best.

**Against the chain in several column orders**, the competitor this pass was
set up to test, the joint wins imputation decisively at matched compute
(0.249 against 0.057) and loses anomaly ranking (0.018 AUROC on average).
Refitting TabPFN per missing cell remains more accurate than the joint by
0.12 nats per cell, at 35 to 550 times its cost.

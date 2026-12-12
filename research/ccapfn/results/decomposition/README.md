# Where chained TabPFN's lead comes from

Chained TabPFN beats every consistent model we have on the 23 OpenML-CTR23
tables. Its lead could come from two places: its single-column densities
(marginals) or how it models the columns' dependence. Two consistent scorers
take TabPFN's marginals and replace its dependence model:

- **TabPFN marginals + copula:** each column's TabPFN density as the warp to
  normal scores, then one Gaussian on the scores.
- **TabPFN marginals + kernel:** the same warps, then a Gaussian kernel density
  (one isotropic bump per context row) on the scores.

Both are scored on the same tasks as chained TabPFN (`results/real_baselines`)
and our own-body kernel head after 70 minutes of training
(`results/kernel_vs_anchored`); the copula's matching scores, to within 3e-8,
confirm the pairing. Leads are over the copula with kernel-density marginals,
in nats per cell, averaged over each table's 4 to 8 settings (32–256 context
rows, 4 or 8 columns per view).

![decomposition](decomposition.png)

| Chained TabPFN's lead over | Whole rows: median (mean) | View 2 given view 1: median (mean) | Tables chained leads |
|---|---|---|---|
| TabPFN marginals + copula | 0.227 (0.408) | 0.355 (0.592) | 22 |
| TabPFN marginals + kernel | 0.210 (0.386) | 0.307 (0.586) | 23 |
| Our kernel head (own body, 70 min) | 0.148 (0.257) | 0.224 (0.351) | 23 |
| The best of the three, per table | 0.142 (0.245) | 0.224 (0.340) | 22 |

**Most of chained TabPFN's lead is in its dependence model, not its
marginals.** On the median table chained TabPFN leads the copula by 0.27 nats
per cell on whole rows; swapping in TabPFN's marginals moves the copula by
only 0.03. On conditionals the numbers are 0.38 and 0.01.
On the 9 tables of the third shard (abalone, diamonds, forest fires, grid stability, kings county,
physiochemical protein, sarcos, space ga, video transcoding) the
TabPFN-marginal copula recovers almost nothing: there chained TabPFN leads it by a median 0.34 nats per cell.

**This corrects the earlier reading from 14 tables.** The first two shards
held mostly easy tables, where chained TabPFN leads the copula by a median of
only 0.09 and the best consistent scorer trails it by 0.037. The third shard
held the hard ones, where those numbers are 0.40 and 0.20. Over all 23 tables
the best consistent scorer trails by a median 0.142.

**Our own-body kernel head is the best consistent scorer on most tables**:
15 of 23 on whole rows and 17 of 23 on conditionals, despite marginals that
are worse than TabPFN's. A learned dependence model is worth more than better
marginals. TabJoint combines the two, TabPFN's marginals with the kernel head
on TabPFN's cards, so the decomposition sets its bar: it should beat 0.142 on
whole rows and 0.224 on conditionals, the best any consistent model here
reaches per table.

Reproduce from research/ccapfn: `python results/decomposition/summarise.py`.
The shards are `evaluate_real.py`'s outputs from three Kaggle CPU sessions,
with `--baseline tabpfn_copula --baseline tabpfn_kernel`.

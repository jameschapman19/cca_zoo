# Missing patterns: imputation accuracy against compute

Every held-out row misses its own random set of cells (1 to c−1 of its c
columns) and is scored on the density of its missing cells given its observed
ones. The 23 OpenML-CTR23 tables, 8 tasks per table at 64 and at 256 context
rows, 16 held-out rows per task. Leads are over the Gaussian copula, in nats
per missing cell, averaged over tables; seconds are per task on a Kaggle CPU.
Three shards, merged cell by cell; the copula's per-task scores agree across
them, which checks the pairing.

![accuracy against compute](accuracy_compute.png)

| Scorer | Consistent | Lead, 64 rows | Lead, 256 rows | Seconds per task (64 / 256) |
|---|---|---|---|---|
| Our anchored head (own body, 10 h) | yes | +0.119 ± 0.027 | +0.094 ± 0.025 | 0.04 / 0.2 |
| TabPFN marginals + copula | yes | +0.041 ± 0.039 | +0.050 ± 0.024 | 4.2 / 9.7 |
| TabPFN marginals + kernel | yes | +0.082 ± 0.042 | +0.200 ± 0.063 | 4.1 / 9.8 |
| Chained TabPFN, unknowns as NaN | no | −0.178 ± 0.104 | −0.068 ± 0.123 | 9.0 / 26.6 |
| The same, two orders averaged | no | −0.107 ± 0.095 | +0.021 ± 0.120 | 9.0 / 26.6 |
| Chained TabPFN, refit per cell | no | +0.475 ± 0.115 | +0.708 ± 0.193 | 53 / 166 |

**Refitting TabPFN for every missing cell is far ahead.** It leads our anchored
head on 22 of 23 tables, by a median of 0.15 nats per missing cell at 64 rows
and 0.22 at 256 (means 0.36 and 0.61, dominated by video transcoding, naval
propulsion, miami housing, forest fires and superconductivity). It costs about
58 TabPFN fits per task, 800 to 1,200 times our head's time.

**TabPFN's cheap mode is worse than the copula and inconsistent.** Passing
unknown cells as NaN needs one fit per column, but TabPFN never saw missing
features in its context, and it trails the copula at both sizes. Its density
changes by 0.22–0.24 nats per missing cell between two column orders;
averaging the two orders recovers part of that. Our head beats it on 10 tables
and loses on 8, in a hundredth of the time.

**On conditionals, the dependence model matters more than the marginals.** On
whole rows, TabPFN's marginals with a plain copula recovered most of chained
TabPFN's lead on typical tables (`results/decomposition`). Given observed
cells, they recover little: +0.05 against refit's +0.71 at 256 rows. A kernel
on TabPFN's normal scores does better (+0.20) and improves with rows, which is
the case for the kernel head on TabPFN's cards.

**What TabJoint has to show here.** Between the two TabPFN modes there is a
0.5–0.7 nat gap, bought with 7 to 8 times the fits. TabJoint costs about what
the NaN mode costs and is consistent; the question for the GPU run is how much
of refit's lead it recovers. Each of its scores is the exact conditional of
one joint, so whatever it recovers comes with an order gap of zero.

The anchored head's forward passes in these shards were not seeded (its body
draws random column identities), so its scores are valid but not bit-for-bit
reproducible; later runs seed each model per setting.

Reproduce: `python summarise_missing.py shard0.json shard1.json shard2.json --out results/missing`,
where each shard is `evaluate_missing.py`'s `evaluation.json` from one Kaggle CPU session.

# Discrete columns kept: chained TabPFN against our causal-prior head

The continuous benchmark (results/real_baselines) keeps only columns with at
least 50 distinct values. Real tables are full of integer counts, grades and
rounded measurements, so this benchmark keeps every numeric column with at least
3 values (`evaluate_real.py --discrete`). A column whose context values tie on
a lattice is scored as level probabilities: our head integrates its density over
each level's interval, and chained TabPFN integrates its bar distribution the
same way, so both are in nats per cell on the same footing.

Scorers: the 10-hour causal-prior anchored head (results/causal_cpu_10h) and
chained TabPFN v2. The copula is left out because only the chain and our heads
score levels. 30 tables: the 23 of the continuous benchmark, plus 7 that only
have enough columns once discrete ones count (airfoil self-noise, auction
verification, brazilian houses, concrete, energy efficiency, fps benchmark,
student performance). 16 tasks per setting, 64 held-out rows, widths 4 and 8,
32 to 256 context rows. Four Kaggle CPU shards (`kaggle_eval_baselines.py`
with DISCRETE), merged here.

Leads are chained TabPFN's log-likelihood minus ours in nats per cell, each
table's median over its settings.

![discrete](discrete.png)

## Results

| Query | Median over 30 tables | Mean | Tables where TabPFN leads | 23 shared tables, continuous only | 23 shared tables, discrete kept |
|---|---|---|---|---|---|
| Whole rows | 0.298 | 0.556 | 29 | 0.126 | 0.244 |
| View 2 given view 1 | 0.379 | 0.696 | 29 | 0.196 | 0.358 |
| One column | 0.369 | 0.735 | 29 | 0.218 | 0.341 |

**Keeping discrete columns roughly doubles chained TabPFN's lead.** On the 23
tables in both benchmarks the median whole-row lead goes from 0.126 to 0.244.
Tables where we were level become clear losses: Moneyball 0.005 → 0.36,
QSAR 0.02 → 0.17, red wine 0.02 → 0.15, fifa 0.05 → 0.33, abalone 0.09 → 0.41,
cpu activity 0.11 → 0.59, diamonds 0.36 → 1.06.

**The discrete scoring path adds no bias of its own.** Six tables gain no
discrete columns (grid stability, kin8nm, physiochemical protein, pumadyn,
sarcos, space GA). Their leads match the continuous benchmark to within 0.01,
and stay flat at 0.12–0.14 across context sizes.

**The gap grows with context.** On the 24 tables that gain discrete columns the
median lead is 0.27 at 32 rows, 0.39 at 64, 0.50 at 128 and 0.41 at 256. With
more rows TabPFN puts sharper mass on the few levels a column takes; our head
spreads a continuous density across each level's interval and gains little.

**The worst tables are mostly discrete.** fps benchmark (18 of 19 columns
discrete) 2.63, energy efficiency (6 of 7) 1.37, airfoil self-noise (4 of 6)
1.43, concrete (5 of 8) 0.87, brazilian houses (4 of 6) 0.80. Video transcoding
(1.98) and naval propulsion (1.51) were already the worst on the continuous
benchmark and get worse.

**Exceptions.** Student performance, all 11 columns discrete (grades, absences,
ordinal survey answers), is the one table where our head leads (0.07). Auction
verification is level (0.015). Miami housing improves from 0.72 to 0.56, and
kings county and california housing by 0.03: exact interval probabilities suit
their rounded columns better than a density on them.

## Caveat

Our head here never saw a discrete column in training: the causal-prior run
predates the discrete prior. So this measures the cost of a head untrained on
discrete columns, not of the design. The TabJoint GPU run trains a quarter of
its tasks with discrete columns and is scored on this benchmark (its
`eval_discrete` stage); these numbers are its reference.

The discrete share on the plot's x-axis is the table's: the share of its
columns kept here that the continuous filter drops. Each task samples 2 × width
of them, so a task's own share varies around it.

## Files

- `shard0.json` … `shard3.json`: per-setting log-likelihoods, standard errors and per-task scores.
- `summary.json`: per-table leads in both benchmarks, column counts, and leads by context size.
- `summarise.py`: merges the shards and makes `summary.json` and `discrete.png`.
  Run from research/ccapfn: `python results/discrete/summarise.py <openml cache>`
  (the cache is fetched by `evaluate_real.fetch` if missing).

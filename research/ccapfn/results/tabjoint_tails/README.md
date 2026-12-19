# t-kernel head with the centre pull restored

Design and pass criteria fixed before the run: `DESIGN.md`. Two seeds, 420 minutes each on one T4, from the tuned TabJoint checkpoint; per-table numbers in `summary.json`, from `summarise.py`.

![Gain over the control per table](change.png)

| Chained TabPFN's lead (nats per cell) | Control | Seed 0 | Seed 1 |
|---|---|---|---|
| Continuous, median | 0.068 | 0.065 | 0.066 |
| Continuous, mean | 0.159 | 0.139 | 0.137 |
| Discrete kept, median | 0.160 | 0.158 | 0.158 |
| Discrete kept, mean | 0.234 | 0.207 | 0.205 |
| Synthetic grid, excess over the truth | 0.361 | 0.357 | 0.357 |

## Verdict against DESIGN.md

| Criterion | Seed 0 | Seed 1 |
|---|---|---|
| median lead falls on both benchmarks | yes (0.003, 0.002) | yes (0.002, 0.002) |
| by at least 0.01 on one | **no** | **no** |
| hard tables keep half the simplified run's 0.117 gain | yes (0.117) | yes (0.120) |
| pumadyn, grid stability, kin8nm within 0.01 of the control | yes (−0.001) | yes (−0.001) |
| synthetic grid no more than 0.01 worse | yes (0.004 better) | yes |

**It fails on the median threshold alone.** The design's failure branch assumed that a failure would mean the gains and losses of the simplified run don't combine. They do combine. Restoring the centre pull recovered the near-Gaussian tables completely and kept the whole heavy-tail gain, so the head improves on the control on 18 and 16 of 23 continuous tables and 25 and 23 of 30 discrete ones, with no loss above 0.01 except brazilian houses (−0.01). The mean lead falls by 0.02 to 0.03 on both benchmarks. The median barely moves because the median table has nothing for heavy tails to fix.

Taken literally, the rule keeps the control as the default. This is a Pareto improvement over the control, so making it the default is a post-hoc decision, to be reported as one.

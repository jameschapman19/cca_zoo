# The bandwidth selector in the head, on the full real benchmark

The realistic run's control TabJoint, scored with and without the leave-one-out bandwidth selector built into `KernelHead` (`control.pt+select`, commit d91970b), on all 23 continuous tables and all 30 with discrete columns kept, 8 tasks per setting, held-out 64. Four Kaggle CPU shards (`kaggle_select_real.py`). Leads are chained TabPFN's, paired task by task with the first 8 tasks of `results/real_baselines` and `results/discrete`. `summarise.py` writes `summary.json` and `select_real.png`.

| Benchmark | Control: median lead | Selector: median lead | Control: mean | Selector: mean | Tables improved |
|---|---|---|---|---|---|
| Continuous (23) | 0.069 | 0.073 | 0.173 | 0.157 | 7 |
| Discrete kept (30) | 0.174 | 0.176 | 0.256 | 0.242 | 11 |

- **The worst tables gain, as the headroom test predicted.** Video transcoding by 0.34 (continuous) and 0.32 (discrete), fps benchmark 0.18, airfoil 0.16, energy efficiency 0.15, miami housing 0.05.
- **Most other tables lose a little,** by 0.005–0.03: diamonds, kings county, abalone, space ga, superconductivity and others. Leave-one-out widths are noisy at these context sizes and cost a few hundredths wherever there is nothing to gain.
- **Two discrete tables lose a lot:** brazilian houses by 0.22 and auction verification by 0.10. Both have heavily tied columns, where leave-one-out over duplicates is ill-posed even with exact duplicates left out.

**Verdict:** the mean improves, the median gets slightly worse, so the selector is not a default as it stands. It confirms the head's widths are the problem on a handful of tables, but choosing them per table from the context trades a large gain there for a small, widespread loss.

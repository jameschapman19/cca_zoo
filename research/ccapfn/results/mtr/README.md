# Mulan multi-target benchmark: does a single sampled chain already capture the dependence?

Interim: 10 of 16 Mulan tables (slump, enb, edm, jura, sf1, sf2, andro, scpf, wq, scm20d), two splits each. The medium shard (atp1d, atp7d, osales, rf1) and rf2 are still running. scm1d is excluded: OpenML serves a truncated parquet file for it (9 MiB, no footer), here and on Kaggle.

**Setup** (`evaluate_mtr.py`). Context of up to 512 rows, 64 test rows (16 on andro), 64 joint samples per test row, targets standardised by their context moments. Every score is lower-is-better and is compared, row by row, with the average of four single fixed-order chains (TabPFN per target, sampled values fed forward). Methods: independent TabPFN per target; a Gaussian copula over TabPFN's marginals fitted on out-of-fold PITs; a mixture that pools the four chains' samples (a random order per sample); TabJoint (control head, at most 16 columns using the most correlated features). Residual dependence is the mean |corr| of out-of-fold normal-score PITs. Intervals are paired bootstrap 95% over test rows.

![improvement](improvement.png)

**Findings so far.**
- **The random-order mixture is the best and safest way to get a joint from TabPFN.** Its median improvement over one sampled chain is 2.0% on the CRPS of pairwise differences, 2.4% on the sum and 2.4% on the variogram score. It is significantly better on 4 tables per score and significantly worse on none.
- **Column order matters a lot on some tables.** The four chains' difference-CRPS means span 43% of their average on sf1, 19% on edm and 15% on enb, against under 4% on half the tables. Pooling the orders removes that risk for free.
- **The copula is not reliably better than a chain.** Median −1.4% on differences, +4.0% on the sum, −2.8% on the variogram. It wins on sf1 and scpf and loses on the most dependent tables (slump, andro, scm20d), where dependence is evidently not Gaussian.
- **Dependence is weak on most of these tables.** Six of the nine have residual dependence under 0.15, and there even independent prediction ties the chain. On the strongly dependent ones (slump 0.32, andro 0.40, scm20d 0.42 with 16 targets), independent prediction loses 29–38% on the variogram score, so dependence is real there. Even so, on scm20d the mixture gains only 2–3% over one chain: the chain already captures most of it.
- **TabJoint is far behind** (median −43% on differences, significantly worse on 8 of 9 tables; not run on scm20d, which has more than 14 targets) and blew up on scpf, where a few samples landed far in the tails. This is the old control head on a truncated feature set, which was never designed for multi-target regression with many features, so it says little about the head under test in the current GPU run; it does say TabJoint is not competitive here as it stands.

**Verdict against the colleague's criteria (interim).** The copula does not match a single chain consistently, but the random-order mixture does better than one: it matches or beats it everywhere, at no extra cost beyond running more orders. An any-order masked model would have to beat this mixture, not a single chain, and the mixture's margin over a chain is only 2–3% at the median, with the larger wins concentrated on the few tables whose orders disagree. That leaves little room on these tables.

Files: `small.json` and `rest.json` (raw per-row scores), `summarise.py`, `summary.json`, `improvement.png`.

# TabJoint on TabICL prior tables

Is TabJoint's real-table gap to chained TabPFN (median 0.072 nats per cell at
64 and 256 context rows) a property of the head, or of what it was trained on?
`gen.py` draws 40 whole regression tables (4 to 16 columns, 1,024 rows) from
TabICL's prior (`mix_scm`, BSD 3-Clause), which TabJoint never trained on;
`score.py` scores them as `evaluate_real` scores the real tables (8 tasks per
cell, 64 and 256 context rows), and `compare.py` writes `compare.json`. A
container restart stopped two shards; 32 tables finished whole and the rest
were dropped.

| Whole rows, nats per cell | TabICL tables | Real tables |
|---|---|---|
| TabPFN's median lead over TabJoint | 0.015 | 0.072 |
| Interquartile range | 0.005 to 0.063 | 0.025 to 0.272 |
| TabPFN's median lead over the own-body causal head | 0.130 | |
| TabJoint's median lead over the copula | 0.184 | |

23 of 32 TabICL tables are within 0.05 of TabPFN. By columns per view and
context rows the lead is 0.017 / 0.009 (width 4, 64 / 256 rows) and 0.025 /
0.025 (width 8). Given-view and single-column queries tell the same story
(0.022 and 0.032, against 0.102 and 0.148 on real tables).

So on smooth SCM tables the kernel head turns TabPFN's features into a joint
almost losslessly, without having trained on them. The real-table gap comes
from what these tables lack: discrete and rounded columns (99% of these
columns' values are distinct), near-exact relations and repeated rows. This
motivated `results/tabjoint_realistic`.

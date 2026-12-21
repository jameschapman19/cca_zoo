# Contextual anomaly ranking

Held-out rows with one cell swapped in from a donor row are the anomalies;
each scorer ranks rows by joint density. `summarise_anomaly.py` writes
`summary.json` and `anomaly.png`.

First pass: median AUROC is 0.698 for chained TabPFN (averaging 2 or 8 orders
changes it by under 0.003), 0.677 for the kernel head, 0.664 for the anchored
head and 0.638 for the copula. The chain costs about 31 s per order per task,
the own-body heads about 0.2 s. Its top-10% flag lists overlap by a median
Jaccard of 0.79 between two column orders (0.61 on forest fires, 0.93 on
diamonds): about one flagged row in five changes with the order alone, while
AUROC moves by at most 0.021. Any single joint gives one list.

TabJoint pass: median AUROC 0.652 in 1.7 s per task (0.649 as a four-pass
ensemble), below both own-body heads (0.677 kernel, 0.664 anchored) and the
chain. Its better densities on real tables do not carry over to ranking
contextual swaps, which needs further work before anomaly ranking is claimed.

## Third pass: the cluster head

Median AUROC across tables is a poor summary here: the median table differs
between scorers. Paired by table, the cluster head (four passes) is 0.008
ahead of the own-body kernel head on average and ahead on 15 of 23 tables,
0.005 ahead of the first TabJoint, and ahead of the copula on 20. Against
chained TabPFN it is 0.018 behind on average (median 0.014) and ahead on only
2 of 23 tables; averaging the chain over 8 orders changes its AUROC by under
0.003, though its flagged lists still change with the order (median Jaccard
0.79). Medians across tables: cluster head 0.646, first TabJoint 0.649,
kernel head 0.677, chain 0.698.

Its much better densities barely move anomaly ranking. Two explanations fit
and neither is tested: the heavy tails that help likelihood also forgive rows
that sit off a relation, which is exactly what a swapped cell does; and a
whole-row density mixes how rare each value is with how badly the values fit
together, while the chain's conditionals score the fit directly.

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

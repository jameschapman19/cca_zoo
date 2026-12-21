# Mutual information with exact truth

Two-view tasks from the CCA prior, whose true mutual information is
−½ Σ log(1 − ρ²). Each density is turned into a plug-in estimate
E[log q(x1, x2) − log q(x1) − log q(x2)] on held-out rows. `summarise_mi.py`
writes `summary.json` and `mi.png`.

First pass, pooled mean absolute error in nats: nonparanormal 0.125, chained
TabPFN (mean of both directions) 0.141, kernel head 0.142, anchored head 0.146,
TabPFN marginals + copula 0.146, copula 0.159, linear CCA 0.177, TabPFN
marginals + kernel 0.280, KSG 0.340. Every posterior-predictive density
underestimates MI by about 0.14, because averaging over parameters shrinks
dependence. The chain's two directions disagree by 0.02 to 0.08 nats and cost
about 38 s per task, against 0.03 s for the kernel head.

TabJoint pass: pooled error 0.144 (0.141 as a four-pass ensemble), with the
same low bias as the other density plug-ins.

Cluster-head pass: pooled error 0.139 (0.137 as a four-pass ensemble), against
0.141 for the chain and 0.125 for the nonparanormal. It shares the downward
bias of every posterior-predictive plug-in, and like every joint it gives the
same answer in both directions.

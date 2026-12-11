# Real tables: our 10-hour anchored head against chained TabPFN v2

All 23 continuous OpenML-CTR23 tables, scored in three Kaggle CPU shards
(`kaggle_eval_baselines.py`, merged with `summarise_baselines.py`). Every
table is cut to 4 or 8 columns per view and 32–256 context rows, with 64
held-out rows scored on three queries: whole rows, view 2 given view 1, and
one column given the rest. All numbers are log-likelihoods per cell, so a
difference between two scorers is the difference in their distance from the
truth.

Scorers:

- `copula`: shrunk Gaussian copula with kernel-density marginals (the
  classical bar).
- `anchored10h`: our row-anchored mixture head, K = 4, on the CCAPFN body,
  after the 10-hour CPU run.
- `tabpfn`: TabPFN v2 chained over a random column order, each column
  predicted from the ones before it plus a noise column. One density per
  order; different orders give different densities.
- `mixture`: Gaussian mixture by EM per table, components chosen by BIC.

## Result

TabPFN beats our anchored head on 22 of 23 tables, for every query. The one
exception is Moneyball, where the two tie (−0.007 ± 0.002 on whole rows).

| query | median lead per table | mean | cells won by TabPFN (>2 se) | cells won by ours |
|---|---|---|---|---|
| whole rows | 0.138 | 0.352 | 126 / 132 | 2 |
| view 2 given view 1 | 0.197 | 0.483 | 126 / 132 | 0 |
| one column | 0.193 | 0.549 | 116 / 132 | 0 |

The means are dominated by four tables with near-deterministic or heavily
discrete columns: naval propulsion (1.85), video transcoding (1.69), Miami
housing (1.05) and superconductivity (0.66). Our prior generates none of
that structure.

The gap grows with the context (`leads.png`). On whole rows, TabPFN's lead
over the copula rises from 0.39 at 32 rows to 0.62 at 256, while ours falls
from 0.15 to 0.08. Ours still beats the copula on all 23 tables.

The BIC mixture is far worse than the copula, by 3.4 nats per cell on whole
rows. Its components collapse onto a few context rows, so held-out rows away
from them get almost no density.

## TabPFN's order gap

`order_gap.json` holds the mean absolute per-cell difference between the
log-densities of two random column orders, on the same held-out rows, from
`tabpfn_order_gap.py`. Eight tasks per cell; 64 held-out rows.

| table / width / rows | order gap |
|---|---|
| red_wine / 4 / 64 | 0.048 |
| red_wine / 4 / 256 | 0.054 |
| kin8nm / 4 / 64 | 0.037 |
| kin8nm / 4 / 256 | 0.034 |
| abalone / 4 / 64 | 0.081 |
| abalone / 4 / 256 | 0.069 |
| superconductivity / 4 / 64 | 0.132 |
| superconductivity / 4 / 256 | 0.167 |
| superconductivity / 8 / 64 | 0.114 |

`order_gap_control.json` repeats two cells with the same order and only the
noise column redrawn: 0.004 and 0.006. So the gap comes from the order, not
the noise. The two orders are almost equally good on average (their mean
log-likelihoods differ by under 0.02), but disagree row by row
(`order_gap.png`). For a 10-column row, 0.07 per cell is a factor of about
two in the density. Our anchored and TabPFN-body heads have an order gap of
exactly zero by construction.

## What this means

Scale wins on accuracy: a hand-built family on a small network trained for
hours does not compete with TabPFN. It does not win on consistency, which
TabPFN's training never asks for. The next test puts our consistent head on
TabPFN's frozen network (`tabjoint.py`, `kaggle_tabjoint_gpu.py`) and asks
how much of this accuracy gap survives.

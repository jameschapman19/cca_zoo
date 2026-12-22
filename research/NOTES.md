# TFM-based CCA: prior art and choice (December 2026)

## What exists

- **ACE** (Breiman & Friedman 1985) alternates conditional-expectation regressions; a
  multi-dimensional version whitens between them (Makur et al. 2015, as described by
  Michaeli et al.; I did not open either original).
- **NCCA / PLCCA** (Michaeli, Wang & Livescu, arXiv:1511.04839) takes the SVD of the
  conditional-expectation operator with a KDE plug-in; its partially linear variant
  swaps in any nonlinear regressor for one view. So "plug a better regressor into
  nonlinear CCA" is not new in itself.
- **InfoAtlas** (arXiv:2606.00241) and **ALICE** (arXiv:2609.34962) amortise mutual
  information estimation in context. Both return a dependence number, not canonical
  functions.
- **TabOmics** (arXiv:2611.15329) is a wide-table TFM with out-of-fold row embeddings.
  Single table, supervised; no second view. It reports 2.1-2.4 A100 GPU-days of
  pretraining.
- **ADCCA** and similar put attention encoders into deep CCA.
- TabPFN has been used as a conditional-expectation or conditional-law oracle for
  Shapley values (arXiv:2602.09489) and conditional randomisation tests
  (arXiv:2603.06609, seen as a search summary only).

I found no paper that runs ACE or nonlinear CCA with a tabular foundation model, and no
in-context CCA. That is absence in web and arXiv API searches, not proof.

## TFM options, checked at source

| Model | Weights licence | Stated limits | Note |
|---|---|---|---|
| TabICLv2 | BSD-3 (HF card `jingang/TabICL`); code BSD-3 | 300-100k rows, 2,000 columns recommended | ungated, has regressor |
| TabPFNv2 | Prior Labs License 1.1 (Apache-2.0 plus attribution) | 10k rows, 500 columns | commercial use allowed |
| TabPFN-2.5 to 3.5 | non-commercial | up to 1M rows, 20k columns | gated; cannot be a default |
| Mitra, TabDPT | Apache-2.0 (HF cards) | not checked | not tried |

TabICLv2 is the default. On this 4-core machine with one estimator, predicting 300 rows
takes 0.6 s at 20 columns, 5 s at 200 and 30 s at 1,000.

## Directions

- **B (amortised CCA)**: needs GPU-days of pretraining and a synthetic prior to defend.
  Not feasible with the stated compute.
- **C (frozen TFM embeddings / fine-tuning through EY)**: a TFM embeds a row only
  relative to a target, so without targets there is nothing to freeze; fine-tuning 28M
  parameters on a few hundred rows is not a CPU job.
- **A (TFM as the ACE smoother)**: no pretraining, any sklearn regressor, exact
  reduction to CCA with OLS. **Chosen.**

The honest novelty claim is small: ACE with a pretrained in-context smoother, plus the
changes needed to make that stable. It is worth shipping only as a useful method, not as
a new one.

## What would make me drop it

1. No regime, nameable in one sentence, where held-out correlation beats the best tuned
   baseline by more than seed noise.
2. The same algorithm with a random forest does as well, so the TFM adds nothing.
3. Held-out correlation on independent views does not centre on zero.

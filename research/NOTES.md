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

## What the prototype showed (`bash research/run.sh`; 3,210 fits, 10+ seeds)

**Stability.** Cross-fitting is not enough once iterated. On noise each fold predicts its
context mean, whitening scales those constants to unit variance, and the next regression
learns the fold pattern. Subtracting each test fold's mean prediction takes the training
correlation on noise from 0.69 to 0.13. Starting from view 2's principal components
rather than at random raises interaction from 0.10 to 0.22 and additive from 0.42 to 0.47
at 300 rows. In-sample regression gives training correlations of 0.94-1.00 whatever the
truth.

**Against criterion 1.** With 1,000+ rows and 10 features it matches the best baseline on
linear signal and beats all on additive (0.59 v 0.54 at 1,000) and interaction (0.56 v
0.29 at 1,000; 0.59 v 0.48 at 3,000). At 100 rows it loses on linear (0.25 v 0.44) and
additive. At 300 it ties on linear and additive; interaction succeeds on only 5 of 10
seeds. It loses to GAMCCA when the distortion is a per-feature transform. On real data it
wins five of six cells by at most 0.009 and ties on breast TCGA. At 500+ features every
method fails; ACE was screened to 100 features there.

**Criterion 2.** A forest in the same loop is well behind, except on the warped views at
300 rows. The TFM is doing the work.

**Criterion 3.** Held-out correlation on noise is -0.001 and 1 of 60 permutation p-values
is below 0.05. Training scores remain slightly optimistic (0.13), so a p-value must use
held-out rows.

**Components.** Extracted one at a time, each deflated against spline functions of the
earlier scores, so that component k is a new association and not a transform of an
earlier one; extraction stops at a later component whose out-of-fold correlation is not
positive. At 1,000 rows, 5 seeds, held-out second component (truth): two nonlinear
associations 0.55 (0.6), warped Gaussian 0.37 (0.5). With a single association (linear,
additive, interaction) no false second component appeared in 15 runs: 10 extracted none
and 5 were about 0 held out. GAMCCA and CCA, untuned, reach 0.19 or less on the real
second associations. A rough regressor does produce false ones: with 10 nearest
neighbours, about 0.5 held out on a single linear association in 10 of 10 seeds, because
smooth deflation cannot remove its irregular remainder. Above one component the reduction
to CCA holds only up to the spline's fit to noise. A real association that is a smooth
function of an earlier score is excluded.

**Three views** (one design of ours, untuned baselines, ceiling 0.8): 0.74, against
GAMCCA 0.42 and MCCA 0.20.

**Cost.** 40-180 s to fit on four CPU cores, 2.5-9 s to transform 2,000 rows. Batched
permutation importance is 5-7 times faster than one call per feature (24 s at 100).

## Limits of the evidence

One design per signal type, correlation 0.6. Width was varied only at 300 rows. The
winning regime was read off the grid, not chosen beforehand. TFM-ACE had one
configuration against eight per baseline. Ten times the early-stopping patience and step
cap for DCCA-MLP left it at or below its benchmark score, so the interaction and additive
gaps over it are not an artefact of stopping early.

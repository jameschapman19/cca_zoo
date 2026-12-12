# TabJoint on a T4: result

TabJoint is TabPFN v2's network making the cards, a small adapter, and our kernel head
(one Gaussian per context row on normal scores). It was trained for 7 hours on one
Kaggle T4 in two arms, as fixed in `DESIGN.md`. It trails chained TabPFN by a median
**0.074 nats per cell** on whole rows over the 23 real tables, down from 0.124 for our
best earlier model. That's the middle band of the design: consistency has a modest,
measured price. The case rests on missing patterns, discrete columns and exact derived
quantities, which is what the frontier suite (`results/frontier`) measures.

Every number here is paired task by task with the baseline it's compared against.
Copula scores on identical tasks agree to 1e-4 in every file. `summarise.py` computes
everything below and writes `summary.json`, `headline.png` and `missing.png`.

![headline](headline.png)

## Which arm

The fine-tuned arm (a trainable copy of TabPFN makes the cards, peak learning rate 1e-5)
ended at a synthetic validation excess of 0.362 nats per cell. The frozen arm crashed
after 146 minutes (step 13,000), when a covariance in the kernel head failed its
Cholesky factorisation during validation. Its last validation was 0.380, and its curve
was noisy throughout. At matched wall-clock time, the fine-tuned arm was already ahead
(0.373 at 115 minutes), despite taking 38 steps a minute against the frozen arm's 68.
By the design's rule, the fine-tuned arm is the one reported. It's chosen on synthetic
validation, not on the real tables, so the crash doesn't change the primary result.
The frozen arm's real-table score isn't available.

## Primary: whole rows on the 23 continuous tables

| Model | Median lead of chained TabPFN, nats per cell | View 2 given view 1 | One column given the rest |
|---|---|---|---|
| TabJoint, 4-member powered ensemble | **0.074** | 0.108 | 0.151 |
| TabJoint, one pass | 0.074 | 0.110 | 0.150 |
| TabJoint at 60 minutes | 0.136 | 0.227 | 0.302 |
| TabJoint at 180 minutes | 0.073 | 0.119 | 0.130 |
| Causal-prior head, own body, 20 h CPU | 0.124 | 0.197 | 0.225 |
| Anchored head, own body, 10 h CPU | 0.138 | 0.197 | 0.193 |
| TabPFN marginals + kernel | 0.210 | 0.307 | 0.420 |
| TabPFN marginals + copula | 0.227 | 0.355 | 0.501 |
| Gaussian copula | 0.274 | 0.381 | 0.525 |

- **Per table.** TabJoint is within 0.05 of chained TabPFN on 9 of 23 tables and ahead
  on none. The six tables named in advance as expected failures are the six largest
  leads: video transcoding 1.00, miami housing 0.47, naval propulsion 0.35, forest fires
  0.33, diamonds 0.31 and superconductivity 0.30. Each improved on the causal-prior
  head; naval went from 1.19 to 0.35.
- **The gap no longer grows with the context.** The median lead is 0.067, 0.079, 0.070
  and 0.081 at 32, 64, 128 and 256 rows. Against our own body it grew with rows.
- **Attribution.** TabJoint and "TabPFN marginals + copula" share their marginals, so
  their difference is the dependence model alone. On the 17 tables where chained TabPFN
  leads that copula by more than 0.05, TabJoint closes a median 54% of the gap.
- **Training plateaued by 180 minutes.** The real-table lead went 0.136, 0.073, 0.074 at
  60, 180 and 420 minutes, and validation moved only 0.364 to 0.362 over the last 200
  minutes. More of the same training won't move the primary result.
- **The ensemble's median gain is zero.** Its gains are on the hard tables: naval 0.44 to
  0.35, video 1.13 to 1.00, california 0.15 to 0.12. The design expected 0.01–0.02 on
  the median.

## Missing patterns

Each held-out row is missing its own random set of cells, scored per missing cell; 16
held-out rows per task, tasks paired with `results/missing`.

![missing](missing.png)

| Lead over TabJoint, nats per missing cell (negative: TabJoint better) | 64 rows | 256 rows | Tables TabJoint wins (256 rows) |
|---|---|---|---|
| Chained TabPFN, unknowns as NaN | −0.246 | −0.293 | 19 / 23 |
| Same, averaged over 2 column orders | −0.178 | −0.249 | 19 / 23 |
| Chained TabPFN refitted per missing cell | +0.123 | +0.117 | 2 / 23 |
| TabPFN marginals + copula | −0.068 | −0.100 | 22 / 23 |
| TabPFN marginals + kernel | −0.078 | −0.086 | 22 / 23 |
| Anchored head, own body, 10 h CPU | −0.066 | −0.134 | 23 / 23 |

The design's bar was to beat the NaN chain, which costs about the same, and to come
within 0.05 of refitting at a tenth of its compute. The first half is met by a wide
margin. The second isn't: refitting stays 0.12 ahead, at about 61 TabPFN fits per task
against TabJoint's one forward pass. The baselines' seconds were measured on Kaggle
CPUs and TabJoint's on a T4, so they aren't comparable here; the frontier suite times
every scorer on the same CPU.

## Discrete columns kept (30 tables)

Chained TabPFN's median lead with discrete columns scored as level probabilities:

| | Whole rows | View 2 given view 1 | One column given the rest |
|---|---|---|---|
| over TabJoint | 0.162 | 0.268 | 0.318 |
| over the causal-prior head | 0.296 | 0.432 | 0.478 |

Training with a quarter of tasks discrete roughly halves the gap. Discrete columns still
cost about twice as much as continuous ones (0.162 against 0.074).

## Synthetic grid

Excess over the true density, nats per cell on whole rows, 64 tasks per setting:
linear 0.050, monotone 0.096, flow 0.155, causal 1.158. The grid mean is 0.365, against
0.377 for the 70-minute own-body kernel head and 0.415 for the anchored head. The
consistency gap is 6.6e-4, numerical integration error as before.

## Copying

Share of draws nearer the context than a fresh holdout row is (0.5 means no closer than
new data): 0.603 at 64 rows and 0.582 at 256, against 0.584 for the own-body kernel
head. A copier (context plus noise) scores 0.93–0.96. Near-exact copies reach 0.109 on
naval propulsion at 256 rows, but fresh rows from that table hit 0.212 because it
contains duplicate rows; elsewhere TabJoint's copies are at most 0.021.

## The frozen arm's crash

`torch.linalg.cholesky` rejected a kernel covariance at validation step 13,000 ("the
leading minor of order 8 is not positive-definite"). The kernel head built each row's
neighbour scatter by expanding it into second moments, E[zzᵀ] − z E[z]ᵀ − E[z] zᵀ + zzᵀ,
which cancels in float32. When the network learns sharp kernels along near-deterministic
relations, which is what the causal prior teaches, the true scatter is nearly singular
and the expansion comes out slightly indefinite. On the frozen arm's step-12,500
checkpoint, every causal-task covariance's least eigenvalue already sat at the 1e-4
noise floor, and one fell below it (9.97e-5). The learned bandwidth, which scales the
scatter, then grew enough to push it past the floor.

The fix computes the scatter as a weighted sum of centred outer products, which is
positive semidefinite in floating point. On 1,024 rows along a line through a far-off
point, the expansion is indefinite on every row (least eigenvalue −3.9e-5) and the
centred form's worst rounding is −2.9e-8. Both checkpoints' log-likelihoods are
unchanged to 3e-5 nats. The fine-tuned arm never hit the failure; its results stand.

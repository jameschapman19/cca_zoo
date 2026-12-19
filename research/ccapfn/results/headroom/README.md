# Headroom: how much could a richer kernel head buy?

An upper bound, not a trained result. The GPU-trained control TabJoint is run once per task, and the head's fit inputs are captured. Per-task "knobs" are then tuned by Adam on up to 256 **spare rows of the same table**, taken from outside both the context and the held-out rows, and the held-out rows are rescored. No network ever sees those spare rows, so a gain here says what the head's family *could* do with ideal settings, not what it will learn to do.

Variants, each adding to the one before:

| Variant | What is tuned per task |
|---|---|
| base | nothing (the trained head, rescored in float64 on CPU) |
| tuned | the six table-level settings plus the variance floor |
| shapes | a bandwidth for each column |
| levels | a geometric level kernel per discrete column (Aitchison–Aitken style), discrete benchmark only |

Grid: widths 4 and 8, contexts of 64 and 256 rows, 16 tasks per setting, 64 held-out rows. Settings with fewer than 64 spare rows are skipped (forest fires at 256 rows had 5 and overfitted). Leads are chained TabPFN's per-cell log-likelihood minus ours, so lower is better and negative means we lead. The base differs from the GPU scores by about 0.008 (float64 CPU against GPU), so gains are measured against our own base.

## Results

Median whole-row lead over the tables scored here:

| Benchmark | base | tuned | shapes | levels |
|---|---|---|---|---|
| Continuous (12 tables) | 0.174 | 0.162 | 0.134 | — |
| Discrete kept (11 tables) | 0.273 | 0.225 | 0.159 | 0.143 |

Median share of the gap closed, over tables where the base trails by more than 0.05: continuous 7% (tuned) and 14% (shapes); discrete 8%, 59% and 60%.

![headroom](headroom.png)

## Reading

- **The table-level settings are already near their best.** Tuning them per table moves the median by about 0.01. Naval propulsion is the one exception.
- **A bandwidth per column is the lever.** It closes most of the gap on the tables we lose worst: video transcoding (1.22 to 0.15, continuous), fps benchmark (1.06 to 0.07), airfoil (0.59 to 0.20), naval propulsion (0.40 to 0.03–0.13). On energy efficiency it overtakes TabPFN by 0.30. These are tables where some columns are near-deterministic functions of others and need a much tighter kernel along them than across them, which one bandwidth per row can't give.
- **Some gaps it doesn't touch.** Diamonds, superconductivity, kings county, grid stability and california housing move by 0.01–0.07 at most. Whatever TabPFN gets right there isn't a matter of shape.
- **The level kernel isn't worth its complexity.** On top of per-column bandwidths it helps on 3 of 11 discrete tables (airfoil, fps benchmark, video transcoding) and hurts on 7, and the median gain (0.016) is about the size of the noise. Interval mass on a well-shaped Gaussian already handles discrete columns.

## Caveats

This tunes on spare rows from the very table being scored, so it is optimistic: the gain a network can realise from the context alone will be smaller. Medians here aren't comparable to the 0.068 headline, which covers all 23 tables at more settings. One trained model, one seed.

## What follows

The per-column bandwidth is now built into `KernelHead` (`head.shape`, zero-initialised so old checkpoints load unchanged). Before any GPU run, a short CPU training run warm-started from the control checkpoint has to show the head learns these bandwidths from the context and moves the real-table gap by at least 0.02 in the median.

## The bandwidth selector (select)

`select` is a candidate for the head itself, not an upper bound. It chooses each column's bandwidth from the context alone, by leave-one-out likelihood: the widths that make each context row most probable under the other rows' kernels, with those kernels rebuilt without the scored row (each kernel's shape is the scatter of its neighbours, so leaving that in leaks the row) and exact duplicates of the scored row left out. No spare rows and no training. It was checked against a brute-force refit without each row, and run on Kaggle CPU (`kaggle_select.py`, commit 8fada4c) on the same tasks, with the base scores reproducing exactly.

| Benchmark | base | select | shapes (upper bound) |
|---|---|---|---|
| Continuous: median lead | 0.174 | 0.175 | 0.134 |
| Continuous: mean lead | 0.291 | 0.247 | 0.159 |
| Discrete kept: median lead | 0.273 | 0.272 | 0.159 |
| Discrete kept: mean lead | 0.460 | 0.358 | 0.140 |

Share of the upper bound's per-column gain the selector recovers, on tables where that gain exceeds 0.02: video transcoding 41% (continuous) and 54% (discrete), miami housing 67%, airfoil 56%, energy efficiency 46%, fps benchmark 23%, naval propulsion 7–12%. Elsewhere it changes the lead by at most 0.02, slightly worse on diamonds and abalone (0.02).

**Verdict against the pre-set rule: fail on the median, pass on the hard tables only in part.** The median doesn't move because the gain is concentrated: four or five tables gain 0.07–0.45 nats per cell, and the rest have nothing to gain from per-column widths. The mean lead falls by 0.04 (continuous) and 0.10 (discrete). Half the upper bound is reached on miami housing, airfoil and video transcoding (discrete), not on fps benchmark or naval propulsion.

## Student t kernels (tails, both)

`tails` swaps each Gaussian kernel for a multivariate Student t with one degrees-of-freedom setting per task, on top of `tuned`; `both` does the same on top of `shapes`. The t is closed under marginalising and conditioning, so every answer stays exact and consistent; as the degrees of freedom grow it becomes the Gaussian, so it can only help an upper bound. Same tasks, spare rows and tuning as above (`kaggle_select.py` with `VARIANTS="base,tails,both"`, commit 5eaa4ed); base scores reproduce within 4e-5.

| Benchmark | base | tuned | tails | shapes | both |
|---|---|---|---|---|---|
| Continuous: median lead | 0.174 | 0.162 | 0.127 | 0.134 | 0.086 |
| Continuous: mean lead | 0.291 | 0.244 | 0.194 | 0.159 | 0.048 |
| Discrete kept: median lead | 0.273 | 0.225 | 0.202 | 0.159 | −0.072 |
| Discrete kept: mean lead | 0.460 | 0.397 | 0.365 | 0.140 | 0.002 |

- **Heavy tails and per-column widths are complements.** Either alone closes part of the gap; together they close far more than the sum on the near-deterministic tables: video transcoding goes from TabPFN leading by 1.22 to us leading by 0.80 (continuous), fps benchmark from 1.06 to −0.23, airfoil from 0.59 to −0.13, naval propulsion from 0.40 to −0.01. A kernel that is thin along a near-exact relation gives rows slightly off it almost no density unless its tails are heavy.
- **Tails alone help where widths don't.** Superconductivity's lead falls from 0.36 to 0.24 with tails and barely moves with widths; the same holds less strongly for naval propulsion and kings county.
- **Still untouched:** diamonds (0.33 continuous, 0.56 discrete), kings county (0.17), grid stability (0.13), california housing (0.12). Nothing about kernel shape moves these, which points at the marginals or at TabPFN's features rather than the head's family.
- **One unstable setting:** forest fires at 256 rows, where spare-row tuning of per-column widths overfits (one task scores −630); the summary drops settings with fewer than 64 spare rows, which covers it.

With discrete columns kept, the upper bound puts the median table ahead of chained TabPFN. That is an upper bound, tuned on 256 spare rows of each table. The realisable version extends the selector to choose the degrees of freedom from the context too, by the same leave-one-out likelihood, and is the next CPU test.

## Product kernels: can the dependence live in the mixture alone?

The histogram-mixture proposal makes each context row's kernel a product over columns, so all dependence between columns has to come from mixing the rows. `product` and `product_tails` are `shapes` and `both` with every kernel's covariance cut to its diagonal, widths (and tails) tuned on the same spare rows (commit 4f719f2; the trained head reproduces to within 4e-5). The rule set beforehand: products within about 0.02 of the full-covariance kernels on the median table make the histogram-mixture head the design.

| Chained TabPFN's lead (nats per cell) | full covariance, widths | + t tails | product, widths | + t tails |
|---|---|---|---|---|
| Continuous, median | 0.134 | 0.086 | 0.295 | 0.228 |
| Continuous, mean | 0.159 | 0.048 | 0.342 | 0.185 |
| Discrete kept, median | 0.159 | −0.072 | 0.210 | 0.127 |
| Discrete kept, mean | 0.140 | 0.002 | 0.193 | 0.043 |

**Verdict: product kernels fail.** On continuous tables they lose 0.14 nats per cell in both median and mean to the tilted kernels, and the loss sits where dependence is smooth and strong: miami housing 0.40, naval propulsion 0.34, diamonds 0.31, california housing 0.21. With 64–256 rows, axis-aligned boxes are too coarse to trace a tilted relation. On discrete-heavy tables they nearly tie (Moneyball, fifa, student performance, fps benchmark within 0.01), which is where a histogram head would be natural, but the discrete median is misleading: it crosses zero on naval propulsion, and the mean gap is 0.04. Tilted kernels earn their complexity; the histogram-mixture head as pure products is out.

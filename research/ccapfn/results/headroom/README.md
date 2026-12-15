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

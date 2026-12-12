# Kernel head beyond its training sizes: power laws in n

The kernel head is trained on 32–256 context rows. Scored at 512 and 1,024
rows, its excess over the true density flattened on linear tasks (about 0.012
nats per cell) while the classical copula kept improving, and at 1,024 rows
the copula beat it. A kernel density's bandwidth and shrinkage should change
with the number of rows, as Silverman's rule shrinks the bandwidth like
n^(−1/(c+4)), but the head's settings had no direct way to see n.

The change (`joint.py`, `KernelHead.fit`): each setting is a learned value plus
a learned slope times log(n / 128), where n is the number of context rows, and
the kernel's variance is also multiplied by (n / 128)^(−2/(c+4)) for c
columns, Silverman's rate. The slopes start near zero, and a warm start from
a head trained without them keeps all its other weights.

**Test.** Both heads continue the same 70-minute own-body kernel head
(`results/kernel_vs_anchored/kernel.pt`) for 40 minutes on the same task
stream (seed 1, 32–256 rows), one with the change and one without, then are
scored on the same synthetic tasks at 128–1,024 rows: 16 tasks per cell, 64
held-out rows each, widths 4 and 8.

![kernel rates](kernel_rates.png)

Change in excess, new minus old, nats per cell, mean over widths 4 and 8
(negative is better):

| Kind | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|
| linear | −0.002 | −0.001 | −0.001 | +0.000 |
| monotone | −0.000 | +0.001 | +0.000 | +0.002 |
| flow | +0.000 | +0.002 | −0.001 | −0.002 |
| causal | +0.004 | −0.004 | −0.007 | −0.038 |

**Neutral in the training range, a small gain on causal tasks beyond it.** On
linear, monotone and flow tasks the two heads agree to within 0.004 at every
size. On causal tasks, where the excess is about 1 nat per cell, the new head
is better past 256 rows at both widths (−0.008 and −0.006 at 512, −0.043 and
−0.033 at 1,024, for widths 4 and 8). The slopes did train: their output weights grew about 40
times from initialisation.

**It doesn't fix the linear plateau.** At 1,024 rows with 4 columns per view
the copula is still better than either head (0.006 against 0.008 without the
change and 0.012 with it). On
Gaussian data the best kernel density is a single Gaussian, which the head can
reach only by shrinking every centre fully to the mean; it doesn't learn to do
that from tables of 256 rows or fewer.

**Kept** for the GPU run: it costs nothing where the run is scored (32–256
rows) and helps the hardest tasks at larger contexts. The 1,024-row tasks are
drawn per size, so the copula's curve is not monotone in n; compare heads
within a size, not across sizes.

Reproduce from research/ccapfn: `python results/kernel_rates/summarise.py`,
after `evaluate_joint.py --rows 128,256,512,1024 --tasks 16 --held-out 64`
on each head (`old.json`, `new.json`).

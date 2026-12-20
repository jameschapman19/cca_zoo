# Training the cluster head longer, at 64 and 128 clusters: design

The heavy-tailed cluster head (`../tabjoint_tilted`, `tilted_t`) cut chained
TabPFN's median lead on the 23 continuous tables from 0.065 to 0.037 nats per
cell, and its median was still falling when training stopped (0.054 at 60
minutes, 0.049 at 180, 0.037 at 420). It still loses to the t-kernel head on
the near-deterministic tables. This run asks two things on one session.

**Arms** (`kaggle_tabjoint_longer.py`, one T4 each). Both continue
`../tabjoint_tilted/tilted_t/joint.pt` with a fresh warm-up and cosine
schedule (TabPFN copy at 1e-5, head at 1e-3), a new task stream (seed 1) and
otherwise the tilted run's settings, for 510 minutes.

- `long64`: 64 clusters, as before.
- `long128`: 128 clusters; the extra 64 start from repeated copies of the
  checkpoint's cluster seeds (a CPU smoke run scored within 0.001 of the
  64-cluster arm at step 20).

**Scoring** exactly as `../tabjoint_tilted/summarise.py` scores the tilted
run: chained TabPFN's whole-row lead per table on the 23 continuous and 30
discrete-kept real tables (four-pass ensembles), and the synthetic grid's
excess over the exact density, with models also kept at 60 and 240 minutes.

**Reference:** `tilted_t` at 420 minutes: continuous median 0.0366, discrete
median 0.1529, synthetic grid 0.3553, and a mean lead of 0.520 on the three
near-deterministic tables (video transcoding 0.806, naval propulsion 0.347,
miami housing 0.407; the t-kernel head scores 0.450 on these).

**Criteria.**

1. **Longer training helps:** `long64`'s continuous median falls at least
   0.005 below 0.0366.
2. **More clusters help where the gap is:** `long128`'s mean lead on the three
   near-deterministic tables is at least 0.02 below `long64`'s, and its
   continuous median is no more than 0.005 above `long64`'s.
3. **No loss elsewhere:** the adopted arm's discrete median and synthetic grid
   each rise by no more than 0.01 against the reference.

**Decisions.**
- 1 and 3 pass: the longer checkpoint replaces `tilted_t`, and the
  benchmarks for consistency, missing data, anomalies and multiple targets
  are rerun on it.
- 2 passes as well: 128 clusters become the default, and the CPU
  shrinkage-versus-capacity check decides whether to go further.
- 1 fails: the head has converged at this budget; the remaining gap is the
  head's shape, not training, and the next change is to the head.

My expectation, stated before the run: criterion 1 passes, with the median
around 0.028; criterion 2 is a coin flip, because with at most 256 context
rows extra clusters may mostly duplicate each other.

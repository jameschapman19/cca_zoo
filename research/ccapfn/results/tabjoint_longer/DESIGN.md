# Training the cluster head longer, with a lower variance floor: design

The heavy-tailed cluster head (`../tabjoint_tilted`, `tilted_t`) cut chained
TabPFN's median lead on the 23 continuous tables from 0.065 to 0.037 nats per
cell, and its median was still falling when training stopped (0.054 at 60
minutes, 0.049 at 180, 0.037 at 420). It still loses to the t-kernel head on
the near-deterministic tables: video transcoding, naval propulsion and miami
housing.

**Why, from a CPU check with no network** (`nearexact.py`, `nearexact.json`).
On the benchmark's own tasks from six tables, with the copula's kernel
marginals, tilted clusters fitted by plain EM were compared with one bump per
row. Three possible causes were varied: the least variance each cluster gives
a column, how hard each cluster's shape is pulled to the table's, and the
cluster count. At 256 context rows:

- **The floor matters most.** The head adds 1e-4 to every column's variance
  in normal scores (a standard deviation of 0.01). At 1e-6, the best cluster
  fit gains 0.6 nats per cell more on naval propulsion (1.07 to 1.66 with 8
  columns, 1.03 to 1.73 with 16) and up to 0.1 on video transcoding. It
  changes nothing on miami housing or on the three tables where clusters
  already win (abalone, california housing, kin8nm).
- **Cluster count matters less.** 64 and 128 clusters are within 0.05 of each
  other everywhere; video transcoding prefers more, naval propulsion 16.
- **Clusters are not the wrong shape for these tables.** With a low floor,
  plain EM clusters beat one bump per row on all three near-deterministic
  tables at 256 rows. The trained head's loss there comes from its settings,
  not its family.

**Arms** (`kaggle_tabjoint_longer.py`, one T4 each). Both continue
`../tabjoint_tilted/tilted_t/joint.pt` with a fresh warm-up and cosine
schedule (TabPFN copy at 1e-5, head at 1e-3), a new task stream (seed 1) and
otherwise the tilted run's settings, for 510 minutes.

- `long64`: the head as it is, floor 1e-4.
- `low64`: the same head with floor 1e-6 (`--head tilted_low`); a CPU smoke
  run from the checkpoint trained cleanly and validated within 0.001 of
  `long64`.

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
2. **A lower floor helps where the gap is:** `low64`'s mean lead on the three
   near-deterministic tables is at least 0.02 below `long64`'s, and its
   continuous median is no more than 0.005 above `long64`'s.
3. **No loss elsewhere:** the adopted arm's discrete median and synthetic grid
   each rise by no more than 0.01 against the reference.

**Decisions.**
- 1 and 3 pass: the longer checkpoint replaces `tilted_t`, and the
  benchmarks for consistency, missing data, anomalies and multiple targets
  are rerun on it.
- 2 passes as well: the low floor becomes the default and `low64` is the
  checkpoint carried forward.
- 1 fails: the head has converged at this budget, and the next gain has to
  come from the head itself.

My expectation, stated before the run: criterion 1 passes, with the median
around 0.028; criterion 2 passes on the strength of naval propulsion, with
video transcoding moving less and miami housing not at all.

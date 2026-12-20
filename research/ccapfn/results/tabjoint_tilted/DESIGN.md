# Tilted clusters as TabJoint's head: design and pre-registered criteria

On our small body, 64 tilted clusters (TabCensus test 5, `../tilted/README.md`)
matched the row-anchored head: 0.105 against 0.104 on synthetic tables, ahead
of the copula on 22 of 23 real tables like it. This run asks whether they hold
up on TabPFN's body against the current best TabJoint head, the t-kernel head
(`../tabjoint_tails`, seed 0), and against chained TabPFN.

**Arms** (`kaggle_tabjoint_tilted.py`, one T4 each). Both use
`joint.CensusHead(tilt=True, warps=False)` with 64 clusters and three EM
rounds on TabPFN's marginals and fine-tuned table cards, from
`results/tabjoint_gpu/tuned/joint.pt` (the head starts fresh; the adapter and
the TabPFN copy load), seed 0, the t-kernel run's task stream, rows, causal
and discrete shares, cells, learning rate and 420 minutes.

- `tilted`: Gaussian clusters.
- `tilted_t`: multivariate t clusters sharing one tail weight per table,
  read from the column tokens and starting at 28 degrees of freedom.

**Scoring**, exactly as `../tabjoint_tails/summarise.py` scores the t-kernel
head: chained TabPFN's whole-row lead per table on the 23 continuous real
tables and the 30 with discrete columns kept (powered four-member ensembles,
paired task by task with `../real_baselines` and `../discrete`), and the
synthetic grid's excess over the exact density (single model).

**Criteria**, for the better tilted arm against the t-kernel head's seed 0
(continuous median lead 0.065, discrete median 0.158, synthetic grid 0.357):

1. **Closes the gap:** the continuous median lead falls by at least 0.01.
2. **No loss with discrete columns:** the discrete median lead rises by no
   more than 0.01.
3. **Tails help clusters:** tilted_t's continuous mean lead is at least
   0.005 below tilted's.
4. **Synthetic:** the grid excess rises by no more than 0.01.

**Decisions.**
- 1, 2 and 4 pass: tilted clusters become TabJoint's head.
- 1 fails but the continuous median is within 0.01 of the t-kernel head's and
  2 and 4 pass: the heads tie on accuracy, and clusters are the choice where
  their fixed size matters (cost that does not grow with rows, a readable
  summary of the table).
- Otherwise the t-kernel head stays.

My expectation, stated before the run: a tie within 0.01, as on the small
body, with tilted_t ahead of tilted on the near-deterministic tables.

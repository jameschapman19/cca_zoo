# Tilted clusters as TabJoint's head: result

All four pre-registered criteria in `DESIGN.md` pass, so 64 heavy-tailed
tilted clusters (`--head tilted_t`) replace the t-kernel head as TabJoint's
head. Checkpoint: `tilted_t/joint.pt`. Figure: `change.png`. Numbers:
`summary.json` (`python results/tabjoint_tilted/summarise.py`).

Chained TabPFN's whole-row lead, nats per cell (lower is better):

| | t-kernel head | tilted | tilted_t |
|---|---|---|---|
| 23 continuous tables, median | 0.065 | 0.037 | **0.037** |
| 23 continuous tables, mean | 0.139 | 0.148 | **0.136** |
| 30 tables with discrete columns, median | 0.158 | 0.156 | **0.153** |
| 30 tables with discrete columns, mean | 0.207 | 0.225 | 0.215 |
| Synthetic grid, excess over the exact density | 0.357 | 0.357 | **0.355** |

1. Continuous median falls by 0.028 (needed 0.01): pass.
2. Discrete median falls by 0.005 (allowed to rise 0.01): pass.
3. tilted_t's continuous mean is 0.011 below tilted's (needed 0.005): pass.
4. Synthetic grid falls by 0.002 (allowed to rise 0.01): pass.

**What changed.** Clusters beat the t-kernel head on 16 of 23 continuous
tables, by up to 0.037 (abalone, fifa, california housing, forest fires).
They lose on the near-deterministic tables: video transcoding (0.107),
naval propulsion (0.061) and miami housing (0.043), which is why the mean
barely moves while the median falls by 43%. Heavy tails halve those losses
against Gaussian clusters (video transcoding 0.227 to 0.107), which is the
whole of criterion 3. A single network pass scores a median of 0.042; the
four-pass ensemble takes it to 0.037.

**Still training.** The median lead fell from 0.054 at 60 minutes to 0.049
at 180 and 0.037 at 420, while the t-kernel head was flat at 0.070 over the
same snapshots. A longer run is the cheapest next gain.

**Against my expectation.** I predicted a tie within 0.01, as on the small
body. On TabPFN's body clusters are clearly better on the median table and
still clearly worse on near-deterministic ones.

Raw Kaggle log: `kaggle_log.txt`; per-arm training logs and stage output in
`tilted/` and `tilted_t/`.

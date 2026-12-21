# Longer training and a lower variance floor

Both arms continue the heavy-tailed cluster head (`results/tabjoint_tilted/tilted_t`,
420 minutes) for 510 more minutes on two T4s, from the same checkpoint, seed
and data. `long64` keeps the head as it is. `low64` lowers the minimum
variance each cluster may have from 1e-4 to 1e-6, the change suggested by
plain EM in `nearexact.png`. Design and criteria: `DESIGN.md`. Run with
`python results/tabjoint_longer/summarise.py` from `research/ccapfn`.

![change](change.png)

## Results

All numbers are chained TabPFN's lead over the model in nats per cell; lower
is better. Ensembles average four passes.

| | 420-minute clusters | `long64` | `low64` |
|---|---|---|---|
| 23 continuous tables, median | 0.0366 | 0.0286 | 0.0293 |
| 23 continuous tables, mean | 0.1364 | 0.1328 | **0.1244** |
| Near-exact tables, mean (video, naval, miami) | 0.520 | 0.526 | **0.471** |
| Single pass, continuous median | 0.0424 | 0.0349 | 0.0348 |
| 30 tables with discrete columns, median | 0.1529 | 0.1458 | 0.1435 |
| Synthetic grid, excess over exact density | 0.3553 | 0.3485 | 0.3479 |

## Verdict

1. **Longer training helps: passes.** `long64`'s median falls 0.008, past the
   0.005 threshold.
2. **The low floor helps where the gap is: passes.** `low64` is 0.055 below
   `long64` on the near-exact tables (threshold 0.02), and its median is
   0.0007 above `long64`'s (allowed 0.005).
3. **No loss elsewhere: passes.** `low64`'s discrete median and synthetic grid
   both fall against the reference.

By the rules fixed before the run, the low floor becomes the default and
`low64` is the checkpoint carried forward (`low64/joint.pt`; `long64`'s was
not kept). The next step the rules name is rerunning the consistency,
missing-data, anomaly and multi-target benchmarks on it.

## What it shows

- **Almost all of the low floor's gain is on naval propulsion.** Its lead goes
  from 0.347 to 0.273, while longer training alone takes it to 0.400. Video
  transcoding gains 0.03 over `long64`. Miami housing gains 0.035 in both arms,
  so that comes from training, not the floor. My stated expectation (median
  near 0.028; criterion 2 on naval; video less; miami not at all) held except
  for miami.
- **The trained head realises a small part of what plain EM showed.** Plain EM
  with oracle-tuned settings gained about 0.6 nats per cell on naval from the
  low floor; the trained head gains 0.13 against `long64`. The near-exact
  tables still trail the chain by 0.27 to 0.77.
- **The medians of the two arms are indistinguishable** (0.0286 against
  0.0293). The low floor is free on ordinary tables and helps on near-exact
  ones, which is why it is adopted.
- **Correction to the tilted run's figure.** That figure plotted single-pass
  snapshots against the four-pass endpoint, which exaggerated the last step.
  Single pass throughout, the curve is 0.054, 0.049 and 0.042 at 60, 180 and
  420 minutes, then 0.035 at 930. It was still falling, but less steeply than
  shown.
- **Whether more training would help further is not established.** The
  continuation restarted the learning rate, which first made the head worse
  (0.045 to 0.047 at 60 minutes) and then annealed to zero. Synthetic
  validation was flat over the last 30 minutes, as it must be with a learning
  rate near zero.

## Files

`long64/` and `low64/` hold each arm's `real.json`, `discrete.json`,
`joint.json` (synthetic grid), `snapshots.json` (single-pass checkpoints at 60
and 240 minutes), `train_log.json` and `stdout.txt`; `low64/joint.pt` is the
adopted checkpoint. `summary.json` has every per-table lead, and
`kaggle_log.txt` is the session log.

# Realistic training tables: result

Design fixed before the run: `DESIGN.md`. Numbers: `summary.json`, from
`summarise.py`. Figure: `headline.png`.

## Verdict: no win for the realistic arm

Chained TabPFN's median per-table lead on whole rows, real tables, four-member
ensemble, paired task by task with `results/real_baselines`:

| | median lead | IQR | tables within 0.05 |
|---|---|---|---|
| first GPU run (start point) | 0.074 | | 9 of 23 |
| control, 7 h more | 0.068 | 0.019–0.240 | 10 of 23 |
| realistic, 7 h more | 0.074 | 0.020–0.245 | 9 of 23 |

The realistic arm is 0.006 *worse* than control and better on only 4 of 23
tables, against a pre-registered bar of 0.01 better and 14 tables. It fails
on every secondary endpoint too:

- **Hard tables.** Control is ahead on all six (video transcoding 0.95 vs 0.97,
  diamonds 0.30 vs 0.32, forest fires 0.30 vs 0.31, ...). Neither arm moves
  them much from the first run: the largest change is 0.06 on video transcoding.
- **Discrete benchmark** (30 tables): control 0.160, realistic 0.165, first run
  0.162. Realistic better on 5 of 30. The lattices in the TabICL tasks did not
  help on real discrete columns.
- **Synthetic grid**: 0.361 control, 0.364 realistic, 0.365 first run, inside
  the 0.01 allowance. Consistency gap 6e-4 for both, numerical error as before.
- **Snapshots.** Control got worse first (0.083 at 60 min, 0.086 at 180 min)
  and recovered as the learning rate decayed, ending 0.006 below where it
  started. That is a warm-restart dip, not learning. Realistic sat at
  0.072–0.073 throughout. Single snapshot evaluations differ by about 0.005
  from noise alone, so neither arm's final number is clearly different from
  the 0.074 it started at.

## Reading

By the rules fixed in DESIGN.md this is "both flat": the gap to chained
TabPFN on real tables is not coverage of the kind TabICL's prior provides,
even with rounded columns and duplicate rows added, and it is not more
training. The TabICL probe (`results/prior_probe`) already showed the head is
nearly lossless on smooth generated tables, so what is left sits in a few
real tables whose structure neither prior generates and the per-row Gaussian
family may not be able to express: near-deterministic relations (naval,
video transcoding), geography (miami, kings county) and heavily discrete
columns (diamonds, the discrete benchmark). Next steps per the design: a
proper discrete component and richer local shapes in the head.

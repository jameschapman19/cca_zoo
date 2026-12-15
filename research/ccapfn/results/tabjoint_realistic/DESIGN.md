# Realistic training tables: design

Written before the run. Launcher: `kaggle_tabjoint_realistic.py`.

## Question

The fine-tuned TabJoint (`results/tabjoint_gpu`) trails chained TabPFN by a
median 0.074 nats per cell on the 23 real tables, and that gap stopped moving
after 3 of its 7 training hours while its synthetic validation kept improving.
On 40 tables from TabICL's prior, which it never trained on, the same model
trails TabPFN by only about 0.01 (`results/prior_probe`). So the head turns
TabPFN's features into a joint almost losslessly on smooth tables, and the real
gap comes from what our training tables lack. Does training on realistic
tables close it?

## Arms

Both continue the fine-tuned checkpoint (warm start, TabPFN copy tuned at
1e-5, head at 1e-3, fresh cosine schedule) for 420 minutes on one T4 each,
with the same seed and shapes. One factor differs:

- **control**: the earlier run's task stream (half CCA, half causal, a
  quarter with discrete columns, missing cells on). Any gain from more
  training alone shows here.
- **realistic**: half of each batch cut instead from a bank of 40,000 tables
  from TabICL's prior (random MLP and tree SCMs, noise down to 1e-4), with
  half those tasks putting about half their columns on a lattice of 2 to 16
  levels and a quarter repeating up to 30% of their rows.

## Endpoints

Primary: chained TabPFN's median per-table lead over each arm on whole rows,
the four-member ensemble, real tables with continuous columns, paired task by
task with `results/real_baselines`. The realistic arm counts as a win if it is
lower than control by at least 0.01 and wins on at least 14 of 23 tables.

Secondary:
- the same on the six tables named before the first run as expected failures
  (video transcoding, miami housing, naval propulsion, forest fires, diamonds,
  superconductivity);
- the discrete-columns benchmark (30 tables), where the lattices should help;
- the synthetic grid: the realistic arm should not be worse than control by
  more than 0.01 nats per cell on the grid mean;
- snapshots at 60 and 180 minutes, to see whether either arm is still moving.

## Reading the result

- Realistic wins, control flat: the gap is coverage, and the next step is
  more realism (categorical columns, heavier tails, geography-like clusters).
- Both flat: the gap is the head's family; next is richer local shapes and a
  proper discrete component.
- Both improve: the earlier run was undertrained after all; train longer.

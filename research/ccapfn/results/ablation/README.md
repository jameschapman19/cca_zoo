# Which parts of the kernel head earn their place

The realistic run's control TabJoint, with one component of its kernel head switched off at a time and the simplest thing put in its place, with nothing retrained or retuned (`ablate.py`, `headroom.KNOCKOUTS`, Kaggle CPU, commit ad4ae72). It runs on all 23 continuous tables and all 30 with discrete columns kept, on the headroom test's tasks (widths 4 and 8, 64 and 256 context rows, 16 tasks each). A component's cost on a table is how much chained TabPFN's lead on whole rows grows when it is off. `MODEL.md` writes the head down as a model, and `summarise.py` writes `summary.json` and `ablation.png`.

The rule was fixed beforehand: a component whose median cost is under 0.01 nats per cell on both benchmarks goes, because retraining without it could only recover more.

| Component switched off | Continuous median | Discrete median | Continuous mean | Discrete mean | Verdict |
|---|---|---|---|---|---|
| Neighbourhood shape (every kernel the table's covariance) | 0.029 | 0.073 | 0.166 | 0.179 | keep |
| Learned attention in neighbourhoods | 0.020 | 0.039 | 0.116 | 0.136 | keep |
| Distance in neighbourhoods | 0.028 | 0.029 | 0.024 | 0.031 | keep |
| Per-row bandwidths | 0.009 | 0.014 | 0.035 | 0.030 | keep |
| Shrinkage of the neighbourhood shape | 0.012 | 0.002 | 0.053 | 0.040 | keep |
| Pull towards the table's centre | 0.007 | 0.003 | 0.014 | 0.010 | **go** |
| Learned row weights | 0.007 | 0.006 | 0.007 | 0.008 | **go** |
| Row-count slopes on the table settings | 0.001 | 0.001 | 0.002 | 0.001 | **go** |

- **The core is the adaptive kernel shape.** Kernels shaped by each row's neighbourhood, with TabPFN's features choosing the neighbours through attention, are what the head is. Replacing them with the table's covariance costs 0.6–1.1 nats per cell on naval propulsion, video transcoding, miami housing and fps benchmark.
- **Distance and attention both matter,** in different places. Attention carries the near-deterministic tables; distance costs a steady 0.02–0.08 across many tables when removed.
- **Per-row bandwidths and the shape's shrinkage are kept but narrow.** Each matters a lot on a few tables (naval propulsion 0.4 for bandwidths; pumadyn 0.65 for shrinkage) and little elsewhere. Shrinkage even hurts on 8 discrete tables, so its strength is worth retuning, not removing.
- **Three components go:** the pull towards the centre, the learned row weights and the row-count slopes. None costs more than 0.07 on any table. The centre pull is the borderline one: it costs 0.04–0.07 on near-Gaussian tables (pumadyn, grid stability, kin8nm), where kernels should merge towards one Gaussian, and retraining without it has to confirm that the shrinkage of the shape can do that job.

Caveats: knockouts without retraining overstate a component's cost where the rest of the head leans on it, and they don't test components together. The three removals have to be checked jointly, retrained, before the head is frozen.

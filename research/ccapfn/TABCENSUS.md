# TabCensus

**It reads a sample and writes a census.** A network reads a table once and
writes M weighted imagined rows, called atoms. Each atom is a product of
one-dimensional distributions, one per column. That weighted list is the
census, and the census is the whole model. Every question about the table is
exact arithmetic on it: a row's probability, a marginal, a conditional, an
imputation, a sample. So the answers cannot contradict one another, and none
of them needs another pass through the network.

## Why a census

For exchangeable rows, de Finetti's theorem says the parameter is the
population: the distribution you would see with infinitely many rows. A census
is a finite stand-in for that population. As a model it is a mixture of M
product distributions, the latent class model (Lazarsfeld 1950; ESL §8.5 on
EM, §6.8 on mixtures), which approximates any joint density with enough atoms.
Classically it is fitted to each table by EM. TabCensus runs that EM with
a network inside it, trained across millions of synthetic tables, so the
network brings what it learned from all of them to each new table. That is
the amortisation TabPFN applies to single-target prediction, applied to the
whole joint.

## The model

A table has columns j = 1, …, c, and a row is x = (x_1, …, x_c). The census is
a set of atom weights π_m, summing to 1, with a distribution f_mj for each
atom m and column j:

    p(x) = Σ_m π_m Π_j f_mj(x_j)

In the MVP, each column has a monotone warp g_j to normal scores, and every
cell of an atom is a normal distribution on that scale:

    f_mj(x_j) = N(g_j(x_j); μ_mj, σ²_mj) · g_j'(x_j)

In the full version, each cell is instead a histogram on the column's own
scale. Discrete columns get a bar per level and missing cells get a bar of
their own, so no warp is needed.

## The forward pass: one per table

The input is the context table D: n rows × c columns, with missing cells
allowed.

1. **Encode, as TabPFN does.** Each context cell becomes a token: its value,
   standardised by its column, plus an observed-or-missing embedding, plus the
   column's identity. The identities are random vectors drawn on every call,
   so the model treats columns as exchangeable. In each of L layers, every
   cell attends to the other cells of its row, then to the cells of its
   column, then passes through an MLP. A summary row gives each column a
   token, which sets the column's warp g_j. The output is a token h_ij for
   every context cell and a warped value z_ij = g_j(x_ij).
2. **Start the atoms on data.** M context rows are drawn at random, without
   repeats while there are enough. Each atom starts on one of them: its
   means are that row's warped values, its spreads a bandwidth read from the
   table, and its token for each column that row's cell token plus a learned
   vector for the atom. These are EM's classic starting values (ESL §14.3.6).
3. **Iterate, three times:**
   - **E-step, exact.** Each context row is split across the atoms in
     proportion to π_m times its likelihood under the atom, over its observed
     cells only. The split is a softmax over atoms, so atoms compete for rows.
     Missing cells are simply left out, which is exact for product atoms.
   - **M-step, classical part.** For each atom and column: the weighted mean
     and variance of the cells the atom owns, shrunk towards zero and towards
     the bandwidth as a conjugate prior would, with strengths read from the
     table.
   - **M-step, learned part.** Each atom-cell token gathers the tokens of the
     cells it owns (a weighted average), and an MLP updates it from that
     average, its own token, and the classical statistics. The atoms then
     attend to one another within each column, so they can coordinate. From
     the updated token, the network corrects the atom's mean, spread and
     weight. These corrections start at zero, so the untrained head is plain
     EM.
4. **Read-out.** After the last iteration, the atoms' corrected means, spreads
   and weights are the census.

The output is the census {π_m, μ_mj, σ_mj} plus the warps. Encoding the
context costs what TabPFN pays. The iterations add order M·n·c·d per step.
This is neural EM (Greff, van Steenkiste and Schmidhuber 2017) amortised
across tables. Slot attention (Locatello et al. 2020) is the same loop with
learned similarities in place of likelihoods.

## Answers: arithmetic, no network

Write ℓ_mj(x_j) = log f_mj(x_j).

| Question | Answer |
|---|---|
| Probability of the cells S of a row | log p(x_S) = logsumexp_m [log π_m + Σ_{j∈S} ℓ_mj(x_j)] |
| Marginal of any columns | the same, with S those columns |
| Row with missing cells | the same, leaving them out of S: exact, no EM |
| Conditional of cells T given S | p(x_T \| x_S) = Σ_m w_m Π_{j∈T} f_mj(x_j), with w_m ∝ π_m Π_{j∈S} f_mj(x_j) |
| Imputation | draws from that conditional (multiple imputation), or its mean |
| New rows | pick m with probability π_m, then draw each cell from f_mj |
| Anomaly score | −log p(x) |
| Mutual information | Monte Carlo over the census's own samples, with exact log densities |

A conditional is attention over atoms: weight each atom by how well it matches
the known cells, normalising by the marginal, then mix the atoms' hidden
cells. Each query row costs order M·|S ∪ T|, which is linear in the columns.

## Training

1. Each step draws a batch of tables from the prior. These are linear,
   monotone, flow and causal (SCM) tasks with exact densities.
2. Each table's rows are split into a context of up to 256 rows and
   query rows.
3. Random context cells are hidden.

The loss is the negative log-likelihood of whole query rows under the census,
per cell. Every answer comes from the same mixture, so this one loss trains
all of them, and nothing is trained for a particular kind of query. It is the
PFN objective (Müller et al. 2022) with the whole row as the target. Its
minimiser is the prior's posterior predictive over rows, as closely as M
atoms can express it.

## Training

1. Each step draws a batch of tables from the prior. These are linear,
   monotone, flow and causal (SCM) tasks with exact densities.
2. Each table's rows are split into a context of up to 256 rows and
   query rows.
3. Random context cells are hidden.

The loss is the negative log-likelihood of whole query rows under the census,
per cell, backpropagated through the EM iterations. Every answer comes from
the same mixture, so this one loss trains all of them, and nothing is trained
for a particular kind of query. It is the PFN objective (Müller et al. 2022)
with the whole row as the target. Its minimiser is the prior's posterior
predictive over rows, as closely as M atoms can express it.

## Design choices, and why

- **Atoms compete for rows (an exact E-step).** The first version had the
  network write each atom from the table with no competition: each atom
  attended to the rows by a softmax over rows. Trained for 800 updates, its
  64 atoms collapsed onto one: their means differed by 0.007 on a scale of 1,
  which makes the census the independence model. It scored 0.226 nats per
  cell over the truth, against 0.112 for the anchored head and 0.19 for the
  copula. A softmax over atoms, as in EM and slot attention, makes atoms
  divide the rows instead.
- **Atoms start on data.** Identical starting atoms get identical updates.
  Starting each on a different context row breaks the symmetry, as EM's
  random-row start does, and as query selection does in DETR's descendants.
- **The network corrects a classical step rather than replacing it.** Plain
  EM on 32–256 rows overfits: per-table EM chosen by BIC loses to the copula
  at 32 rows. The network supplies what EM lacks at small n, namely how much
  to shrink, how wide to make each atom and how to move it, learned from the
  prior.
- **Atoms aren't tied to context rows.** In the kernel heads, each context row
  carries one bump. A census of M atoms can be smoother or finer than the
  data, and its query cost doesn't grow with n.
- **Product atoms: within an atom, cells are independent.** Marginals, missing
  cells and discrete columns are then exact and free, and the cost is linear
  in columns. All dependence comes from the mixture. That is the main risk,
  and the capacity tests measure it.
- **Warped normal cells in the MVP; histogram cells in the full version.** The
  histogram is one decoder for continuous and discrete columns, and allows any
  shape per cell.
- **Random starts give a posterior over censuses.** Drawing different starting
  rows gives a different census, so averaging several is a posterior over
  populations: a martingale posterior (Fong, Holmes and Walker 2023) without
  imputing rows one at a time.

## Where it stands

| | MVP: training now | Full version |
|---|---|---|
| Body | our 12-layer, d = 128 network (2.4M parameters), warm from v0 | TabPFN v2's pretrained network |
| Cells | normal on a per-column warp | histograms with a missing bar and discrete levels |
| Census | M = 64 or 256, three neural EM steps | the same, on TabPFN's cell tokens |
| Head | `--head census` in `joint.py` (`CensusHead`) | |

## The tests, pre-registered

**Test 1: does the network write a good census? (GPU)** Three arms, each with
the anchored all-kinds run's recipe and task stream (v0's K = 1 checkpoint,
seed 0, 8,000 cells, 2,893 updates), so each differs from that run in the
head alone:

- **census64:** the census head with 64 atoms;
- **census256:** the census head with 256 atoms;
- **em64:** amortised EM with a closed-form M-step and no network inside it
  (`--head population --rank 0`).

All are scored with the anchored head on 64 fresh synthetic tasks per
setting, against their exact densities and the Gaussian copula. The criteria:

1. **The census works:** census64's excess over the truth, across all kinds,
   is within 0.01 of the anchored head's.
2. **The network's M-step earns its place:** census64 beats em64 by at least
   0.005.
3. **Capacity matters:** census256 beats census64 by at least 0.005.
4. **It is coherent:** census64's martingale drift is no larger than the
   anchored head's.
5. **No collapse:** census64's atoms keep distinct means, with an effective
   number of atoms above 8 on the median task.

**Test 2: can the family represent real tables? (CPU, no network)** On every
OpenML-CTR23 table, with 8 and with 16 columns, EM fits M diagonal atoms
(M = 1 to 1,024) and 4 or 16 full atoms to up to 16,000 rows, scored on
held-out rows as the gain per cell over the Gaussian copula. The criterion:
diagonal atoms with M ≤ 256 beat the copula on the median table at both
widths. If they don't, product atoms are the wrong family for real data,
whatever the network does.

**Test 3: can the family represent synthetic tables?** This runs inside the
GPU session on its CPU: the same EM fits on 16,000 rows of tasks with exact
densities, scored against the truth.

**Decisions.**
- If criteria 1 and 5 pass and test 2 passes, build the full version on
  TabPFN's body.
- If test 2 fails, the family needs dependence within atoms, such as a few
  factor directions per atom, before anything else.
- If test 2 passes but criterion 1 fails, the family is fine and the network
  places atoms badly: try more EM steps or longer training.

## Results of tests 1–3, and test 5: tilted clusters

Tests 1–3 are in `results/census/README.md`. In short, census64 scored 0.133
against the anchored head's 0.104 (criterion 1 failed); it beat plain EM by
0.029 and 256 atoms beat 64 by 0.005; its drift was 0.0041 against anchored's
0.0036 (criterion 4 failed narrowly, census256's was 0.0009); no collapse.
Test 2 passed: diagonal atoms beat the copula on the median real table. But
4–16 full-covariance atoms beat the best diagonal fit on 15 of 23 real tables,
and on synthetic tables they reach half the gap to the truth with a tenth as
many atoms. The gap to anchored is largest on linear tables, where tilt
matters most, and training had nearly plateaued. So the rule's prescription
(more EM rounds or longer training) is tested alongside the change the
capacity results point to: tilted atoms.

**Tilted atoms.** `CensusHead(tilt=True)`, head `tilted`: each atom is a
full-covariance Gaussian on normal scores. The E-step scores each row's
observed cells under the atom's marginal on them; the M-step completes each
row's missing cells by their conditional means and covariances under the
atom, as EM with missing data does (ESL 8.5, 9.6), so the weighted scatter
stays positive definite, shrunk towards the bandwidth times the identity as a
normal-inverse-Wishart prior would. The network corrects centres, rescales
each column's spread keeping the atom's correlations, and corrects weights,
as before. Exactness checks: the chain rule holds, marginals integrate to
one, the masked E-step matches direct densities with missing cells, samples
and gradients are finite.

**Test 5 (GPU, `kaggle_tilted_gpu.py`).** Three arms on the same recipe and
task stream as test 1: `rounds5` (64 diagonal atoms, five EM rounds),
`tilted16` and `tilted64`. Scored with census64 and the anchored head on 64
fresh synthetic tasks per setting, by drift, and on the real OpenML-CTR23
tables. The pre-registered criteria, on all-kinds joint excess:

A. **Tilt closes the gap:** the better tilted arm is within 0.01 of the
   anchored head.
B. **Tilt earns its place:** the better tilted arm beats census64 by at
   least 0.01.
C. **More rounds help:** rounds5 beats census64 by at least 0.005.
D. **Coherent:** the better tilted arm's drift is no larger than the
   anchored head's.
E. **Few tilted atoms suffice:** tilted16 is within 0.005 of tilted64.

**Decisions.**
- A passes: tilted atoms become the head, and the next step is the full
  version on TabPFN's body.
- B passes, A fails: tilt is the right direction; train longer, with rounds5's
  setting if C passes.
- B fails: the atom route trails the row-anchored head on accuracy, and its
  case rests on coherence and cost alone.

**Test 5 result** (`results/tilted/README.md`). Tilted64 scored 0.105 against
the anchored head's 0.104 (A passes), beating census64 by 0.028 (B passes);
five EM rounds changed nothing (C fails); drift 0.0044 against 0.0042, within
run-to-run noise (D fails narrowly); tilted16 was 0.001 behind tilted64 (E
passes). On the real tables tilted64 is ahead of the copula on 22 of 23, like
the anchored head, with a median per-table gap to it of 0.003. Decision:
tilted atoms are the head; next, the full version on TabPFN's body.

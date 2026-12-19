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
Classically it is fitted to each table by EM. TabCensus writes it in one
forward pass instead, trained across millions of synthetic tables, which is
the amortisation that TabPFN applies to single-target prediction.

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

1. **Tokens.** Each context cell becomes a token: its value, standardised by
   its column, plus an observed-or-missing embedding, plus the column's
   identity. The identities are random vectors drawn on every call, as in
   TabPFN, so the model treats columns as exchangeable.
2. **Slots.** M slot rows are appended. Atom m's cell in column j starts as the
   masked token, plus a learned slot vector s_m, plus column j's identity.
3. **Body: L layers, as in TabPFN.** In each layer, every cell attends to the
   other cells of its own row, then to the context cells of its column, then
   passes through an MLP. Context rows never attend to slot rows, so the
   context is encoded once and the census never leaks into it. Slot rows
   attend to context rows, as TabPFN's test rows do.
4. **Atoms meet: 2 layers.** Within each column, the M atom cells attend to one
   another, so the atoms can divide the rows between them instead of
   duplicating each other. This is the role of self-attention among DETR's
   object queries (Carion et al. 2020). The layers start as the identity.
5. **Read-out.**
   - Each atom cell's token gives (μ_mj, σ_mj).
   - Each atom's average token gives a weight logit; a softmax over atoms
     turns these into π_m.
   - The context's summary token for each column gives that column's warp g_j.

The output is the census {π_m, μ_mj, σ_mj} plus the warps. Encoding the
context costs what TabPFN pays. The atoms add attention of order
M·c·(n + M + c).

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

## Design choices, and why

- **Atoms aren't tied to context rows.** In the kernel heads, each context row
  carries one bump. A census of M atoms can instead be smoother or finer than
  the data, and its query cost doesn't grow with n.
- **Product atoms: within an atom, cells are independent.** Marginals, missing
  cells and discrete columns are then exact and free, and the cost is linear
  in columns. All dependence comes from the mixture. That is the main risk,
  and it is what the capacity test measures.
- **Context never attends to slots.** This is TabPFN's rule for test rows. It
  means the context is read once.
- **Atoms attend to one another.** Without this, each atom is written blind to
  the rest and two atoms can cover the same rows.
- **Warped normal cells in the MVP; histogram cells in the full version.** The
  histogram is one decoder for continuous and discrete columns, and allows any
  shape per cell.
- **Learned slots give one census per table.** In the full version, noisy
  slots would give a different census per draw, and so a posterior over
  populations. That is a martingale posterior (Fong, Holmes and Walker 2023)
  without imputing rows one at a time.

## Where it stands

| | MVP: training now | Full version |
|---|---|---|
| Body | our 12-layer, d = 128 network (2.4M parameters), warm from v0 | TabPFN v2's pretrained network |
| Cells | normal on a per-column warp | histograms with a missing bar and discrete levels |
| Census | deterministic, M = 64 or 256 | noisy slots: a posterior over censuses |
| Head | `--head census` in `joint.py` (`AtomHead` with `mix=2`) | the same idea on TabPFN's cell tokens |

## The first test, pre-registered

There are three arms. Each uses the anchored all-kinds run's recipe and task
stream (v0's K = 1 checkpoint, seed 0, 8,000 cells, 2,893 updates), so each
differs from that run in the head alone:

- **census64:** the census head with 64 atoms;
- **census256:** the census head with 256 atoms;
- **atoms64:** 64 atoms that don't meet.

All three are scored with the anchored head on 64 fresh synthetic tasks per
setting, against their exact densities and the Gaussian copula. In training
validation, the anchored head scores 0.104 nats per cell over the truth and
the copula about 0.19.

The criteria, fixed before the run:

1. **The census works:** census64's excess over the truth, across all kinds,
   is within 0.01 of the anchored head's.
2. **Atoms meeting earns its place:** census64 beats atoms64 by at least
   0.005.
3. **Capacity matters:** census256 beats census64 by at least 0.005.
4. **It is coherent:** census64's martingale drift is no larger than the
   anchored head's.

If criterion 1 passes, the next build is the full version on TabPFN's body.
If it fails while the capacity test shows that 64 atoms fitted by EM come
close to the truth, the family isn't the limit: the network is placing the
atoms badly, which points to more meeting layers or longer training before
any change of family.

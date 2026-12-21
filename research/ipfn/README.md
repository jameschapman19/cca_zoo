# Interventional PFN

A prior-fitted network that predicts interventional distributions in small structural
causal models. It tests three things: whether interventional rows close the gap that
observational data leaves, whether choosing interventions by expected information
gain beats random choice, and whether penalising martingale drift helps either.

Layout: `prior.py` (SCMs, interventions, tasks, analytic do-distribution), `model.py`
and `train.py` (the PFN), `eval.py` (oracle, baselines and statistical checks),
`experiments/` (one script per milestone), and `tests/`.

Dependencies: PyTorch, NumPy, SciPy, Matplotlib, and `causal-learn==0.1.4.8` for the
PC baseline (added with approval at milestone 3). Run everything from this folder:

```
python -m pytest tests --no-cov
python -m experiments.m1_prior
python -m experiments.exp1 results/m2/brief/checkpoint.pt
```

## Milestone 1: prior and oracle

The simulator runs the mechanisms in topological order. The oracle computes the
do-distribution from a matrix inverse of the mutilated graph. These are two separate
code paths, so agreement between them tests both.

| Check | Result |
|---|---|
| Interventional queries, KS vs oracle, 4,000 SCMs × 2,000 samples | 4.8% rejected at 5%, 1.0% at 1%; p-values uniform (p = 0.18) |
| Observational marginals, 16,066 checks | 5.2% rejected at 5% (p = 0.31) |
| Backdoor adjustment, true graph, unconfounded | exact (max error 2e-7) |

![KS check](results/m1/ks.png)

### What observational data can't identify in this prior

![Identifiability](results/m1/identifiability.png)

Two obstacles, measured in the infinite-data limit from the exact covariance:

- **Hidden confounding.** With the true graph known, backdoor adjustment is biased on
  19% of random (cause, outcome) queries in confounded SCMs, by a median 0.81 per unit
  intervention. The other 81% are pairs the confounder doesn't sit between.
- **Markov equivalence.** Linear-Gaussian graphs are identified only up to
  equivalence. Without the graph, 46% of unconfounded queries have equivalent graphs
  that imply different effects. The prior's bounds cut this to 8%: weights in
  ±[0.5, 2] and noise sd in [0.1, 1] rule out most reversed graphs, because their
  implied weights or noise fall outside the support.

Implications for the next milestones:

- **Exp 1 should include unconfounded graphs.** Most of what interventions can
  add is about graph direction, not confounding.
- **Exp 1's confounded queries should be targeted** at the pairs the confounder
  biases; otherwise the signal is diluted about fivefold.
- **The prior's hard bounds are a shortcut a PFN can learn.** About 38% of
  unconfounded queries (46% − 8%) are identified by the bounds alone. That's correct Bayesian behaviour under
  this prior, but it won't transfer to real data. Widening the bounds, for example
  log-uniform noise over [0.05, 2] and Gaussian weights with a minimum magnitude,
  would shrink the shortcut.

### Choices where the brief left room

- **Do-values:** "the observational marginal's range, extended by 50%" is read as the
  95% range, mean ± 2 sd, widened to mean ± 3 sd.
- **Context:** one context size per batch, at most 200 rows, at least 16 of them
  observational. Observational rows come first; each interventional row sets one
  uniformly chosen present variable.
- **Masking and standardisation:** the first two rows are never masked, so every
  variable can be standardised from its observational cells.
- **Queries:** the outcome is a uniformly chosen present variable other than the
  cause.
- **Slots:** variables sit in 5 slots, the present ones first in a random order.
  Padding is never observed.

Two embedding questions are left for milestone 2. The model needs to know which slots
exist; the brief's per-cell inputs (value, intervention flag, observed flag) imply
this only indirectly, through padding never being observed. A query row also has to
say which variable is the target. Either add a target flag, or have the head output a
distribution per slot and pick the target's.

## Milestone 2: the PFN trains and approaches the oracle

Two runs on Kaggle CPU (commit 7192140), one per prior, each 640 minutes:
the brief's prior (110k steps) and the widened prior (121k steps), batch 32,
d_model 128, 4 layers, 4 heads (the small end of the brief's range). Each run is
validated every 5,000 steps on 256 fixed tasks per context type and size, drawn
from its own prior, against the exact interventional density. Logs, configs and
checkpoints are in `results/m2/{brief,widened}/`; the figure is
`results/m2/excess.png` (`python -m experiments.m2_curves results/m2/brief
results/m2/widened`).

The model input carries the two flags milestone 1 asked for: a per-cell flag for
whether the variable exists, and a target flag on query rows.

NLL above the oracle at the end, nats (brief prior / widened prior):

| Context | 32 rows | 64 | 128 | 200 |
|---|---|---|---|---|
| Half interventional, unconfounded | 0.155 / 0.151 | 0.074 / 0.082 | 0.052 / 0.053 | **0.042 / 0.047** |
| Observational only, unconfounded | 0.231 / 0.220 | 0.188 / 0.191 | 0.191 / 0.181 | 0.169 / 0.158 |
| Half interventional, confounded | 0.189 / 0.175 | 0.121 / 0.121 | 0.068 / 0.052 | 0.073 / 0.061 |
| Observational only, confounded | 0.316 / 0.301 | 0.273 / 0.269 | 0.267 / 0.222 | 0.275 / 0.213 |

- **It approaches the oracle when it has interventional rows.** On unconfounded
  graphs with 200 rows, half of them interventional, the excess is 0.042 nats and
  was still falling slowly at the end (0.090 at 5k steps, 0.047 at 50k, 0.042 at
  110k).
- **Observational data hits a floor, as milestone 1 predicted.** The
  observational-only excess stopped falling with training after about 40k steps,
  and barely falls with context size beyond 64 rows (0.188 to 0.169). More rows
  don't settle which way the edges point. Interventional rows do: from 64 rows on,
  the mixed contexts' excess keeps falling while the observational one doesn't.
- **Confounding adds to the observational floor.** At 200 rows a hidden
  confounder raises the observational excess from 0.169 to 0.275, while half
  interventional contexts stay at 0.073. This is the gap Exp 1 measures.

**What this doesn't settle yet.**
- The oracle knows the SCM, so some excess is the irreducible cost of learning
  it from 200 rows. The known-graph Bayesian regression baseline in the brief
  measures that cost; until it is built, "close to the oracle" has no exact
  target. For a linear-Gaussian outcome with a handful of parents it should be of
  order 0.01–0.02 nats at 200 rows, which would leave 0.02–0.03 for the PFN to
  close.
- The two priors are scored on their own tasks, so their numbers are not a test of
  the shortcut milestone 1 found (the brief's tight bounds identify 38% of
  unconfounded queries' directions). Scoring each checkpoint on the other prior's
  tasks tests it directly and needs no training.

## Milestone 3: Exp 1, observation against intervention

![Exp 1](results/m3/exp1.png)

The brief-prior checkpoint from milestone 2, scored on 1,024 fresh tasks per context
size, against two baselines in `eval.py`:

- **True graph, then regression.** The outcome is regressed on the cause and the
  cause's true parents (backdoor adjustment) with a conjugate Normal-inverse-gamma
  prior, and the parents are averaged over the observed rows. It's only valid
  without a hidden confounder, so it appears only in the left panel. It is the
  finite-data reference: what a learner who knew the graph would pay for 32–200
  rows.
- **PC, then regression.** PC (causal-learn, Fisher-z, alpha 0.05) learns an
  equivalence class from the observational rows. Local IDA (Maathuis et al. 2009)
  lists the cause's possible parent sets, each is adjusted for as above, and the
  densities are averaged with equal weight. This is the realistic pipeline.

The left panel scores every query of unconfounded SCMs. The right panel scores
confounded SCMs, and only the queries the confounder actually biases: those where
adjusting for the true observed parents is off by more than 0.1 outcome sd per cause
sd at infinite data, about a fifth of them. Bands are ±2 standard errors, clustered
by task. Numbers are in `results/m3/exp1.json`.

NLL above the oracle at 200 rows, nats:

| | PFN | PC, then regression | True graph |
|---|---|---|---|
| Unconfounded, half interventional | 0.040 | 0.131 | 0.015 |
| Unconfounded, observational only | 0.176 | 0.265 | 0.014 |
| Confounded and biased, half interventional | 0.126 | 0.276 | — |
| Confounded and biased, observational only | 0.478 | 1.027 | — |

- **Hypothesis 1 holds.** On the queries a confounder biases, observational data
  leaves the PFN 0.48 nats above the oracle at every context size from 32 to 200
  rows; more observations don't help. With half the rows interventional it falls
  from 0.28 to 0.13 and is still falling.
- **PC gets worse with more data under confounding, the PFN doesn't.** PC's
  observational excess rises from 0.62 to 1.03: more rows make it more confident in
  the wrong adjustment. The PFN's stays flat, which is what a calibrated posterior
  over unidentifiable answers should do.
- **The PFN beats the realistic pipeline in every cell,** by 0.03 nats (confounded,
  32 rows, half interventional) to 0.55 (confounded, 200 rows, observational).
- **On unconfounded graphs the PFN is 0.025 nats above a learner that knows the
  graph,** when half the rows are interventional (0.040 against 0.015). With
  observations only, the gap is 0.16, which is the cost of not knowing the edges'
  direction. Milestone 2 predicted 0.01–0.02 for the known-graph floor; it is 0.015.

**Caveats.**
- The known-graph baseline uses a vague Normal-inverse-gamma prior, not the SCM
  prior, so it is a reference rather than a strict lower bound. It can be beaten in
  principle by a learner that uses the prior's weight and noise bounds, as the PFN
  can.
- PC discovers the graph from observational rows only, and regresses on those plus
  rows where only the cause was intervened. It doesn't use the other interventional
  rows, which a joint causal-discovery method such as GIES would. So it is the
  realistic observational pipeline, not the best possible use of mixed data.
- When too few rows are jointly observed for a conditional-independence test (at 32
  rows with masking), PC keeps the edge rather than fail.
- The PFN was trained on the brief's tight prior, which milestone 1 showed leaks
  edge direction through its bounds. Part of its lead over PC on observational
  data may be that shortcut. Scoring the widened-prior checkpoint on widened tasks
  would show how much.


## Milestone 4: what's already done, and what's new

Searched December 2026. I read abstracts and summaries, not full papers, so details
below marked "abstract" are as stated there and no further.

**Close prior work, by hypothesis.**

| Work | Interventional rows in context | Predicts an interventional distribution | Chooses interventions | Drift |
|---|---|---|---|---|
| AVICI (Lorch et al., NeurIPS 2022, 2205.12934) | yes | no: a posterior over graphs | no | no |
| ABCI (Toth et al., NeurIPS 2022, 2206.02063) | yes | yes, for a target query | yes: EIG about the query | no |
| CAASL (Annadani et al., NeurIPS 2024, 2405.16718) | yes | no: graph | yes: RL policy, reward ≈ EIG about the graph | no |
| Do-PFN (Robertson et al., NeurIPS 2025, 2506.06039) | no: observational context | yes | no | no |
| CausalPFN (2506.07918), CausalFM (2506.10914) | no | effects (CATE) | no | no |
| MACE-TNP (Dhir et al., NeurIPS 2025, 2507.05526) | not stated (abstract) | yes, model-averaged | no | no |
| ALINE (Huang et al., NeurIPS 2025, 2506.07259) | not causal | — | yes: RL, reward = self-estimated info gain | no |
| ACE (Cooper & Velasquez 2026, 2602.02451) | yes | no | yes: DPO over candidate interventions | no |
| **CIDER-FM** (Gao et al., NeurIPS 2026, 2609.39523) | **yes** | **yes** | no | no |
| Nagler & Rügamer 2025 (2505.11325) | not causal | — | — | uses PFN resampling; notes PFNs are only approximately martingales |
| Chlon et al. 2025 (2507.11768) | not causal | — | — | positional encodings cause order dependence; without them it nearly vanishes |
| Kim et al. 2026, "From Drift to Coherence" (2606.17832) | not causal | — | — | **measures drift and fine-tunes it away** (LLMs, multiple choice) |
| Cho & Lee 2026 (2612.26212), Cho et al. 2026 (2612.26240) | not causal | — | — | repair drift at inference for frozen TabPFN and LLMs |

**H1, interventional rows close the gap: already done.** CIDER-FM is a PFN-style
causal foundation model that takes an observational dataset plus interventional
datasets and predicts the target's conditional interventional distribution. Its
abstract reports exactly our Exp 1 finding: experimental context beats
observational data alone. AVICI used interventional rows for structure learning
in 2022. So Exp 1 is a replication on a small, exactly solvable prior. What it adds
is modest: an exact oracle and known-graph floor, the observation that a calibrated
PFN stays flat where PC gets confidently worse under confounding, and milestone 1's
finding that tight weight and noise bounds leak edge direction.

**H2, active choice by EIG: the parts exist separately.**
- ABCI chooses interventions by EIG about a target causal query, the same objective
  as Exp 2. But it does full Bayesian inference over graphs and Gaussian-process
  mechanisms at every step, and models fully observed SCMs.
- CAASL, ACE and ALINE amortise the *choice* with a policy trained by RL or
  preference learning. CAASL targets the graph; ALINE isn't causal.

I found no work that does what Exp 2 specifies: greedy EIG about an interventional
query, computed from the PFN's own imagined updates, with no separate policy and
with hidden confounders in the prior. That is "ABCI with the posterior amortised by
a PFN". It is new as a combination, and cheap, but incremental.

**H3, a drift penalty: the training-time penalty exists for LLMs, the link to
active design doesn't.**
- Kim et al. (2026) measure drift under predictive resampling and fine-tune LLMs
  with a self-consistency loss that removes it, without losing accuracy.
- Cho and Lee (Dec 2026) repair drift in a frozen TabPFN at inference.
- Nobody I found penalises drift *while pretraining a PFN*, or tests whether
  coherence makes self-imagined EIG choose better experiments.

That last link is the most original claim in the brief, and the paper should be
built around it.

**Two risks the literature raises.**
1. **H3 may have little room.** Chlon et al. find that order dependence comes from
   positional encodings. Our model has none and is permutation-invariant over rows,
   by construction and test. That removes order effects but not drift: the
   martingale condition, E over imagined y of p(· | D + y) = p(· | D), is a
   separate requirement that permutation invariance doesn't imply. So drift should
   be measured on the milestone 2 checkpoint before Exp 3 is trained. If it is
   already near zero, Exp 3 can only show a null result.
2. **The novelty depends on CIDER-FM's details.** If its full paper also selects
   experiments, the H2 gap closes. Its abstract says nothing about selection.

**What this changes in the plan.**
- Exp 2 should add two reference policies alongside random choice. "Intervene on
  the target's parents" is what ACE's learned policy converged to. Exact EIG under
  the known-graph NIG model gives an upper reference on unconfounded graphs.
- Measure drift on the existing checkpoint first. It is a cheap CPU check that
  decides whether Exp 3 is worth GPU time.
- Frame the contribution as H3 → H2: coherence as a precondition for self-imagined
  experimental design, with Exp 1 as a sanity check rather than a result.

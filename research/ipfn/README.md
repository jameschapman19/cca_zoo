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

## Milestone 5: drift, then Exp 2 (active against random)

![Exp 2](results/m5/exp2.png)

**A model change the brief's Exp 2 needs.** Exp 2 imagines a row by "sampling
the row's variables one at a time from the model's own predictive, appending as
you go". That requires in-row conditionals, p(X_k | do(X_j = v), cells of the same
row drawn so far, D). But the brief's query rows show only their do-value, so the
milestone 2 model can't express them. Query rows can now also show some of their
own other cells (`PriorConfig.query_reveal`). The prior scores these against an
exact conditional oracle from the analytic do-joint (`prior.do_joint`, tested
against `do_moments` and by simulation).

The milestone 2 brief checkpoint was fine-tuned with half of all queries revealing
cells: 40,000 steps, learning rate 1e-4, `results/m5/reveal/`. The run was resumed
once from step 34,000; resuming is exact, so steps 34,001–35,000 appear twice in
its log. On revealed queries at 200 rows it went from 0.28 to 0.11 nats above the
exact conditional answer (0.49 to 0.25 with a confounder). Ordinary queries
didn't suffer: half interventional at 200 rows went from 0.042 to 0.036.

**Drift** (`experiments/drift.py`, `results/m5/drift_*.png`). For each query, M =
64 outcomes are drawn from the model's own predictive. Each is added as a context
row, and the average updated predictive is compared with the original. The table
reports that KL net of its Monte Carlo part, beside the size of one update.

| Context, nats | One update | Drift, milestone 2 model | Drift, fine-tuned |
|---|---|---|---|
| half interventional, 32 rows | 0.024 | 0.0012 (5%) | 0.0016 (7%) |
| half interventional, 199 rows | 0.0006 | 0.00003 (4%) | 0.00003 (5%) |
| observational, 32 rows | 0.086 | 0.0031 (4%) | 0.0027 (3%) |
| observational, 199 rows | 0.048 | 0.0044 (9%) | 0.0032 (7%) |

- **Drift is real but small:** 3–9% of a single update. The predictive mean moves
  significantly for 20–40% of queries, against 5% by chance, and slightly towards
  zero in observational contexts.
- **The brief's statistic at M = 8 is mostly Monte Carlo noise:** 0.010–0.017 in
  observational contexts, against a true drift of 0.002–0.004. Its noise part
  grows with the size of each update. Used unchanged as Exp 3's penalty, it would
  mostly train the model to ignore new rows rather than to be coherent. Exp 3
  should penalise the noise-corrected statistic, `kl - noise`.

**Exp 2** (`experiments/exp2.py`, fine-tuned model).
- **Setup.** 256 tasks per panel, each starting from 50 observational rows. The
  target is one do-distribution asked at 8 do-values. Each policy runs ten
  one-row experiments on the true SCM.
- **Policies.**
  - *Active* takes the candidate with the highest EIG: any present variable at
    ±1.5 or ±3 sd, with 8 imagined rows per candidate.
  - *Random* draws uniformly from the same grid.
  - *Direct* always intervenes on the target's cause at ±3 sd, alternating.
- **The known-graph EIG reference was dropped.** With backdoor regression on the
  true graph, only rows that intervene on the cause are informative, so that
  policy reduces to *direct*.

Paired differences over tasks (negative means active is better), nats per query
(SE):

| | after 1 experiment | 2 | 3 | 10 |
|---|---|---|---|---|
| Unconfounded, active − random | −0.059 (0.012) | −0.051 (0.011) | −0.039 (0.010) | −0.014 (0.005) |
| Unconfounded, active − direct | −0.001 (0.009) | +0.008 (0.006) | +0.005 (0.004) | +0.004 (0.003) |
| Confounded, active − random | −0.187 (0.031) | −0.220 (0.030) | −0.237 (0.028) | −0.104 (0.016) |
| Confounded, active − direct | +0.056 (0.022) | +0.075 (0.017) | +0.039 (0.012) | +0.009 (0.005) |

- **Hypothesis 2 holds against random choice.** Choosing by the PFN's own EIG
  reaches, after 3 experiments, a confounded target that random choice hasn't
  reached after 10 (0.28 against 0.32 nats above the oracle).
- **It trails the simple heuristic.** Always intervening on the cause is ahead
  by 0.04–0.08 nats over the first three confounded experiments. Active picks the
  cause 63–75% of the time and the outcome 16–22% of the time.
- **In-row training helped a little.** With the milestone 2 model, which never
  saw revealed cells (`results/m5/exp2_m2model/`), active trailed direct by 0.098
  rather than 0.075 after two confounded experiments, and by 0.012 rather than
  −0.001 after one unconfounded experiment. Both models beat random by similar
  margins.

**Why active trails direct.** A coherent, calibrated predictive makes greedy EIG
the choice that minimises the model's own expected NLL, so a fixed heuristic
shouldn't beat it by this much. Three explanations fit:
1. Monte Carlo noise in the EIG estimates: 8 imagined rows per candidate, argmax
   over 20 candidates.
2. Miscalibrated or incoherent imagined updates. This is exactly hypothesis 3's
   claim, and drift says the updates are 3–9% incoherent.
3. Greedy one-step choice.

Rerunning a subset with 32 imagined rows per candidate would separate 1 from 2
and 3 at little cost. If the gap survives, Exp 3 has a concrete target: a drift
penalty should shrink the active−direct gap, not just the drift.

*Correction, added after milestone 6:* this argument holds on average over the
prior, not on a selected panel. See "Follow-up: true outcomes" below.

## Milestone 6: Exp 3, the martingale penalty

**Hypothesis 3 isn't supported here.** The penalty cuts drift, but calibration
had nothing left to fix, and the choice of experiments doesn't measurably improve.

**First, is the active−direct gap just sampling noise?** (`results/m6/eig_m32/`,
milestone 5 model, confounded panel.) With 32 imagined rows per candidate instead
of 8, the gap after two experiments is 0.058 (0.015) against 0.075 (0.017). The
paired change in active is −0.017 (0.015), so noise explains at most part of it.
Scoring by expected entropy reduction, which equals the KL score in expectation
for a coherent model, does worse: by 0.055 (0.022) after two experiments. That
hints at incoherence but doesn't prove it, since the entropy score is also noisier.

**Setup** (`experiments/exp3.py`). Four arms are fine-tuned alike for 24,000 steps.
- **The penalty is noise-corrected**, `lambda * (kl - noise)`, not the brief's raw
  KL. At M = 8 the raw KL is mostly Monte Carlo noise (milestone 5).
- **λ ∈ {0, 0.1, 1} on the brief's imagined rows**, which hold only the do cell and
  the target.
- **One extra arm, λ = 1 on full rows**, imagines every cell, as the EIG does.

**Drift falls** (`results/m6/exp3/drift.png`). On full rows, λ = 1 trained on full
rows cuts it by 33–63%. Part of that is the model learning less from each new row:
its updates also shrink, by 19–25%. As a share of the update, drift goes from
2.9–7.1% to 1.4–5.9%. Training on the brief's rows transfers only partly to full rows.

**Accuracy and calibration don't move** (`calibration.png`, `training.png`). Excess
NLL is within 0.001 nats across arms. The PIT's KS distance is at most 0.0085 in
every arm, including the control.

**Active choice doesn't measurably improve** (`exp2.png`). Change in active − direct
against λ = 0, paired over 256 tasks, nats per query (SE). Negative means the
penalty helped:

| | after 1 experiment | 2 | 3 | 10 |
|---|---|---|---|---|
| Confounded, control's gap | +0.067 (0.022) | +0.077 (0.018) | +0.046 (0.014) | +0.008 (0.005) |
| λ = 0.1, target rows | −0.008 (0.004) | −0.017 (0.009) | −0.009 (0.006) | +0.001 (0.002) |
| λ = 1, target rows | 0.000 (0.007) | +0.005 (0.015) | −0.005 (0.010) | −0.001 (0.002) |
| λ = 1, full rows | −0.008 (0.008) | −0.017 (0.013) | −0.002 (0.010) | −0.002 (0.002) |
| Unconfounded, control's gap | −0.002 (0.008) | +0.011 (0.006) | +0.011 (0.006) | +0.003 (0.002) |
| λ = 0.1, target rows | +0.001 (0.003) | −0.003 (0.005) | −0.005 (0.005) | 0.000 (0.001) |
| λ = 1, target rows | +0.002 (0.006) | −0.003 (0.006) | −0.007 (0.005) | −0.002 (0.002) |
| λ = 1, full rows | −0.005 (0.005) | −0.001 (0.006) | −0.009 (0.005) | −0.001 (0.001) |

- **λ = 0.1 is the only hint**, at 2 SE after one confounded experiment. It is one
  of many comparisons, and more penalty on the same rows shows no gain. Fresh tasks
  would be needed before claiming it.
- **A modest benefit isn't ruled out.** After two confounded experiments, the 2 SE
  interval for λ = 1 on full rows runs from −0.043 to +0.010, against a gap of 0.077.
- **The gap measure slightly flatters the penalty.** Under λ = 1, *direct* gets
  worse by 0.001–0.007 nats on the confounded panel, which narrows the gap without
  better choices.
- **Active still beats random in every arm**, by 0.18–0.24 nats over the first three
  confounded experiments.

**What's left to explain the gap.** Neither sampling noise nor drift accounts for
most of it. The follow-up below tests greedy one-step choice and the model's beliefs.

**Limits.** One training seed per arm, linear-Gaussian SCMs with 3–5 variables, and
drift that was small to begin with. A model with larger drift could respond
differently.

**Provenance.** The full-row arm hit its time guard at step 20,758 and was finished
locally from its checkpoint. Kaggle's download limit blocked most Exp 2 outputs, so
all of those except the control's confounded panel were rerun locally with the same
seeds.

### Follow-up: true outcomes

**Greedy one-step choice isn't what makes active trail direct.** On the confounded
panel (milestone 5 model, 32 rows per candidate, `experiments/truth.py`), two
diagnostic policies replace the model's beliefs with the truth:
- *true_rows* draws each candidate's rows from the true SCM and keeps the model's
  score, KL(p(y | D + row) || p(y | D)).
- *true_gain* also scores by the true drop in NLL. It is the best one-step choice for
  this model, up to Monte Carlo noise, and needs the answer, so it isn't a usable policy.

![True outcomes](results/m6/truth/truth.png)

Paired differences over 256 tasks, nats per query (SE), negative means the first is
better:

| | after 1 experiment | 2 | 3 | 10 |
|---|---|---|---|---|
| active − direct | +0.044 (0.017) | +0.058 (0.015) | +0.041 (0.011) | +0.006 (0.004) |
| true_rows − direct | +0.082 (0.023) | +0.037 (0.015) | +0.022 (0.009) | 0.000 (0.003) |
| true_gain − direct | −0.015 (0.018) | −0.015 (0.010) | −0.014 (0.007) | −0.027 (0.003) |
| true_rows − active | +0.038 (0.025) | −0.021 (0.016) | −0.019 (0.013) | −0.005 (0.005) |
| true_gain − active | −0.059 (0.020) | −0.073 (0.013) | −0.055 (0.012) | −0.032 (0.004) |

- **One step ahead is enough.** true_gain is level with direct early and ahead by the
  tenth experiment.
- **Wrong imagined outcomes aren't enough to explain the gap.** Replacing them with
  true ones gives no reliable gain, and the first choice looks worse if anything.
- **What's left is how the model values an outcome.** Its score treats its updated
  prediction as the truth, so it rewards a row for changing the prediction even when
  the change is wrong. This doesn't show that a better usable score exists: true_gain
  knows the answer.

**The panel itself may explain the gap.** It holds only confounded tasks where the
confounder biases the target by more than 0.1, which is 6% of the prior. A perfect
Bayesian would not know it was in that 6%, so *direct* could beat it there without
any fault in the model. Milestone 5's claim that no fixed heuristic should win applies
only to tasks drawn from the whole prior, tested next.

### Follow-up: tasks drawn from the whole prior

**On the tasks it was trained for, active doesn't trail direct.** 1,024 tasks as the
prior draws them, two experiments each, 32 imagined rows per candidate, milestone 5
model (`python -m experiments.exp2 ... --panel prior --budget 2`):

![Whole prior](results/m6/prior/exp2.png)

| | after 1 experiment | 2 |
|---|---|---|
| active − direct | −0.003 (0.005) | +0.002 (0.003) |
| active − random | −0.088 (0.008) | −0.075 (0.008) |

- **The confounded panel's gap needs no fault in the model.** Over the whole prior, the
  2 SE interval for active − direct after one experiment is −0.014 to +0.007.
- **It isn't proof that the choices are optimal.** Active picks the cause first in 82%
  of tasks, so the two policies often coincide, and an exact Bayesian might beat
  *direct*. A shortfall below about 0.01 nats would also go unseen here.
- **Milestone 6 had little to fix.** The gap that the drift penalty was meant to shrink
  shows up on a selected 6% of tasks, not on average.
- **It is still a real weakness if biasing confounders are common in use.** The remedy
  would then be a prior that holds more of them, not a coherence penalty.

### Follow-up: the cause ruled out

What if you can't experiment on the cause? `--ban-cause` removes it from the model's
options. `observe` adds one more observational row instead of an experiment.
Excess over the oracle in nats, 32 imagined rows per candidate:

| | training mix (1,024 tasks): start | 1 | 2 | hidden-cause panel (256): start | 1 | 2 | 5 |
|---|---|---|---|---|---|---|---|
| active | 0.242 | 0.185 | 0.172 | 0.646 | 0.720 | 0.752 | 0.750 |
| random | 0.242 | 0.227 | 0.212 | 0.646 | 0.662 | 0.671 | 0.703 |
| observe | 0.242 | 0.242 | 0.242 | 0.646 | 0.646 | 0.644 | 0.645 |
| true gain (knows the answer) | 0.242 | 0.153 | 0.131 | 0.646 | 0.551 | 0.507 | 0.470 |
| direct (cause allowed) | 0.242 | 0.122 | 0.101 | 0.646 | 0.361 | 0.269 | 0.220 |

- **On the training mix, substitutes help.** Active beats observing by 0.057 (SE 0.006)
  after one experiment and 0.070 (0.006) after two, and random by 0.043 (0.006) and
  0.040 (0.005). It gets about half the improvement that experimenting on the cause gives.
- **On strongly biased tasks, they hurt.** Active is worse than observing by 0.105
  (0.029) after five. The 53 such tasks within the training mix show no gain either:
  +0.017 (0.036) after one.
- **It mostly experiments on the outcome**: first pick in 74% of the training mix and
  85% of the panel. A likely reading, not tested: this shows whether the outcome drives
  the cause, which settles most tasks but makes a hidden confounder look like an effect.

So the picks are good bets on average, but nothing yet warns a user when theirs is one of
the tasks where they mislead.

## Milestone 7: curved systems and more hidden causes (design)

**Question.** Do milestones 3 and 5 survive when the systems aren't linear? The model
keeps its size (0.83M parameters, up to 5 variables); only the training systems change.

**The `curved` prior** (`prior.CURVED`).
- Each edge carries a random smooth curve, from nearly straight to strongly bent or
  humped. Noise and the confounder stay additive and Gaussian.
- 60% of tasks have a hidden confounder, against 30% before.
- The exact do-density is a Monte Carlo mixture over simulated rows. It matches the
  closed form on linear SCMs, and held-out samples on curved ones (`tests/test_curved.py`).

**Run.** Fine-tune the milestone 5 model on curved tasks: 70,000 steps, batch 32,
learning rate 2e-4, half the queries revealing cells.

**Baseline.** The linear-trained model on curved validation tasks (3 steps into
fine-tuning, so nearly unchanged), nats above the exact answer:

| | unconfounded | confounded |
|---|---|---|
| observational, 200 rows | 0.150 | 0.187 |
| half interventional, 200 rows | 0.083 | 0.091 |

**What would count as success**, set before the run:
1. *Learning.* With half-interventional contexts of 200 rows, the excess falls by at
   least a third on both kinds of task.
2. *Interventions still matter.* On confounded tasks, half-interventional contexts
   beat observational ones of the same size by more than 2 SE.
3. *Choosing still works.* On tasks as the prior draws them, active beats random by
   more than 2 SE after one experiment and doesn't trail direct by more than 2 SE.
4. *No forgetting.* On linear tasks, the excess rises by less than 0.02 nats.

**Limit.** Curves and confounding change together, so a gain can't be credited to
either one alone.

## Milestone 7: results

70,000 steps, `results/m7/curved`. The comparison is the linear-trained milestone 5 model
on the same tasks. Excess in nats, SE of paired differences in brackets.

| Pass mark | Result | Verdict |
|---|---|---|
| Learning: excess falls by a third | 0.059 to 0.043 unconfounded (-27%), 0.083 to 0.059 confounded (-29%) | narrow miss |
| Interventions still matter | confounded: 0.059 half interventional, 0.185 observational | pass |
| Choosing still works | active - random -0.046 (0.006), active - direct +0.007 (0.003) | narrow miss: 2.3 SE behind direct |
| No forgetting: rise under 0.02 | largest rise 0.014 (unconfounded, observational) | pass |

**Cause ruled out** (the milestone 6 follow-up repeated on the same linear tasks).

![Hard cases before and after](results/m7/ban_hard_before_after.png)

| active - observe | linear-trained | curved-trained | change |
|---|---|---|---|
| hard cases, 5 experiments (256) | +0.105 (0.029) | -0.043 (0.020) | -0.148 (0.017) |
| as the prior draws them, 2 experiments (1,024) | -0.070 (0.006) | -0.059 (0.005) | +0.012 (0.004) |

- The harm on hard cases is gone, and the remaining gain over observing is small (2.1 SE).
- On hard cases active is no better than random: +0.006 (0.011) after five experiments.
  Choosing adds nothing measurable there. As the prior draws tasks it still does:
  active - random -0.033 (0.004) after two.
- The price is a slightly smaller gain on typical linear tasks.
- The curved prior has twice the confounding and curved edges, so this can't say which
  removed the harm. This comparison wasn't one of the pass marks.

## Milestone 8: up to ten variables (design and trial)

**Question.** With more variables to choose from, does choosing beat random when the
cause is ruled out, on hard cases too?

**The `ten` prior** (`prior.TEN`). Curved systems of 3 to 10 variables with 1.5 parents
each on average. 60% have a hidden confounder, which drives two to four variables.

**Two networks.** `CellPFN` (`--tokens cells`) gives each cell its own token and takes any
number of variables. The row network has one token per row and a fixed number of columns.

**Trial** (from scratch, batch 32, CPU; cells on 3 cores, rows on 1). Excess in nats with
200 rows, half interventional:

| | steps | minutes | unconfounded | confounded |
|---|---|---|---|---|
| cells | 1,200 | 64 | 0.195 | 0.229 |
| rows | 1,200 | 11 | 0.252 | 0.295 |
| rows | 6,000 | 58 | 0.147 | 0.191 |
| rows | 8,000 | 75 | 0.146 | 0.187 |

![Trial](results/m8/trial/trial.png)

Cells learn more per step, rows far more per minute. One seed each, both barely trained,
and each run's learning rate decays over its own number of steps, so step-for-step
comparisons are rough. A GPU would change the cost ratio.

**What would count as success** for a full run, set before it:
1. *Learning.* Excess with 200 half-interventional rows at most half the row trial's:
   0.073 unconfounded and 0.094 confounded.
2. *Interventions matter.* On confounded tasks those contexts beat observational ones of
   the same size by more than 2 SE.
3. *Choosing, typical tasks, cause ruled out.* Active beats random by more than 2 SE
   after two experiments.
4. *Choosing, hard cases, cause ruled out.* Active beats random by more than 2 SE after
   five experiments, and is no worse than observing.

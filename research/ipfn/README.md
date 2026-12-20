# Interventional PFN

A prior-fitted network that predicts interventional distributions in small structural
causal models. It tests three things: whether interventional rows close the gap that
observational data leaves, whether choosing interventions by expected information
gain beats random choice, and whether penalising martingale drift helps either.

Layout: `prior.py` (SCMs, interventions, tasks, analytic do-distribution), `eval.py`
(oracle NLL and statistical checks), `experiments/` (one script per milestone), and
`tests/`. `model.py` and `train.py` come with milestone 2.

Run everything from this folder:

```
python -m pytest tests --no-cov
python -m experiments.m1_prior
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

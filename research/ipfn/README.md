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

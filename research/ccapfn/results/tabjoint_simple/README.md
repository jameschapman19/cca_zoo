# Simplified head with Student t kernels: results

Two seeds of `--head simple` trained 420 minutes each on one T4 from the control's starting checkpoint (commit 873279a), against the control of `results/tabjoint_realistic`. Endpoints were fixed in DESIGN.md before launch. `python results/tabjoint_simple/summarise.py` writes summary.json and change.png.

![change](change.png)

| Chained TabPFN's lead (nats per cell) | control | seed 0 | seed 1 |
|---|---|---|---|
| Continuous, median | 0.068 | 0.078 | 0.079 |
| Continuous, mean | 0.159 | 0.158 | 0.154 |
| Discrete kept, median | 0.160 | 0.182 | 0.185 |
| Discrete kept, mean | 0.234 | 0.218 | 0.216 |
| Synthetic grid, excess over the truth | 0.361 | 0.390 | 0.390 |

**Verdict: fails.** The median got worse on both benchmarks (by 0.010 and 0.022), and the synthetic grid by 0.029; only the hard-table endpoint passed. The seeds agree to within 0.005 everywhere, so this is not noise.

**What happened is two opposite effects, and the learned tails separate them.**
- **The t kernels work, and the network learned where to use them.** Seed 0's degrees of freedom, read per table from the context, are 4.5–6 on video transcoding, naval propulsion, superconductivity and miami housing, and in the hundreds or thousands on kin8nm, pumadyn, red wine and Moneyball: heavy tails exactly where relations are near-exact, Gaussian elsewhere. Those heavy-tailed tables gained 0.04–0.27 nats per cell, and the five near-deterministic tables gained 0.12 on average on the discrete benchmark.
- **Removing the pull towards the centre cost the near-Gaussian tables.** Every table that lost is one where the network chose near-Gaussian tails, so the t is not the cause. The losses are largest on pumadyn (0.06), grid stability (0.05) and kin8nm (0.045), the same tables where the ablation's centre knockout cost 0.04–0.07. On the synthetic grid the CCA-style tasks (linear, monotone, flow) got worse by 0.04–0.05 each, while the causal tasks improved. Without the pull, kernels sit on the rows themselves and can't merge into one smooth Gaussian when the table is one; retraining did not recover it. The ablation's rule (median cost below 0.01) removed a component whose cost was concentrated on a few tables, which is the case its own caveat warned about.

**Next:** the same run with the centre pull restored and everything else as here. That is the single change the evidence points to, and it should keep the heavy-tail gains while recovering the near-Gaussian tables.

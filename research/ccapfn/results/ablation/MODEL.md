# The kernel head as a statistical model

This is TabJoint's head written as a model, before the ablation decides which parts stay. Each component is followed by the classical idea it comes from and the knockout that tests it (`headroom.KNOCKOUTS`).

## Data and the change of variables

A table has n context rows and c columns. TabPFN v2's frozen network gives each column j a marginal distribution F_j. Each cell is mapped to its normal score

  z_ij = Φ⁻¹(F_j(x_ij)),

so every column is standard normal if F_j is right. This is a Gaussian copula's change of variables (the nonparanormal; Liu, Lafferty and Wasserman 2009). It loses nothing: any joint over x is a joint over z times the Jacobian of the warp. Discrete columns are scored by the probability of each level's interval of z rather than a density.

## The joint over normal scores

  p(z) = Σ_i w_i · N(z; m_i, s_i · Σ_i)

There is one kernel per context row i, so this is a kernel density estimate whose kernels adapt to each row (manifold Parzen windows; Vincent and Bengio 2003). Every marginal and conditional is again a mixture of Gaussians, available in closed form, and that is where consistency comes from.

- **Weights w_i.** A softmax of a learned score per row. *Knockout: `weights`, all equal.*
- **Centres m_i = μ + a (z_i − μ).** Each row is pulled towards the table's centre μ by a in (0, 1); a = 1 is a classical KDE, a = 0 puts every kernel at the centre. This is James–Stein-style shrinkage. *Knockout: `centre`, a = 1.*
- **Shapes Σ_i.** The scatter S_i of row i's soft neighbourhood about it, shrunk towards the whole table's covariance Σ̄:

  Σ_i = (k_i S_i + τ Σ̄) / (k_i + τ),

  where k_i is the neighbourhood's effective size. This is regularised covariance estimation (Friedman 1989) applied locally. *Knockouts: `local` (Σ_i = Σ̄, every kernel shaped like the table) and `pooling` (τ = 0, raw neighbourhood scatter).*
- **Neighbourhoods.** Row i's weight on row j is a softmax over j of learned attention between their TabPFN row representations, minus squared distance over 2r. Distance alone is the classical local covariance; the attention term lets TabPFN's features say which rows belong together. *Knockouts: `attention`, distance alone; `distance`, attention alone.*
- **Bandwidths s_i.** A table bandwidth times a learned factor per row: adaptive bandwidth KDE (Abramson 1982). *Knockout: `spread`, one bandwidth per table.*
- **Table settings.** a, τ, r, the bandwidth and the strengths of μ and Σ̄ are read from the pooled column representations at a reference size and moved with log n at a learned slope. The bandwidth also falls at the KDE rate n^(−2/(c+4)) (Silverman 1986). *Knockout: `rate`, no learned slope.*
- **Missing cells.** μ and Σ̄ are fitted by EM, and missing scores are imputed at their conditional means, with their conditional covariance added to the kernels (Dempster, Laird and Rubin 1977). The real-table benchmark has no missing cells, so the ablation doesn't test this.

## What the network does and doesn't do

The network (TabPFN body, adapter) reads the context once and outputs the marginals F_j, the row representations used for weights, attention and bandwidths, and the pooled column representations used for the table settings. Everything after that is the closed-form estimator above. Training maximises the log-likelihood of held-out rows under p, so the network learns to choose an estimator's settings per table: amortised model selection.

## The rule for the ablation

A knockout that costs less than 0.01 nats per cell on the median table, with nothing retrained, is removed: retraining without it could only recover more. One that costs more is kept for now. Where the cost might come from the rest of the head leaning on it, retraining without it settles the question.

## The frozen head after the ablation (`--head simple`)

  p(z) = (1/n) Σ_i t_ν(z; z_i, s_i · D Σ_i D)

- **Removed:** the learned row weights (all equal), the pull towards the centre (kernels sit at the rows' own scores) and the learned slopes in n (the KDE rate stays).
- **Kept:** the neighbourhood shape with its shrinkage, attention and distance in the neighbourhoods, and per-row bandwidths s_i.
- **Changed:** each kernel is a multivariate t with ν degrees of freedom, read per table from the pooled column representations, starting at ν = 28, close to Gaussian. D is a diagonal of per-column widths. The headroom test found the two together closed most of the gap on near-deterministic tables. The t is closed under marginalising and conditioning, so consistency is unchanged.

Whether the network learns ν and D from the context, rather than having them tuned on spare rows, is what `results/tabjoint_simple/DESIGN.md` tests.

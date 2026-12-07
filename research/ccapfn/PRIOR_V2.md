# Prior v2: from warped Gaussians to random multiview mechanisms

## Why

Every task in the current prior has one skeleton: Gaussian factors shared by
random subsets of views, a structured linear map per view, and in some tasks a
smooth invertible map (additive couplings, then a monotone warp per column).
The CCAPFN is therefore learning one skill: infer the invertible distortion
that makes the views jointly Gaussian again, and do CCA there. That skill
transfers to data that really are distorted Gaussians, and probably not to
many-to-one dependence (z², |z|, sin z), clustered or heavy-tailed shared
signal, interactions, discrete columns, outliers or scattered missing cells.
TabPFN reaches real data because its prior is broad; ours is narrow.

The loss is already general. The Eckart–Young loss on held-out scores rewards
maximal correlation under any score functions, so only the prior decides what
"related" means. This design widens the prior and keeps what makes the current
one useful: known membership, a controllable strength per factor, and exact
answers wherever they exist.

## The generative skeleton, kept

1. Draw up to `K_MAX` shared factors, each with a strength r and a set S of at
   least two member views (as now).
2. For each view, build latent coordinates: one per factor the view belongs to,
   `sqrt(r) z_k + sqrt(1 - r) e_vk`, then private coordinates.
3. Map the view's latent coordinates to observed columns by a mechanism.
4. Corrupt the observations: noise, column types, outliers, missing cells.

Only steps 2–4 widen. Each task draws every switch below independently, so the
families combine (a clustered factor seen through a random network, discretised,
with missing cells).

## Switches

**Shared factor distribution** (per factor):

| Kind | Share | Notes |
|---|---|---|
| Gaussian | 50% | as now |
| Student-t, ν ∈ [2.5, 10] | 15% | heavy tails |
| Skewed (sinh–arcsinh) | 10% | asymmetric |
| Clusters, 2–8 shared labels | 15% | each view has its own standardised cluster means; the multiview-classification case |
| Uniform | 10% | bounded |

**Private structure** (per view): the current power-law variances and pull
towards high-variance axes, plus in 25% of tasks one to three strong private
factors (variance × 2–20), half of them clustered (batch-like). CCA has to
ignore these; PCA would not.

**Mechanism** (per view):

| Kind | Share | Notes |
|---|---|---|
| Linear | 20% | as now; kept at 20% or more so linear skill isn't diluted |
| Monotone warp | 15% | as now |
| Coupling flow | 15% | as now |
| Random network | 35% | 1–2 hidden layers of width P to 4P; activation per layer from {tanh, ReLU, leaky ReLU, sin, square, abs, sigmoid, Gaussian bump}; output `(1 - a) linear + a net`, a ∈ [0, 1]. Many-to-one in general. Input weights normalised per coordinate so no factor is silently dropped |
| Interactions | 15% | some columns become products or gates of two coordinates (`c_i c_j`, `relu(c_i) c_j`) |

**Observation noise**: Gaussian, Laplace or Student-t, with a random
signal-to-noise ratio; heteroscedastic (scale `exp(γ c_j)`) in 20% of tasks.

**Column types** (a random fraction of a task's columns): binary at a random
quantile, ordinal with 3–7 levels, counts (Poisson with a log-linear rate),
rounding. Continuous otherwise.

**Contamination**: in 20% of tasks, up to 5% of cells or whole rows replaced
by values 5–20 standard deviations out.

**Missing cells**: besides whole views missing from rows (as now), MCAR cell
missingness at a rate up to 0.2 in 25% of tasks, context only. The
architecture already takes a per-cell observed mask; held-out rows stay
complete, as `transform` requires.

## Ground truth for the spectrum and membership heads

The score head needs no ground truth. The heads do, and only Gaussian factors
through invertible maps have an analytic nonlinear spectrum (Lancaster
products, `prior.maximal_correlations`).

The heads already predict the factors' strengths r and memberships, not the
observed data's maximal correlations, and those stay exact by construction
under every mechanism. The decision is to keep these targets for every task.
The spectrum head then gives the posterior over the generating factors'
strengths and over which views share them. That answers the user's real
question, "how many shared factors, linking which views", in the broad prior's
terms.

The cost is identifiability. When a mechanism loses information (heavy noise,
binarising, a many-to-one map), the observed dependence sits below r, so the
target is a denoised strength whose posterior depends on the prior's noise
assumptions. The quantile head absorbs that as wider intervals. Two guards:

- the 0.1 reality threshold is applied to r, so a factor that a mechanism has
  all but erased still counts as real. Normalising the networks' input weights
  per coordinate keeps such cases rare, and the noise cap below keeps them
  learnable;
- the data-processing inequality gives an exact upper bound for every task:
  the observed maximal correlations cannot exceed the latent coordinates' (the
  Lancaster products). Report it in evaluation as the ceiling for nonlinear
  families.

If the denoised target proves unhelpful, the fallback is to mask the pinball
loss outside the analytic families and keep only reality and membership there.

## Validation and evaluation

- **In training**: fixed check sets per family (linear, flow, network,
  clusters, discretised), so dilution of the linear skill shows up at once.
- **Out of distribution**: families held out of training entirely, one
  activation (say sin) and one factor law (say Laplace), to measure how it
  extrapolates.
- **Baselines** in `evaluate.py`: ridge and copula CCA as now, plus RBF kernel
  CCA with bandwidth and regularisation cross-validated (random Fourier
  features keep it fast). Deep CCA later if needed.
- **Ceilings**: Lancaster for analytic tasks; for the others, a large-sample
  estimate (kernel CCA on 20,000 rows of the same task), in evaluation only.
- **Metrics**: held-out correlation per component on tasks where the
  component is real; within-view decorrelation; matched pairs, i.e. the same
  task scored with and without its mechanism (`linear_context`), for the
  exact cost of each nonlinearity.

## Phases

1. **Measure first**: the out-of-distribution benchmark above, on the
   existing checkpoints, CPU only. It tells us how badly the narrow prior
   breaks and gives the yardstick for v2.
2. **Mechanisms**: random networks, interactions, non-Gaussian and clustered
   factors, heteroscedastic noise, strong private factors; per-family check
   sets; kernel CCA baseline.
3. **Data realism**: column types, contamination, missing cells.
4. **Scale**: wider views (PCA front end or column compression), more rows,
   a real-data benchmark.

Each phase trains warm from the last checkpoint, at the depth the ablation
favours. A broader prior is more to learn, so it should come with the extra
capacity, not on the 6-layer model alone.

## Risks

- **Linear dilution**: linear is already 0.03 below ridge. The 20% floor and
  per-family checks guard it, but the fix for that gap is capacity, not the
  prior.
- **Unlearnable tasks**: strong noise on top of a lossy mechanism leaves
  nothing to find, and those tasks only add gradient noise. Cap the noise so
  the latent upper bound on the leading component stays above about 0.2 in
  most tasks.
- **Ordering**: with non-Gaussian factors the components' order by observed
  correlation can differ from their order by r. The heads sort by r, the
  score head by what it finds. The per-component metrics on real components
  have to allow for that.

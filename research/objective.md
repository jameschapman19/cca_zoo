# A redundancy-priced EY objective

## Objective

Views x, y with encoders f, g into R^k, centred. The H-score (EY of the density ratio) does
not change under f -> A f, g -> A^-T g, so fix the basis: A with `A Cov(f) A' = A^-T Cov(g) A^-1`
diagonal, and write f, g for `A f`, `A^-T g`. With `V_i = Var f_i`, `W_i = Var g_i`:

    L = -2 Σ_i E[f_i g_i] + Σ_i V_i W_i + ½ Σ_{i≠j} (κ^f_ij V_i V_j + κ^g_ij W_i W_j)

    κ^f_ij = E_x cos²(∇f_i(x), ∇f_j(x)),   cos(a, b) = a'Σb / sqrt(a'Σa · b'Σb),   Σ = Cov(x)

No weight to tune. Σ and the basis are choices.

## Why

**Linear encoders: it is EY.** Gradients are weight vectors, so cos is the correlation of
the scores, which is zero in the diagonal basis. The added term vanishes identically.

**What a second component earns.** Take V_i = W_i, κ^f = κ^g = κ, correlations ρ1 > ρ2.
Minimising over the scales gives

    L* = -ρ1² - max(0, ρ2 - κ ρ1)² / (1 - κ²)

A component earns only the correlation it has beyond κ times the first's. Parallel
gradients (κ = 1, e.g. f2 = f1²) earn nothing; orthogonal gradients (κ = 0) earn ρ2², as in
linear CCA. On the test design this predicts -0.81 - 0.25 = -1.06; five runs gave -1.01 to
-1.09.

**Why gradients.** If f2 = h(f1) then ∇f2 = h'(f1) ∇f1. Conversely, gradients that are
parallel everywhere make the scores locally functions of one another (rank of the Jacobian).

## Existing theory

- Without κ this is the H-score / spectral contrastive loss: a low-rank SVD of the density
  ratio (Hirschfeld-Gebelein-Renyi, Lancaster). For Gaussian pairs its singular functions
  are Hermite polynomials and their products, hence the redundancy.
- Blau and Michaeli (ECML 2017, arXiv:1612.03412) name the same redundancy in spectral
  embeddings and require `E[f_i | f_1..f_{i-1}] = 0`, by kernel smoothing. ACECCA's
  projection variant is that constraint; its spline deflation approximates it.
- Chen and Meila (NeurIPS 2019, arXiv:1907.01651) select non-redundant eigenfunctions by
  the log of the normalised volume spanned by their gradients, with a weight ζ. The λ
  penalty in hscore.py is that criterion turned into a training loss. They credit Dsilva et
  al. (2018) with detecting redundancy by regressing each coordinate on the earlier ones,
  which is the acceptance rule in extras.py.
- What I did not find, in a brief search: the κ substitution inside EY.

## What it does not do

- κ penalises any non-orthogonal gradients, not only dependence. Two real associations
  that share inputs nonlinearly are taxed by κ ρ1. This is the main theoretical weakness.
- The formula for L* is for fixed κ. There is no proof that no mixture with intermediate κ
  beats the genuine second component.
- Pairwise: a product of two components has κ about 0.5 with each.
- Equal singular values leave the basis, and so κ, undetermined.
- Needs differentiable inputs; a network can lower κ with small steep wiggles.
- Evidence: one design, two views, two components, rank-Gaussian inputs, 5 seeds.

## Overlap test: the price fails

`overlap.py` builds two independent associations whose gradients align by κ. Predicted
beforehand: found at κ = 0 and 0.16, marginal at 0.35, lost at 0.56. Observed with κ inside
EY, 5 seeds: correlation of the second score with the real second association 0.99-1.00,
0.92-0.95, 0.61-0.75 and 0.01-0.14. An MLP regresses that association at 1.00 for every κ,
so it is learnable. The λ = 1 penalty fails earlier, taking the square at κ = 0.16. Plain EY
takes the square throughout. The objective is not usable as it stands: it cannot tell
dependence from shared inputs.

Correction (`overlap_control.py`, first correlation set to zero): plain EY finds the second
association alone in 5/5 seeds at κ = 0.35 but only 1/5 at κ = 0.56. The loss at 0.56 is
therefore confounded with training difficulty. The failure at 0.35 is not.

## LeJEPA on the same test (`sigreg.py`)

λ = 0.05, median correlation with the second association: 0.99, 0.98, 0.90, 0.09 across
κ = 0, 0.16, 0.35, 0.56. On the two-group label it recovers the first association at 0.85,
against 1.00 for EY. λ = 0.5 is unstable.

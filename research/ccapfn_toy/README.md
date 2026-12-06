# Toy CCAPFN

A small transformer trained from scratch on synthetic two-view tasks to do CCA in context.

- **Score head:** canonical scores for query rows, trained with the ordered Eckart–Young loss. The default `--head linear` reads one weight per column from the context and scores a row as its standardised values times those weights. The `free` head used in runs 3 and 4 scores each row through the network, so the loss also rewards nonlinear components: its optimum on the prior is −0.89, against −0.60 for linear scores.
- **Spectrum head:** quantiles of each population canonical correlation, plus the probability that each component is real.

Both heads share one backbone and one training run. The prior is linear Gaussian in canonical form, so the true spectrum is exact.

Run it on a free GPU in Colab with `ccapfn_toy.ipynb`, or locally with `python ccapfn_toy.py`; `--help` lists the options.
`python fair_eval.py --checkpoint run/ccapfn.pt` compares a trained checkpoint on CPU with tuned classical baselines: ridge CCA with cross-validated shrinkage, cross-validated and bootstrap estimates of the leading correlation, and Bartlett's rank test.
`python dimension_check.py OUT name=checkpoint ...` compares checkpoints with CCA at 2, 4 and 8 features per view, and measures how linear each score component is.
`results/` holds run 3 (15k steps), run 4 (run 3 continued to about 58k steps) and the comparisons.
This is research code, not part of the `cca_zoo` package.

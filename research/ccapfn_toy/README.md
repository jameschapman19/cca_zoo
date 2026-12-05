# Toy CCAPFN

A small transformer trained from scratch on synthetic two-view tasks to do CCA in context.

- **Score head:** canonical scores for query rows, trained with the ordered Eckart–Young loss.
- **Spectrum head:** quantiles of each population canonical correlation, plus the probability that each component is real.

Both heads share one backbone and one training run. The prior is linear Gaussian in canonical form, so the true spectrum is exact.

Run it on a free GPU in Colab with `ccapfn_toy.ipynb`, or locally with `python ccapfn_toy.py`; `--help` lists the options.
This is research code, not part of the `cca_zoo` package.

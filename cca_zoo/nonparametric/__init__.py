"""Kernel, graph and regression-based nonparametric CCA."""

from ._ace import ACECCA, KumoSmoother, TabDPTSmoother
from ._kcca import KCCA
from ._kgcca import KGCCA
from ._ktcca import KTCCA
from ._manifold_cca import ManifoldCCA

__all__ = [
    "ACECCA",
    "KumoSmoother",
    "TabDPTSmoother",
    "KCCA",
    "KGCCA",
    "KTCCA",
    "ManifoldCCA",
]

"""Prior-fitted networks for CCA; requires the ``deep`` extra."""

from cca_zoo.pfn._estimator import PFNCCA
from cca_zoo.pfn._network import PFNCCANet
from cca_zoo.pfn._train import pretrain, save_checkpoint

__all__ = ["PFNCCA", "PFNCCANet", "pretrain", "save_checkpoint"]

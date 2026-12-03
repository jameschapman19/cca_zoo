"""Prior-fitted CCA: Kumo Tabular fine-tuned on synthetic two-view tasks.

Requires the ``kumo`` extra (``structured-data-models``).
"""

from cca_zoo.pfn._kumo_cca import KumoCCA, fine_tune, ordered_ey_loss
from cca_zoo.pfn._scm_prior import CCATaskSampler

__all__ = ["CCATaskSampler", "KumoCCA", "fine_tune", "ordered_ey_loss"]

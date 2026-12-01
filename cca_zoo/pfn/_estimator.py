"""CCA by a prior-fitted network."""

from __future__ import annotations

from functools import cache
from importlib import resources
from numbers import Integral
from typing import Any, ClassVar

import numpy as np
import torch
from numpy.typing import ArrayLike
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval

from cca_zoo._base import BaseModel
from cca_zoo.pfn._network import PFNCCANet, canonical_rotation, standardise


@cache
def _load(path: str | None) -> PFNCCANet:
    """The network in the checkpoint at ``path``, or the bundled one."""
    bundled = resources.files("cca_zoo.pfn").joinpath("pfn_cca.pt")
    with bundled.open("rb") if path is None else open(path, "rb") as file:
        checkpoint = torch.load(file, weights_only=True)
    net = PFNCCANet(**checkpoint["config"])
    net.load_state_dict(checkpoint["state"])
    return net.eval()


class PFNCCA(BaseModel):
    r"""CCA of two views, estimated in one forward pass of a prior-fitted network.

    As TabPFN does for tabular prediction, a transformer is pretrained once on
    synthetic datasets drawn from a prior over CCA problems, to output
    directions that maximise the *population* correlation of the generating
    distribution. Fitting is then in-context inference: the training rows go
    through the network, with no optimisation and no tuned regularisation. The
    network sees only the data, so it learns from the prior how much to shrink
    for the sample size, dimension and signal strength at hand.

    The network proposes ``n_outputs`` directions per view; the model then
    runs exact CCA inside the span of those directions on all training rows,
    which orders them and makes the scores uncorrelated with unit variance.

    Args:
        n_components: Number of latent dimensions. At most the checkpoint's
            ``n_outputs``. Default is 1.
        center: Whether to centre each view. Default is True.
        max_context: Rows the network attends over. Larger datasets are
            subsampled for the network, but every row is used for the final
            rotation. Default is 256.
        random_state: Seed for the row subsample and the network's random
            feature identities. Default is 0.
        checkpoint: Path to a checkpoint written by
            :func:`cca_zoo.pfn.save_checkpoint`; None uses the bundled one.

    Attributes:
        weights_: Weight matrix of each view, shape (n_features_i, n_components).
        correlations_: Canonical correlations of the training scores.

    References:
        Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2023). TabPFN:
        A transformer that solves small tabular classification problems in a
        second. ICLR.

    Examples:
        >>> import numpy as np
        >>> from cca_zoo.pfn import PFNCCA
        >>> rng = np.random.default_rng(0)
        >>> X1 = rng.standard_normal((100, 6))
        >>> X2 = X1[:, :4] + rng.standard_normal((100, 4))
        >>> model = PFNCCA(n_components=2).fit([X1, X2])
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseModel._parameter_constraints,
        "max_context": [Interval(Integral, 2, None, closed="left")],
        "random_state": ["random_state"],
        "checkpoint": [str, None],
    }

    def __init__(
        self,
        n_components: int = 1,
        *,
        center: bool = True,
        max_context: int = 256,
        random_state: int | np.random.RandomState | None = 0,
        checkpoint: str | None = None,
    ) -> None:
        super().__init__(n_components=n_components, center=center)
        self.max_context = max_context
        self.random_state = random_state
        self.checkpoint = checkpoint

    def fit(self, views: list[ArrayLike], y: None = None) -> PFNCCA:
        """Fit the model.

        Args:
            views: Arrays of shape (n_samples, n_features_i), one per view.
            y: Ignored.

        Returns:
            self.

        Raises:
            ValueError: If there are not exactly two views, or ``n_components``
                exceeds the network's outputs.
        """
        centred = self._setup_fit(views)
        if self.n_views_ != 2:
            raise ValueError(
                f"{type(self).__name__} requires exactly 2 views, got "
                f"{self.n_views_}. Use MCCA for more than 2 views."
            )
        net = _load(self.checkpoint)
        if self.n_components > net.n_outputs:
            raise ValueError(
                f"n_components={self.n_components} must be at most "
                f"{net.n_outputs}, the number of directions the network outputs."
            )
        rng = check_random_state(self.random_state)
        x, y_ = (torch.as_tensor(v, dtype=torch.float32)[None] for v in centred)
        context = torch.as_tensor(rng.permutation(x.shape[1])[: self.max_context])
        zx, _, sx = standardise(x[:, context])
        zy, _, sy = standardise(y_[:, context])
        generator = torch.Generator().manual_seed(int(rng.randint(2**31 - 1)))
        with torch.no_grad():
            wx, wy = net(zx, zy, generator)
        wx, wy = wx / sx.transpose(1, 2), wy / sy.transpose(1, 2)
        with torch.no_grad():
            wx, wy, corr = canonical_rotation(
                x.double(), y_.double(), wx.double(), wy.double()
            )
        k = min(self.n_components, wx.shape[-1])
        self.weights_: list[Any] = [wx[0, :, :k].numpy(), wy[0, :, :k].numpy()]
        self.correlations_ = corr[0, :k].numpy()
        self._fit_maps_and_importances(centred)
        return self

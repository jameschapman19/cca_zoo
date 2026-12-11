"""One joint per table, as a library: read a table once, then ask it anything.

    joint = TableJoint.fit(load("tabjoint.pt"), frame)  # numeric columns, NaN = missing
    joint.log_prob(rows)                 # log p of each row's present cells
    joint.conditional(rows, ["price"])   # log p of those cells given the row's others
    joint.sample(500, seed=0)            # new rows
    joint.impute(rows, seed=0)           # missing cells, drawn given the rest

Every answer comes from one joint, so the answers agree with each other: a
conditional is a ratio of two of the joint's marginals, and draws follow the
density they are scored by. Columns whose values tie on a lattice (counts,
ratings, rounded values) are scored as probabilities of their levels and drawn
on their levels; the rest as densities in the frame's own units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from joint import Joint, Lattice, Mixed, Powered, lattice, with_lattice

WIDTH = 8  # columns per view the models take; a table fills two views


@dataclass
class TableJoint:
    """The joint a model reads from one table, in the table's own units."""

    joint: Joint | Mixed | Powered  # over standardised values in the model's slots
    names: list[str]
    mean: np.ndarray  # (c,) context moments each column was standardised by
    std: np.ndarray
    slots: np.ndarray  # (c,) where each column sits among the model's 2 * WIDTH
    levels: Lattice  # discrete columns in the table's units

    @classmethod
    @torch.no_grad()
    def fit(cls, model: torch.nn.Module, frame: pd.DataFrame) -> TableJoint:
        """The joint of ``frame``'s rows, from one pass of ``model`` over it."""
        values = frame.to_numpy(np.float64)
        c = values.shape[1]
        assert c <= 2 * WIDTH, f"at most {2 * WIDTH} columns"
        first = (c + 1) // 2
        slots = np.r_[np.arange(first), WIDTH + np.arange(c - first)]
        mean, std = np.nanmean(values, 0), np.nanstd(values, 0, ddof=1)
        assert (std > 0).all(), "a constant column has no density"
        table = cls(None, list(frame.columns), mean, std, slots, None)
        context, present = table._place(values)
        columns = torch.zeros(1, 2 * WIDTH, dtype=torch.bool)
        columns[0, slots] = True
        joint = model(context.float(), present, columns, 2).double()
        table.joint = with_lattice(joint, context, present, columns)
        raw = torch.zeros(1, len(values), 2 * WIDTH, dtype=torch.float64)
        raw[0, :, slots] = torch.from_numpy(np.nan_to_num(values))
        table.levels = lattice(raw, present, columns)
        return table

    def _place(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Standardised rows (1, m, 2 * WIDTH) in their slots, and which are present."""
        present = ~np.isnan(rows)
        s = np.nan_to_num((rows - self.mean) / self.std)
        x = torch.zeros(1, len(rows), 2 * WIDTH, dtype=torch.float64)
        shown = torch.zeros(1, len(rows), 2 * WIDTH, dtype=torch.bool)
        x[0, :, self.slots] = torch.from_numpy(s)
        shown[0, :, self.slots] = torch.from_numpy(present)
        return x, shown

    def _units(self, shown: torch.Tensor) -> torch.Tensor:
        """Log Jacobian (m,) from standardised to the table's units, per row."""
        scale = torch.zeros(2 * WIDTH, dtype=torch.float64)
        scale[self.slots] = torch.from_numpy(np.log(self.std))
        continuous = ~self.levels.discrete[0]
        return -(scale * (shown[0] & continuous)).sum(-1)

    def _frame(self, x: torch.Tensor, index: pd.Index) -> pd.DataFrame:
        """Standardised rows x (1, m, 2 * WIDTH) back in the table's units."""
        raw = torch.zeros_like(x)
        raw[0, :, self.slots] = (
            torch.from_numpy(self.mean)
            + torch.from_numpy(self.std) * x[0, :, self.slots]
        )
        values = self.levels.snap(raw)[0, :, self.slots].numpy()
        return pd.DataFrame(values, index=index, columns=self.names)

    @torch.no_grad()
    def log_prob(self, rows: pd.DataFrame) -> np.ndarray:
        """Log p (m,) of each row's present cells; missing ones are integrated out."""
        x, shown = self._place(rows[self.names].to_numpy(np.float64))
        return (self.joint.log_prob(x, shown)[0] + self._units(shown)).numpy()

    @torch.no_grad()
    def conditional(self, rows: pd.DataFrame, targets: list[str]) -> np.ndarray:
        """Log p (m,) of the ``targets`` cells given each row's other present cells."""
        x, shown = self._place(rows[self.names].to_numpy(np.float64))
        hidden = torch.zeros_like(shown)
        hidden[0, :, self.slots[[self.names.index(t) for t in targets]]] = True
        assert (shown | ~hidden).all(), "every target cell must be present"
        given = shown & ~hidden
        log = self.joint.log_prob(x, shown) - self.joint.log_prob(x, given)
        return (log[0] + self._units(shown) - self._units(given)).numpy()

    @torch.no_grad()
    def sample(self, n: int, seed: int = 0) -> pd.DataFrame:
        """``n`` new rows drawn from the joint."""
        blank = np.full((n, len(self.names)), np.nan)
        return self.impute(pd.DataFrame(blank, columns=self.names), seed)

    @torch.no_grad()
    def impute(self, rows: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
        """``rows`` with each missing cell drawn given the row's present ones."""
        x, shown = self._place(rows[self.names].to_numpy(np.float64))
        g = torch.Generator().manual_seed(seed)
        drawn = self._frame(self.joint.sample(x, shown, g), rows.index)
        return drawn.where(rows[self.names].isna(), rows[self.names])

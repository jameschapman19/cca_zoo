"""diagonal.py: how well each raw coordinate matches its own source."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROWS = [json.loads(x) for x in (HERE / "diagonal.jsonl").read_text().splitlines()]

fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.8), sharey=True, layout="constrained")
for ax, shift, title in [
    (axes[0], 0.0, "easy inputs"),
    (axes[1], 1.0, "rotated inputs"),
]:
    for offset, mode, label, colour in [
        (-0.12, "identity", "LeJEPA (identity predictor)", "#666666"),
        (0.12, "diagonal", "one weight per coordinate", "#257de0"),
    ]:
        rows = [r for r in ROWS if (r["a"], r["mode"]) == (shift, mode)]
        for k in range(2):
            values = [r["match"][k][k] for r in rows]
            ax.plot([k + offset] * len(values), values, "o", color=colour, ms=8,
                    alpha=0.6, label=label if k == 0 else None)  # fmt: skip
    ax.set_title(title)
    ax.set_xticks([0, 1], ["first source", "second source"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("|correlation| of the raw coordinate with its source")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
           frameon=False)  # fmt: skip
fig.savefig(HERE / "figures" / "diagonal.png", dpi=200)

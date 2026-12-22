"""Every benchmark figure, from results.jsonl. Sized for a PowerPoint content box."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
OUT = HERE / "figures"
SIZE = (12.3, 5.4)
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#666666"
OURS, FOREST = "ACE-TFM", "ACE-RF"
ORDER = [
    OURS, FOREST, "CCA", "RidgeCCA", "KCCA", "GAMCCA", "GPCCA", "XGBoostCCA",
    "DCCA-MLP", "DCCA-FT",
]  # fmt: skip
KINDS = ["linear", "additive", "interaction"]

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": "#191919",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": "#e8e8e8",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 200,
    }
)


def interval(x: pd.Series) -> tuple[float, float]:
    """Mean and 95% t half-width over seeds."""
    n = len(x)
    half = stats.t.ppf(0.975, n - 1) * x.std() / np.sqrt(n) if n > 1 else np.nan
    return float(x.mean()), float(half)


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean and interval of held-out correlation per method."""
    return pd.DataFrame(
        {m: interval(g["corr"]) for m, g in frame.groupby("method")},
        index=["mean", "half"],
    ).T


def best_baseline(frame: pd.DataFrame) -> str:
    """The best baseline by test mean, which favours the baselines."""
    means = frame.groupby("method")["corr"].mean()
    return str(means.drop([OURS, FOREST], errors="ignore").idxmax())


def save(fig: plt.Figure, name: str) -> None:
    """Write one figure."""
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def lines(frame: pd.DataFrame, x: str, values: list[int], ax: plt.Axes) -> None:
    """Held-out correlation against ``x``, one line per method."""
    cells = {v: frame[frame[x] == v] for v in values}
    means = {v: summarise(c) for v, c in cells.items()}
    for method in ORDER[2:]:
        y = [means[v]["mean"].get(method, np.nan) for v in values]
        ax.plot(values, y, color=GREY, lw=1, zorder=1)
    best = [means[v].loc[best_baseline(cells[v])] for v in values]
    series = [
        ("Best baseline", AQUA, "s", best),
        (
            "Forest in the same loop",
            ORANGE,
            "^",
            [means[v].loc[FOREST] for v in values],
        ),
        ("TFM-ACE", BLUE, "o", [means[v].loc[OURS] for v in values]),
    ]
    for label, colour, marker, rows in series:
        ax.errorbar(
            values,
            [r["mean"] for r in rows],
            [r["half"] for r in rows],
            color=colour,
            marker=marker,
            ms=7,
            lw=2,
            capsize=3,
            label=label,
            zorder=3,
        )
    ax.plot([], [], color=GREY, lw=1, label="Other baselines")
    ax.set_xscale("log")
    ax.set_xticks(values, [str(v) for v in values])
    ax.minorticks_off()


def regimes(data: pd.DataFrame) -> None:
    """Sample size by signal type."""
    frame = data[data.experiment == "regimes"]
    fig, axes = plt.subplots(1, 3, figsize=SIZE, sharey=True, layout="constrained")
    for ax, kind in zip(axes, KINDS):
        lines(frame[frame.kind == kind], "n", [100, 300, 1000, 3000], ax)
        ax.axhline(0.6, color=INK, ls=":", lw=1.2)
        ax.set_title(f"{kind.capitalize()} signal")
        ax.set_xlabel("training rows")
    axes[0].set_ylabel("held-out canonical correlation\n(truth 0.6, dotted)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    save(fig, "regimes")


def width(data: pd.DataFrame) -> None:
    """Width of view 1."""
    frame = data[((data.experiment == "width") | (data.experiment == "regimes"))]
    frame = frame[(frame.n == 300) & frame.kind.isin(KINDS[:2])]
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True, layout="constrained")
    for ax, kind in zip(axes, KINDS[:2]):
        lines(frame[frame.kind == kind], "p", [5, 10, 50, 500, 2500], ax)
        ax.axhline(0.6, color=INK, ls=":", lw=1.2)
        ax.axvline(100, color=INK, lw=0.8)
        ax.text(110, 0.48, "screened to 100\nfor ACE beyond here", color=INK, size=10)
        ax.set_title(f"{kind.capitalize()} signal, 300 rows")
        ax.set_xlabel("features in view 1")
    axes[0].set_ylabel("held-out canonical correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    save(fig, "width")


def dot_panels(
    cells: list[tuple[str, pd.DataFrame]], name: str, ylabel: str, rows: int = 1
) -> None:
    """One panel per cell, a dot and interval per method."""
    cols = int(np.ceil(len(cells) / rows))
    fig, axes = plt.subplots(
        rows, cols, figsize=SIZE, sharey=True, layout="constrained", squeeze=False
    )
    for ax, (title, frame) in zip(axes.flat, cells):
        means = summarise(frame)
        for y, method in enumerate(ORDER):
            if method not in means.index:
                continue
            colour = {OURS: BLUE, FOREST: ORANGE}.get(method, INK)
            m, h = means.loc[method]
            ax.errorbar(m, y, xerr=h, color=colour, marker="o", ms=6, capsize=3)
        ax.axvline(means["mean"].max(), color=GREY, lw=1, ls="--")
        ax.set_title(title, size=12)
    labels = ["TFM-ACE" if m == OURS else m for m in ORDER]
    axes[0, 0].set_yticks(range(len(ORDER)), labels)
    axes[0, 0].invert_yaxis()
    fig.supxlabel(ylabel, size=12)
    save(fig, name)


def real(data: pd.DataFrame) -> None:
    """Real data."""
    frame = data[data.experiment == "real"]
    titles = {
        "citeseq": "CITE-seq RNA / protein",
        "breast": "Breast TCGA mRNA / miRNA",
        "mfeat": "Digits Zernike / morphology",
    }
    cells = [
        (f"{titles[k]}\nn = {n}", g)
        for (k, n), g in sorted(frame.groupby(["kind", "n"]), key=lambda c: c[0])
    ]
    dot_panels(cells, "real", "held-out canonical correlation (10 splits)", rows=2)


def warped(data: pd.DataFrame) -> None:
    """Gaussian views under invertible transforms."""
    frame = data[data.experiment == "warped"]
    cells = [(f"n = {n} (truth 0.9)", g) for n, g in frame.groupby("n")]
    dot_panels(cells, "warped", "held-out canonical correlation")


def paired(data: pd.DataFrame) -> None:
    """TFM-ACE minus the best baseline, seed by seed, in every cell."""
    rows = []
    for experiment in ("regimes", "width", "warped", "real"):
        frame = data[data.experiment == experiment]
        for _, cell in frame.groupby(["kind", "n", "p"], dropna=False):
            first = cell.iloc[0]
            baseline = best_baseline(cell)
            wide = cell.pivot(index="seed", columns="method", values="corr")
            mean, half = interval(wide[OURS] - wide[baseline])
            size = f"p={int(first.p)}, " if experiment == "width" else ""
            label = f"{first.kind} {size}n={first.n}  vs {baseline}"
            rows.append((experiment, label, mean, half))
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 6.6), layout="constrained")
    groups = [["regimes", "warped"], ["width", "real"]]
    for ax, names in zip(axes, groups):
        part = [r for r in rows if r[0] in names]
        for y, (_, _, mean, half) in enumerate(part):
            colour = BLUE if mean - half > 0 else ORANGE if mean + half < 0 else GREY
            ax.errorbar(mean, y, xerr=half, color=colour, marker="o", ms=5, capsize=2)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(part)), [r[1] for r in part], size=9)
        ax.invert_yaxis()
    fig.supxlabel(
        "TFM-ACE minus best baseline, paired over seeds, 95% interval "
        "(blue: wins, orange: loses, grey: within noise)",
        size=12,
    )
    save(fig, "paired")


def null(data: pd.DataFrame) -> None:
    """Independent views and p-value calibration."""
    frame = data[data.experiment == "null"]
    fig, (left, right) = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
    for y, method in enumerate(ORDER):
        g = frame[frame.method == method]
        m, h = interval(g["corr"])
        colour = {OURS: BLUE, FOREST: ORANGE}.get(method, INK)
        left.errorbar(m, y, xerr=h, color=colour, marker="o", capsize=3)
    left.set_yticks(range(len(ORDER)), ["TFM-ACE" if m == OURS else m for m in ORDER])
    left.invert_yaxis()
    left.axvline(0, color=INK, lw=1)
    left.set_xlabel("mean held-out correlation, independent views")
    ours = frame[frame.method == OURS]["p_value"].sort_values()
    for values, colour, label in (
        (frame["p_value"].sort_values(), INK, f"all methods ({len(frame)} fits)"),
        (ours, BLUE, f"TFM-ACE ({len(ours)} fits)"),
    ):
        right.step(values, np.arange(1, len(values) + 1) / len(values), color=colour,
                   label=label, where="post")  # fmt: skip
    right.plot([0, 1], [0, 1], color=GREY, ls="--", label="calibrated")
    right.set_xlabel("held-out permutation p-value")
    right.set_ylabel("fraction of null fits below")
    right.legend()
    save(fig, "null")


def spread(ends: dict[str, float], gap: float) -> dict[str, float]:
    """Heights of end-of-line labels on a log axis, at least ``gap`` decades apart."""
    out: dict[str, float] = {}
    floor = -np.inf
    for label, y in sorted(ends.items(), key=lambda item: item[1]):
        floor = max(np.log10(y), floor + gap)
        out[label] = 10**floor
    return out


def cost(data: pd.DataFrame) -> None:
    """Run time."""
    frame = data[(data.experiment == "regimes")]
    fig, axes = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
    sizes = [100, 300, 1000, 3000]
    extras = pd.read_json(HERE / "extras.jsonl", lines=True)
    cpu = extras[extras.check == "cost"].set_index("n")
    on_gpu = {OURS: "TFM-ACE (T4 GPU)", "DCCA-FT": "DCCA-FT (T4 GPU)"}
    for ax, column, title in zip(
        axes,
        ("fit_s", "transform_s"),
        ("fit, including tuning", "transform of 2,000 rows"),
    ):
        medians = frame.groupby(["method", "n"])[column].median()
        ends = {}
        for method in ORDER:
            colour = {OURS: BLUE, FOREST: ORANGE}.get(method, GREY)
            y = medians[method].reindex(sizes)
            ax.plot(sizes, y, color=colour, marker="o", ms=5,
                    lw=2 if method in (OURS, FOREST) else 1)  # fmt: skip
            ends[on_gpu.get(method, method)] = y.iloc[-1]
        ax.plot(sizes, cpu[column].reindex(sizes), color=BLUE, marker="o",
                ms=5, lw=2, ls="--")  # fmt: skip
        ends["TFM-ACE (4 CPU cores)"] = cpu[column].loc[3000]
        ax.set(xscale="log", yscale="log", xlabel="training rows", title=title)
        low, high = np.log10(ax.get_ylim())
        for label, height in spread(ends, (high - low) / 32).items():
            ax.annotate(label, (3000, height), xytext=(6, 0),
                        textcoords="offset points", va="center", size=9)  # fmt: skip
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.set_xlim(80, 20000)
        ax.minorticks_off()
    axes[0].set_ylabel("seconds (one CPU core unless labelled)")
    save(fig, "cost")


def ablation(data: pd.DataFrame) -> None:
    """What each design choice does."""
    frame = data[data.experiment == "ablation"]
    names = ["ACE-TFM", "no fold-centring", "random start", "in-sample"]
    labels = ["as proposed", "no fold-centring", "random start", "in-sample"]
    titles = {
        ("linear", 0.0): "independent views\nn = 200 (truth 0)",
        ("linear", 0.5): "linear\nn = 200 (truth 0.5)",
        ("interaction", 0.6): "interaction\nn = 300 (truth 0.6)",
        ("additive", 0.6): "additive\nn = 300 (truth 0.6)",
    }
    fig, axes = plt.subplots(1, 4, figsize=SIZE, sharey=True, layout="constrained")
    for ax, ((kind, rho), title) in zip(axes, titles.items()):
        cell = frame[(frame.kind == kind) & np.isclose(frame.rho, rho)]
        for y, name in enumerate(names):
            g = cell[cell.method == name]
            for column, face, label in (
                ("train_corr", "white", "training scores"),
                ("corr", BLUE, "held-out"),
            ):
                m, h = interval(g[column])
                ax.errorbar(m, y, xerr=h, color=BLUE, mfc=face, marker="o", ms=7,
                            capsize=3, label=label if y == 0 else None)  # fmt: skip
        ax.axvline(rho, color=INK, ls=":", lw=1.2)
        ax.set_title(title, size=12)
        ax.set_xlim(-0.2, 1.05)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].invert_yaxis()
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=2)
    save(fig, "ablation")


def extras() -> None:
    """Three views."""
    data = pd.read_json(HERE / "extras.jsonl", lines=True)
    fig, left = plt.subplots(figsize=SIZE, layout="constrained")
    views = data[data.check == "multiview"]
    for y, (method, colour) in enumerate(
        [("TFM-ACE", BLUE), ("GAMCCA", INK), ("MCCA", INK)]
    ):
        m, h = interval(views[views.method == method]["corr"])
        left.errorbar(m, y, xerr=h, color=colour, marker="o", ms=7, capsize=3)
    left.axvline(0.8, color=INK, ls=":", lw=1.2)
    left.set_yticks(range(3), ["TFM-ACE", "GAMCCA", "MCCA"])
    left.set_ylim(2.5, -0.5)
    left.set_xlim(0, 0.9)
    left.set_title("Three views, 300 rows (ceiling 0.8)", size=12)
    left.set_xlabel("mean pairwise held-out correlation")
    save(fig, "extras")


def components() -> None:
    """The first two components against their known correlations."""
    data = pd.read_json(HERE / "extras.jsonl", lines=True)
    data = data[data.check == "components"]
    designs = {
        "warped": ("Gaussian views\nunder transforms", (0.9, 0.5)),
        "two nonlinear": ("an additive and\nan interaction signal", (0.8, 0.6)),
        "one linear": ("a single\nlinear signal", (0.8, 0.0)),
        "one additive": ("a single\nadditive signal", (0.8, 0.0)),
        "one interaction": ("a single\ninteraction", (0.8, 0.0)),
    }
    fig, axes = plt.subplots(1, 5, figsize=SIZE, sharey=True, layout="constrained")
    for ax, (design, (title, truth)) in zip(axes, designs.items()):
        cell = data[data.design == design]
        for offset, method, colour in (
            (-0.2, "TFM-ACE", BLUE),
            (0.0, "GAMCCA", AQUA),
            (0.2, "CCA", INK),
        ):
            found = np.array(cell[cell.method == method]["corr"].tolist())
            for k in range(2):
                m, h = interval(pd.Series(found[:, k]))
                ax.errorbar(k + offset, m, h, color=colour, marker="o", ms=7,
                            capsize=3, label=method if k == 0 else None)  # fmt: skip
        for k, value in enumerate(truth):
            ax.hlines(value, k - 0.35, k + 0.35, color=INK, ls=":",
                      label="truth" if k == 0 else None)  # fmt: skip
        ax.set_xticks([0, 1], ["first", "second"])
        ax.set_title(title, size=12)
    axes[0].set_ylabel("held-out correlation of each component")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=4)  # fmt: skip
    save(fig, "components")


def four() -> None:
    """Four components against their known correlations."""
    data = pd.read_json(HERE / "extras.jsonl", lines=True)
    data = data[data.check == "four"]
    methods = [
        ("ACECCA", "ACECCA, spline deflation", BLUE),
        ("ACECCA-projection", "ACECCA, projection", ORANGE),
        ("GAMCCA", "GAMCCA", AQUA),
        ("CCA", "CCA", INK),
    ]
    methods = [m for m in methods if m[0] in set(data.method)]
    offsets = np.linspace(-0.27, 0.27, len(methods))
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True, layout="constrained")
    for ax, (design, title) in zip(
        axes,
        [
            ("gaussian", "Gaussian pairs under monotone warps"),
            ("nonlinear", "four unrelated nonlinear associations"),
        ],
    ):
        cell = data[data.design == design]
        for offset, (method, label, colour) in zip(offsets, methods):
            found = np.array(cell[cell.method == method]["corr"].tolist())
            for k in range(4):
                m, h = interval(pd.Series(found[:, k]))
                ax.errorbar(k + offset, m, h, color=colour, marker="o", ms=7,
                            capsize=3, label=label if k == 0 else None)  # fmt: skip
        for k, value in enumerate((0.8, 0.7, 0.6, 0.5)):
            ax.hlines(value, k - 0.38, k + 0.38, color=INK, ls=":",
                      label="truth" if k == 0 else None)  # fmt: skip
        ax.set_xticks(range(4), ["first", "second", "third", "fourth"])
        ax.set_title(title, size=12)
    axes[0].set_ylabel("held-out correlation of each component")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(methods) + 1)  # fmt: skip
    save(fig, "four")


def main() -> None:
    """Draw every figure the results allow."""
    OUT.mkdir(exist_ok=True)
    data = pd.read_json(HERE / "results.jsonl", lines=True)
    present = set(data.experiment)
    for figure in (ablation, null, regimes, warped, real, width, cost, paired):
        needed = {figure.__name__}
        if figure in (cost, paired):
            needed = {"regimes"}
        if needed <= present:
            figure(data)
    extras()
    components()
    four()


if __name__ == "__main__":
    main()

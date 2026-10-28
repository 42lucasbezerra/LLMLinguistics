"""Plots of metric results."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib import colormaps, patheffects
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = "#2a78d6"
# Run colours, assigned in this fixed order: purple, teal, burnt orange, magenta, amber, emerald,
# sky, salmon. For up to seven runs every pair stays distinguishable under protanopia, deuteranopia
# and tritanopia (OKLab ΔE ≥ 8), as all runs appear together in every figure; the eighth dips to
# 7.4, still told apart by the legend and value labels. Past eight runs, runs are shaded along a
# sequential colormap instead, since more hues can't be told apart.
CATEGORICAL = ["#5b21b6", "#14b8a6", "#c2410c", "#d946ef", "#f59e0b", "#047857", "#0284c7", "#fb7185"]


def plot_zipf(rows: Sequence[dict[str, object]], path: Path, title: str, slope: float) -> None:
    """Save a log-log plot of frequency against rank (see metrics.zipf.zipf_table) as a PNG.

    A dashed reference line shows ideal Zipf's law (slope -1), anchored at the most frequent
    word: frequency(rank) = frequency(1) / rank. Points falling faster than the line mean usage
    is concentrated on fewer words than Zipf predicts; points above it mean a flatter spread.
    """
    ranks = [row["rank"] for row in rows]
    frequencies = [row["frequency"] for row in rows]

    figure = Figure(figsize=(7, 5), dpi=150, facecolor=SURFACE)
    ax = figure.add_subplot()
    ax.set_facecolor(SURFACE)
    ax.loglog(ranks, frequencies, color=SERIES, linewidth=2, label="Observed")
    ax.loglog(
        ranks,
        [frequencies[0] / rank for rank in ranks],
        color=TEXT_SECONDARY,
        linewidth=1.5,
        linestyle="--",
        label="Zipf's law (slope −1)",
    )

    ax.set_xlabel("Rank", color=TEXT_SECONDARY)
    ax.set_ylabel("Frequency (share of all words)", color=TEXT_SECONDARY)
    figure.suptitle(title, x=0.125, ha="left", fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_title(
        f"Fitted slope {slope:.2f} · {len(rows):,} distinct words".replace("-", "−"),
        loc="left",
        fontsize=10,
        color=TEXT_SECONDARY,
    )
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SECONDARY, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(frameon=False, labelcolor=TEXT_PRIMARY)

    figure.savefig(path, facecolor=SURFACE, bbox_inches="tight")


def run_colors(runs: Sequence[str]) -> dict[str, str]:
    """Give each run a colour, in order, so a run keeps its colour however many runs follow it."""
    if len(runs) > len(CATEGORICAL):
        cmap = colormaps["viridis"]
        return {run: cmap(i / (len(runs) - 1)) for i, run in enumerate(runs)}
    return dict(zip(runs, CATEGORICAL))


def format_value(value: float, digits: int = 3) -> str:
    """Compact axis label: 1.2M · 25k · 90.7 · 0.0235, with a true minus sign."""
    for scale, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            return f"{value / scale:.{digits}g}{suffix}".replace("-", "−")
    return f"{value:.{digits}g}".replace("-", "−")


def format_ticks(ticks: Sequence[float]) -> list[str]:
    """Label an axis's ticks with as few significant digits as keep every label distinct."""
    for digits in range(3, 10):
        texts = [format_value(tick, digits) for tick in ticks]
        if len(set(texts)) == len(texts):
            return texts
    return texts


def axis_range(values: Sequence[float]) -> list[float]:
    """Round tick values spanning `values`; the first and last are the axis's bottom and top."""
    low, high = min(values), max(values)
    if low == high:
        pad = abs(low) * 0.05 or 0.5
        low, high = low - pad, high + pad
    ticks = MaxNLocator(nbins=4).tick_values(low, high)
    return [tick for tick in ticks if tick >= low - (ticks[1] - ticks[0])]


def plot_parallel_coordinates(
    metrics: Mapping[str, Mapping[str, float]],
    groups: Mapping[str, Sequence[str]],
    labels: Mapping[str, str],
    path: Path,
    title: str,
    colors: Mapping[str, object],
) -> None:
    """Save a parallel-coordinates plot as a PNG: one vertical axis per metric, one line per run.

    `metrics` maps each metric to {run: value}; `groups` orders the axes and names each group above
    its axes; `labels` gives each axis its caption. Every axis has its own scale (round ticks just
    covering the runs' values), so metrics of any size sit side by side. A run missing a value has
    a gap in its line there.
    """
    names = [name for group in groups.values() for name in group]
    ranges = {
        name: axis_range([v for v in metrics[name].values() if _is_number(v)] or [0.0])
        for name in names
    }

    def position(name: str, value: object) -> float:
        if not _is_number(value):
            return math.nan
        ticks = ranges[name]
        return (value - ticks[0]) / (ticks[-1] - ticks[0])

    figure = Figure(figsize=(max(4.5, 1.05 * len(names) + 2.5), 6.2), dpi=150, facecolor=SURFACE)
    ax = figure.add_subplot()
    ax.set_facecolor(SURFACE)
    ax.set_xlim(-0.35, len(names) - 0.6)
    ax.set_ylim(-0.04, 1.04)
    ax.axis("off")

    for x, name in enumerate(names):
        ax.plot([x, x], [0, 1], color=TEXT_SECONDARY, linewidth=0.8, zorder=1)
        for tick, text in zip(ranges[name], format_ticks(ranges[name])):
            y = position(name, tick)
            ax.plot([x - 0.03, x], [y, y], color=TEXT_SECONDARY, linewidth=0.8, zorder=1)
            # Drawn over the run lines with a thin surface-coloured outline, so lines never strike
            # through the digits but stay visible between them.
            ax.text(x - 0.05, y, text, ha="right", va="center", fontsize=7,
                    color=TEXT_SECONDARY, zorder=3,
                    path_effects=[patheffects.withStroke(linewidth=2, foreground=SURFACE)])
        ax.text(x, 1.06, labels.get(name, name), ha="center", va="bottom", fontsize=8,
                color=TEXT_PRIMARY, linespacing=1.1)

    for run, color in colors.items():
        ys = [position(name, metrics[name].get(run)) for name in names]
        ax.plot(range(len(names)), ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1, label=run, zorder=2)

    # Group names above their axes, with a rule spanning the group; a lone group is the title's job.
    start = 0
    for group, members in groups.items() if len(groups) > 1 else ():
        end = start + len(members) - 1
        ax.plot([start - 0.2, end + 0.2], [1.18, 1.18], color=GRID, linewidth=1.5, clip_on=False)
        ax.text((start + end) / 2, 1.19, group, ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=TEXT_SECONDARY)
        start = end + 1

    ax.text(0, 1.25 if len(groups) > 1 else 1.18, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=13,
            fontweight="bold", color=TEXT_PRIMARY)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncols=max(1, min(4, len(colors), len(names) // 2)),
              frameon=False, labelcolor=TEXT_PRIMARY, fontsize=8)
    figure.savefig(path, facecolor=SURFACE, bbox_inches="tight")


def plot_metric_bars(
    metrics: Mapping[str, Mapping[str, object]],
    labels: Mapping[str, str],
    path: Path,
    title: str,
    colors: Mapping[str, object],
) -> None:
    """Save a row of narrow bar charts as a PNG: one panel per metric, one bar per run.

    `metrics` maps each metric to {run: value}; a value is a number, or a distribution dict whose
    mean is drawn (the spread is left to comparison.csv to keep the chart easy to read). Each panel
    has its own y-axis starting at zero, so bar heights compare within a metric. Missing values
    leave a gap.
    """
    names = list(metrics)
    runs = list(colors)
    panel_width = 0.3 * len(runs) + 1.1
    figure = Figure(figsize=(max(3.0, panel_width * len(names)), 3.8), dpi=150, facecolor=SURFACE)
    axes = figure.subplots(1, len(names), squeeze=False)[0]

    for ax, name in zip(axes, names):
        ax.set_facecolor(SURFACE)
        ax.set_title(labels.get(name, name), fontsize=9, color=TEXT_PRIMARY, pad=10)
        for x, run in enumerate(runs):
            value = metrics[name].get(run)
            mean = value.get("mean") if isinstance(value, Mapping) else value
            if not _is_number(mean):
                continue
            ax.bar(x, mean, width=0.7, color=colors[run], zorder=2)
            ax.annotate(format_value(mean), (x, mean), xytext=(0, 3 if mean >= 0 else -3),
                        textcoords="offset points", ha="center", va="bottom" if mean >= 0 else "top",
                        fontsize=7, color=TEXT_PRIMARY)
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.margins(y=0.15)
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8, zorder=2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(lambda value, _: format_value(value, 4))
        ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=7, length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)

    figure.tight_layout(w_pad=1.5)
    # Placed above the panels after layout; bbox_inches="tight" grows the image to fit it.
    figure.text(0.01, 1.0, title, ha="left", va="bottom", fontsize=13, fontweight="bold",
                color=TEXT_PRIMARY)
    handles = [Rectangle((0, 0), 1, 1, color=colors[run]) for run in runs]
    figure.legend(handles, runs, loc="upper left", bbox_to_anchor=(0.01, 0.0), frameon=False,
                  ncols=max(1, min(3, len(runs), len(names))), fontsize=8, labelcolor=TEXT_PRIMARY,
                  handlelength=1, handleheight=1)
    figure.savefig(path, facecolor=SURFACE, bbox_inches="tight")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isnan(value)

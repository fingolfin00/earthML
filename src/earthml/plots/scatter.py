from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.lines import Line2D
from matplotlib.typing import ColorType

from .defaults import METRIC_NAMES
from .utils import lighten

# ==========================================================
# Scatter point definition
# ==========================================================

@dataclass(frozen=True)
class ScatterPoint:
    x: float
    y: float
    variable: str
    region: str
    leadtime: object
    start_month: object
    total_months: object
    experiment: str


def point_field(point: ScatterPoint, field: str) -> object:
    return getattr(point, field)

# ==========================================================
# Category styling
# ==========================================================

def _category_values(
    points: Sequence[ScatterPoint],
    field: str,
) -> list[object]:
    return sorted(
        {point_field(point, field) for point in points},
        key=str,
    )


def _category_label(
    field: str,
    value: object,
    category_labels: Mapping[str, Mapping[object, str]],
) -> str:
    return category_labels.get(field, {}).get(value, str(value))


def _base_color(cmap: Colormap, index: int) -> ColorType:
    r, g, b, a = cmap(index % cmap.N)

    return float(r), float(g), float(b), float(a)


def _shade_color(
    base: ColorType,
    *,
    index: int,
    count: int,
    strength: float,
) -> tuple[float, float, float]:
    amount = strength * index / max(1, count - 1)

    return lighten(base, amount)


# Scatter and regression rendering
# ==========================================================

def _draw_scatter_points(
    ax: Axes,
    points: Sequence[ScatterPoint],
    *,
    color_by: str,
    marker_by: str,
    shade_by: str,
    color_values: Sequence[object],
    marker_values: Sequence[object],
    shade_values: Sequence[object],
    cmap: Colormap,
    markers: Sequence[str],
    point_size: float,
    edgecolor: ColorType,
    linewidth: float,
    shade_strength: float,
) -> None:
    groups: dict[tuple[object, object, object], list[ScatterPoint]] = {}

    for point in points:
        key = (
            point_field(point, color_by),
            point_field(point, shade_by),
            point_field(point, marker_by),
        )

        groups.setdefault(key, []).append(point)

    for color_i, color_value in enumerate(color_values):
        base = _base_color(cmap, color_i)

        for shade_i, shade_value in enumerate(shade_values):
            shade = _shade_color(
                base,
                index=shade_i,
                count=len(shade_values),
                strength=shade_strength,
            )

            for marker_i, marker_value in enumerate(marker_values):
                subset = groups.get((color_value, shade_value, marker_value))

                if not subset:
                    continue

                ax.scatter(
                    [point.x for point in subset],
                    [point.y for point in subset],
                    color=shade,
                    marker=markers[marker_i % len(markers)],
                    s=point_size,
                    edgecolor=edgecolor,
                    linewidth=linewidth,
                )


def _draw_fit_lines(
    ax: Axes,
    points: Sequence[ScatterPoint],
    *,
    marker_by: str,
    shade_by: str,
    marker_values: Sequence[object],
    shade_values: Sequence[object],
    shade_strength: float,
    fit_min_points: int,
) -> None:
    """Fit lines by shade and marker, pooling the color categories."""

    neutral_base = (0.2, 0.2, 0.2)
    linestyles = ("-", "--", ":", "-.")

    groups: dict[tuple[object, object], list[ScatterPoint]] = {}

    for point in points:
        key = (
            point_field(point, shade_by),
            point_field(point, marker_by),
        )

        groups.setdefault(key, []).append(point)

    for shade_i, shade_value in enumerate(shade_values):
        color = _shade_color(
            neutral_base,
            index=shade_i,
            count=len(shade_values),
            strength=shade_strength,
        )

        for marker_i, marker_value in enumerate(marker_values):
            subset = groups.get((shade_value, marker_value), [])

            if len(subset) < fit_min_points:
                continue

            x = np.asarray([point.x for point in subset], dtype=float)
            y = np.asarray([point.y for point in subset], dtype=float)

            mask = np.isfinite(x) & np.isfinite(y)
            x = x[mask]
            y = y[mask]

            if x.size < max(2, fit_min_points) or np.allclose(x, x[0]):
                continue

            slope, intercept = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 200)

            ax.plot(
                xs,
                slope * xs + intercept,
                color=color,
                linestyle=linestyles[marker_i % len(linestyles)],
                linewidth=1.0,
                alpha=0.9,
            )

# ==========================================================
# Legend and axes
# ==========================================================

def _legend_header(field: str) -> str:
    return field.replace("_", " ").title()


def _add_scatter_legend(
    ax: Axes,
    *,
    color_by: str,
    marker_by: str,
    shade_by: str,
    color_values: Sequence[object],
    marker_values: Sequence[object],
    shade_values: Sequence[object],
    category_labels: Mapping[str, Mapping[object, str]],
    cmap: Colormap,
    markers: Sequence[str],
    edgecolor: ColorType,
    shade_strength: float,
) -> None:
    handles: list[Line2D] = []

    # ----------------------------------------------------------
    # Color categories
    # ----------------------------------------------------------

    handles.append(
        Line2D([], [], linestyle="None", label=_legend_header(color_by))
    )

    for i, value in enumerate(color_values):
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markersize=7,
                markerfacecolor=_base_color(cmap, i),
                markeredgecolor=edgecolor,
                label=_category_label(color_by, value, category_labels),
            )
        )

    # ----------------------------------------------------------
    # Shade categories
    # ----------------------------------------------------------

    handles.append(
        Line2D([], [], linestyle="None", label=_legend_header(shade_by))
    )

    for i, value in enumerate(shade_values):
        shade = _shade_color(
            (0.2, 0.2, 0.2),
            index=i,
            count=len(shade_values),
            strength=shade_strength,
        )

        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markersize=7,
                markerfacecolor=shade,
                markeredgecolor=edgecolor,
                label=_category_label(shade_by, value, category_labels),
            )
        )

    # ----------------------------------------------------------
    # Marker categories
    # ----------------------------------------------------------

    handles.append(
        Line2D([], [], linestyle="None", label=_legend_header(marker_by))
    )

    for i, value in enumerate(marker_values):
        handles.append(
            Line2D(
                [0],
                [0],
                marker=markers[i % len(markers)],
                linestyle="None",
                markersize=7,
                markerfacecolor="white",
                markeredgecolor="black",
                label=_category_label(marker_by, value, category_labels),
            )
        )

    legend = ax.legend(
        handles=handles,
        loc="best",
        fontsize=9,
        frameon=False,
    )

    headings = {
        _legend_header(color_by),
        _legend_header(shade_by),
        _legend_header(marker_by),
    }

    for text in legend.get_texts():
        if text.get_text() in headings:
            text.set_weight("bold")


def _shade_improvement_region(ax: Axes) -> None:
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    if xmax > 0:
        ax.axvspan(
            0,
            xmax,
            color="green",
            alpha=0.06,
            zorder=0,
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

# ==========================================================
# Metric improvement scatter
# ==========================================================

def plot_metric_improvement_scatter(
    points: Sequence[ScatterPoint],
    *,
    forecast_metric: str,
    diff_metric: str,
    out_file: Path,
    color_by: str = "variable",
    marker_by: str = "leadtime",
    shade_by: str = "total_months",
    category_labels: Mapping[str, Mapping[object, str]] | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    figsize: tuple[float, float] = (12, 12),
    cmap_name: str = "tab10",
    markers: Sequence[str] = ("o", "s", "^", "D", "v", "P", "X"),
    point_size: float = 22,
    edgecolor: ColorType = "black",
    linewidth: float = 0.3,
    shade_strength: float = 0.65,
    fit_lines: bool = True,
    fit_min_points: int = 3,
    shade_improvement_region: bool = True,
    plot_title: bool = True,
    plot_labels: bool = True,
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 200,
) -> None:
    """Plot metric improvements against forecast metrics.

    Positive x values are assumed to represent improvement. Color, marker
    and shade encode separate categories; regressions pool color categories.
    """

    if points and not markers:
        raise ValueError("At least one scatter marker is required.")

    fig, ax = plt.subplots(figsize=figsize)

    try:
        # ----------------------------------------------------------
        # Category styling and scatter points
        # ----------------------------------------------------------

        if points:
            color_values = _category_values(points, color_by)
            marker_values = _category_values(points, marker_by)
            shade_values = _category_values(points, shade_by)

            cmap = plt.get_cmap(cmap_name)

            _draw_scatter_points(
                ax,
                points,
                color_by=color_by,
                marker_by=marker_by,
                shade_by=shade_by,
                color_values=color_values,
                marker_values=marker_values,
                shade_values=shade_values,
                cmap=cmap,
                markers=markers,
                point_size=point_size,
                edgecolor=edgecolor,
                linewidth=linewidth,
                shade_strength=shade_strength,
            )

            if fit_lines:
                _draw_fit_lines(
                    ax,
                    points,
                    marker_by=marker_by,
                    shade_by=shade_by,
                    marker_values=marker_values,
                    shade_values=shade_values,
                    shade_strength=shade_strength,
                    fit_min_points=fit_min_points,
                )

            ax.axvline(0, color="black", alpha=0.5, linewidth=0.8)

            _add_scatter_legend(
                ax,
                color_by=color_by,
                marker_by=marker_by,
                shade_by=shade_by,
                color_values=color_values,
                marker_values=marker_values,
                shade_values=shade_values,
                category_labels=category_labels or {},
                cmap=cmap,
                markers=markers,
                edgecolor=edgecolor,
                shade_strength=shade_strength,
            )

        # ----------------------------------------------------------
        # Labels and axes
        # ----------------------------------------------------------

        if plot_title:
            if title is not None:
                ax.set_title(title, fontsize=title_size)
            elif not points:
                ax.set_title("No data", fontsize=title_size)

        if plot_labels:
            diff_name = METRIC_NAMES.get(diff_metric, diff_metric) if points else diff_metric
            forecast_name = (
                METRIC_NAMES.get(forecast_metric, forecast_metric)
                if points
                else forecast_metric
            )

            ax.set_xlabel(
                xlabel or f"{diff_name} improvement",
                fontsize=label_size,
            )
            ax.set_ylabel(
                ylabel or forecast_name,
                fontsize=label_size,
            )

        ax.tick_params(axis="both", labelsize=tick_size)
        ax.grid(alpha=0.3)

        if points and shade_improvement_region:
            fig.canvas.draw()
            _shade_improvement_region(ax)

        # ----------------------------------------------------------
        # Save
        # ----------------------------------------------------------

        out_file.parent.mkdir(parents=True, exist_ok=True)

        if points:
            fig.tight_layout()

        fig.savefig(
            out_file,
            dpi=dpi,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

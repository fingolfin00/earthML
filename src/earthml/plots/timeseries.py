from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from matplotlib.axes import Axes
from matplotlib.dates import date2num
from matplotlib.figure import Figure
from matplotlib.typing import ColorType

from .defaults import (
    METRIC_NAMES,
    METRIC_UNITS,
    MODEL_COLORS,
    SERIES_COLORS,
)
from .definitions import ImprovementRepresentation
from .utils import (
    convert_to_da_list,
    get_improvement_unit_from_model,
    get_plot_metric_unit_and_scale,
    get_plot_unit_and_scale,
    get_variable_name,
    lead_label,
)

# ==========================================================
# Time series preparation
# ==========================================================

def reduce_to_timeseries(
    da: xr.DataArray,
    *,
    spatial_dims: tuple[str, str] = ("latitude", "longitude"),
) -> xr.DataArray:
    """Reduce a field over its available spatial dimensions."""

    reduce_dims = [dim for dim in spatial_dims if dim in da.dims]

    if len(reduce_dims) == 2:
        weights = xr.apply_ufunc(
            np.cos,
            xr.apply_ufunc(
                np.deg2rad,
                da[spatial_dims[0]],
                dask="allowed",
            ),
            dask="allowed",
        )

        return da.weighted(weights).mean(
            reduce_dims,
            skipna=True,
        )

    if reduce_dims:
        return da.mean(
            reduce_dims,
            skipna=True,
        )

    return da


def _prepare_metric_inputs(
    das: xr.DataArray | xr.Dataset | Sequence[xr.DataArray | xr.Dataset],
    *,
    var: str,
    models: str | Sequence[str],
    labels: str | Sequence[str] | None,
    das_member: (
        xr.DataArray | xr.Dataset
        | Sequence[xr.DataArray | xr.Dataset | None]
        | None
    ),
) -> tuple[
    list[str],
    list[str],
    list[xr.DataArray | None],
    list[xr.DataArray | None],
]:
    """Resolve the model, label and DataArray lists."""

    model_list = [models] if isinstance(models, str) else list(models)

    if labels is None:
        label_list = model_list
    elif isinstance(labels, str):
        label_list = [labels]
    else:
        label_list = list(labels)

    if len(label_list) != len(model_list):
        raise ValueError(
            "Select the same number of labels and models. "
            f"Got {len(label_list)} labels and {len(model_list)} models."
        )

    plot_das = convert_to_da_list(
        das,
        var,
    )

    if len(plot_das) != len(model_list):
        raise ValueError(
            "Select the same number of models and timeseries DataArrays. "
            f"Got {len(model_list)} models and {len(plot_das)} DataArrays."
        )

    plot_das_member: list[xr.DataArray | None]

    if das_member is None:
        plot_das_member = [None] * len(plot_das)

    else:
        plot_das_member = convert_to_da_list(
            das_member,
            var,
        )

        if len(plot_das_member) != len(plot_das):
            raise ValueError(
                "Select the same number of timeseries and member DataArrays."
            )

    return model_list, label_list, plot_das, plot_das_member


def _resolve_metric_units(
    sample_da: xr.DataArray,
    *,
    models: Sequence[str],
    var: str,
    metric: str,
    improvement_unit: ImprovementRepresentation | None,
    var_plot_config: dict,
    force_scale: float | None,
) -> tuple[ImprovementRepresentation | None, str, float]:
    """Resolve the improvement representation and common plotting scale."""

    if improvement_unit is None:
        inferred_units: set[ImprovementRepresentation] = {
            unit
            for model in models
            if (unit := get_improvement_unit_from_model(model)) is not None
        }

        if len(inferred_units) > 1:
            raise ValueError(
                "All curves in one timeseries must use the same "
                f"improvement representation, got {sorted(inferred_units)!r}."
            )

        if inferred_units:
            improvement_unit = next(iter(inferred_units))

    if improvement_unit in {"%", "improved_percentage"}:
        plot_unit = "%"
        scale = 1.0

    elif improvement_unit == "normalized":
        plot_unit = ""
        scale = 1.0

    else:
        plot_unit, scale = get_plot_metric_unit_and_scale(
            sample_da,
            var=var,
            metric=metric,
            var_plot_config=var_plot_config,
        )

    if force_scale is not None:
        scale = float(force_scale)

    return improvement_unit, plot_unit, scale


def _select_leadtime(
    da: xr.DataArray,
    *,
    leadtime_dim: str,
    lead_value: object | None,
) -> xr.DataArray:
    if lead_value is not None and leadtime_dim in da.dims:
        return da.sel({leadtime_dim: lead_value})

    return da


def _prepare_series(
    da: xr.DataArray,
    *,
    time_dim: str,
    member_dim: str | None = None,
    scale: float = 1.0,
    drop_coords: bool = True,
) -> xr.DataArray:
    """Validate and materialize a central or ensemble time series."""

    required_dims = (time_dim,) if member_dim is None else (member_dim, time_dim)

    missing_dims = [dim for dim in required_dims if dim not in da.dims]

    if missing_dims:
        raise ValueError(
            f"Missing time series dimensions: {missing_dims}. "
            f"Available dimensions: {da.dims}."
        )

    # Keep time and ensemble dimensions even when they contain one value.
    squeeze_dims = [
        dim
        for dim in da.dims
        if dim not in required_dims and da.sizes[dim] == 1
    ]

    if squeeze_dims:
        da = da.squeeze(squeeze_dims, drop=True)

    extra_dims = [dim for dim in da.dims if dim not in required_dims]

    if extra_dims:
        raise ValueError(
            "Unexpected dimensions remain before plotting timeseries: "
            f"{extra_dims}. Expected only {required_dims}, got {da.dims}."
        )

    if drop_coords:
        da = da.reset_coords(drop=True)

    with ProgressBar():
        da = da.transpose(*required_dims).compute()

    return da / scale if scale != 1.0 else da


def _prepare_field_inputs(
    series: Mapping[str, xr.DataArray | None],
    member_series: Mapping[str, xr.DataArray | None] | None,
    *,
    var: str,
    realization_dim: str,
    spatial_dims: tuple[str, str],
) -> tuple[dict[str, xr.DataArray], dict[str, xr.DataArray], str]:
    """Reduce spatial fields and align all series on their common coordinates."""

    valid = {
        name: da
        for name, da in series.items()
        if da is not None
    }

    valid_members = {
        name: da
        for name, da in (member_series or {}).items()
        if da is not None and realization_dim in da.dims
    }

    if not valid and not valid_members:
        return {}, {}, ""

    first = next(iter([*valid.values(), *valid_members.values()]))

    plot_unit, scale = get_plot_unit_and_scale(
        first,
        var,
    )

    reduced = {
        name: reduce_to_timeseries(
            da / scale,
            spatial_dims=spatial_dims,
        )
        for name, da in valid.items()
    }

    reduced_members = {
        name: reduce_to_timeseries(
            da / scale,
            spatial_dims=spatial_dims,
        )
        for name, da in valid_members.items()
    }

    # Preserve the original inner alignment across the complete collection.
    aligned = xr.align(
        *reduced.values(),
        *reduced_members.values(),
        join="inner",
    )

    n_series = len(reduced)

    reduced = dict(zip(reduced, aligned[:n_series], strict=True))
    reduced_members = dict(zip(reduced_members, aligned[n_series:], strict=True))

    return reduced, reduced_members, plot_unit

# ==========================================================
# Ensemble preparation and rendering
# ==========================================================

def _get_ensemble_bounds(
    members: xr.DataArray,
    *,
    member_dim: str,
    spread: Literal["std", "minmax"] | None,
    mean: xr.DataArray | None = None,
) -> tuple[xr.DataArray | None, xr.DataArray | None]:
    """Calculate an ensemble's standard deviation or min-max bounds."""

    if spread is None:
        return None, None

    if spread == "std":
        if mean is None:
            mean = members.mean(member_dim, skipna=True)

        std = members.std(member_dim, skipna=True)

        return mean - std, mean + std

    if spread == "minmax":
        return (
            members.min(member_dim, skipna=True),
            members.max(member_dim, skipna=True),
        )

    raise ValueError(
        f"Unsupported ensemble spread={spread!r}. Choose 'std' or 'minmax'."
    )


def _prepare_neural_series(
    da: xr.DataArray,
    *,
    time_dim: str,
    spread: Literal["std", "minmax"] | None,
    plot_members: bool,
    scale: float = 1.0,
) -> tuple[
    xr.DataArray,
    xr.DataArray | None,
    xr.DataArray | None,
    xr.DataArray | None,
]:
    """Prepare the neural mean, optional members and spread in plotting units."""

    members: xr.DataArray | None = None
    lower: xr.DataArray | None = None
    upper: xr.DataArray | None = None

    if "neural_member" in da.dims:
        if plot_members or spread is not None:
            # Materialize once when both the mean and member data are needed.
            neural = _prepare_series(
                da,
                time_dim=time_dim,
                member_dim="neural_member",
            )

            mean = neural.mean("neural_member", skipna=True)

            lower, upper = _get_ensemble_bounds(
                neural,
                member_dim="neural_member",
                spread=spread,
                mean=mean,
            )

            if plot_members:
                members = neural / scale

            if lower is not None and upper is not None:
                lower = lower / scale
                upper = upper / scale

            da = mean

        else:
            da = da.mean("neural_member", skipna=True)

    da = _prepare_series(
        da,
        time_dim=time_dim,
        scale=scale,
    )

    return da, members, lower, upper


def _draw_ensemble_members(
    ax: Axes,
    x: np.ndarray,
    members: xr.DataArray,
    *,
    member_dim: str,
    color: ColorType | None,
    linewidth: float,
    linestyle: str,
    alpha: float,
    offset: float = 0.0,
    zorder: float | None = None,
) -> None:
    for i in range(members.sizes[member_dim]):
        member = members.isel({member_dim: i})

        ax.plot(
            x,
            member.values + offset,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=alpha,
            zorder=zorder,
        )


def _draw_neural_ensemble(
    ax: Axes,
    x: np.ndarray,
    *,
    members: xr.DataArray | None,
    lower: xr.DataArray | None,
    upper: xr.DataArray | None,
    color: ColorType | None,
    member_alpha: float,
    member_linewidth: float,
    member_linestyle: str,
    spread_alpha: float,
    offset: float = 0.0,
    spread_zorder: float | None = None,
) -> None:
    if members is not None:
        _draw_ensemble_members(
            ax,
            x,
            members,
            member_dim="neural_member",
            color=color,
            linewidth=member_linewidth,
            linestyle=member_linestyle,
            alpha=member_alpha,
            offset=offset,
            zorder=2,
        )

    if lower is not None and upper is not None:
        ax.fill_between(
            x,
            lower.values + offset,
            upper.values + offset,
            color=color,
            alpha=spread_alpha,
            linewidth=0,
            zorder=spread_zorder,
        )


def _draw_physical_ensemble(
    ax: Axes,
    members: xr.DataArray | None,
    *,
    time_dim: str,
    realization_dim: str,
    color: ColorType | None,
    plot_members: bool,
    spread: Literal["std", "minmax"] | None,
    member_alpha: float,
    member_linewidth: float,
    member_linestyle: str,
    offset: float = 0.0,
    scale: float = 1.0,
    reference: xr.DataArray | None = None,
) -> None:
    if not plot_members and spread is None:
        return

    if members is None or realization_dim not in members.dims:
        return

    members = _prepare_series(
        members,
        time_dim=time_dim,
        member_dim=realization_dim,
        scale=scale,
    )

    # Do not silently plot a member's values at another series' timestamps
    if (
        reference is not None
        and not members.get_index(time_dim).equals(
            reference.get_index(time_dim)
        )
    ):
        raise ValueError("Physical member timestamps differ from the central series")

    x = members[time_dim].values

    if plot_members:
        _draw_ensemble_members(
            ax,
            x,
            members,
            member_dim=realization_dim,
            color=color,
            linewidth=member_linewidth,
            linestyle=member_linestyle,
            alpha=member_alpha,
            offset=offset,
        )

    lower, upper = _get_ensemble_bounds(
        members,
        member_dim=realization_dim,
        spread=spread,
    )

    if lower is not None and upper is not None:
        ax.fill_between(
            x,
            lower.values + offset,
            upper.values + offset,
            alpha=0.18,
            color=color,
        )


# ==========================================================
# Extrema and selected timestamp annotations
# ==========================================================


def _extrema_period_mask(
    times: np.ndarray,
    period: Literal["train", "val", "test", "full"],
    *,
    time_range: tuple[str, str],
    train_start: str | None,
    train_end: str | None,
    val_end: str | None,
    test_end: str | None,
) -> np.ndarray:
    """Select the same period boundaries as the original metric renderer."""

    times = np.asarray(times).astype("datetime64[ns]")

    if period == "full":
        return np.ones(times.shape, dtype=bool)

    if period == "train":
        if train_end is None:
            raise ValueError("train_end is required for train-period extrema.")

        start = train_start if train_start is not None else time_range[0]

        return (
            (times >= np.datetime64(start))
            & (times <= np.datetime64(train_end))
        )

    if period == "val":
        if train_end is None or val_end is None:
            raise ValueError(
                "train_end and val_end are required for validation-period extrema."
            )

        return (
            (times > np.datetime64(train_end))
            & (times <= np.datetime64(val_end))
        )

    if period == "test":
        if val_end is None:
            raise ValueError("val_end is required for test-period extrema.")

        end = test_end if test_end is not None else time_range[1]

        return (
            (times > np.datetime64(val_end))
            & (times <= np.datetime64(end))
        )

    raise ValueError(f"Unsupported extrema period {period!r}.")


def _find_extrema(
    series: xr.DataArray,
    *,
    time_dim: str,
    period_mask: np.ndarray,
    n_min: int,
    n_max: int,
) -> list[tuple[str, int, np.datetime64, float]]:
    values = np.asarray(
        series.values,
        dtype=float,
    )
    times = np.asarray(
        series[time_dim].values,
        dtype="datetime64[ns]",
    )

    indices = np.flatnonzero(np.isfinite(values) & period_mask)

    if not indices.size:
        return []

    extrema: list[tuple[str, int, np.datetime64, float]] = []

    period_values = values[indices]
    order = np.argsort(period_values)

    if n_min > 0:
        for rank, local_idx in enumerate(order[:n_min], start=1):
            idx = indices[local_idx]
            extrema.append(
                (
                    "min",
                    rank,
                    np.datetime64(times[idx]),
                    float(values[idx]),
                )
            )

    if n_max > 0:
        for rank, local_idx in enumerate(order[::-1][:n_max], start=1):
            idx = indices[local_idx]
            extrema.append(
                (
                    "max",
                    rank,
                    np.datetime64(times[idx]),
                    float(values[idx]),
                )
            )

    return extrema


def _annotate_timestamp(
    ax: Axes,
    *,
    time: np.datetime64,
    value: float,
    text: str,
    color: ColorType,
    index: int,
) -> None:
    """Draw a marker and alternate annotations above and below the curve."""

    ax.scatter(
        time,
        value,
        s=28,
        color=color,
        zorder=5,
    )

    above = index % 2 == 0

    ax.annotate(
        text,
        xy=(float(date2num(time)), value),
        xytext=(6, 12 if above else -12),
        textcoords="offset points",
        ha="left",
        va="bottom" if above else "top",
        fontsize=8,
        color=color,
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": color,
            "alpha": 0.8,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "alpha": 0.6,
            "linewidth": 0.8,
        },
        zorder=6,
    )


def _annotate_extrema(
    ax: Axes,
    series: xr.DataArray,
    *,
    time_dim: str,
    time_range: tuple[str, str],
    model: str,
    metric: str,
    lead_value: object | None,
    color: ColorType,
    periods: Sequence[Literal["train", "val", "test", "full"]] | None,
    n_min: int,
    n_max: int,
    min_ranks: Sequence[int] | None,
    max_ranks: Sequence[int] | None,
    annotate: bool,
    print_extrema: bool,
    train_start: str | None,
    train_end: str | None,
    val_end: str | None,
    test_end: str | None,
) -> int:
    annotation_index = 0

    if not periods:
        return annotation_index

    for period in periods:
        mask = _extrema_period_mask(
            series[time_dim].values,
            period,
            time_range=time_range,
            train_start=train_start,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )

        extrema = _find_extrema(
            series,
            time_dim=time_dim,
            period_mask=mask,
            n_min=n_min,
            n_max=n_max,
        )

        if print_extrema:
            print(
                f"  {model:>16s} | {metric} | "
                f"lead={lead_value} | period={period}"
            )

        for kind, rank, time, value in extrema:
            time_str = np.datetime_as_string(time, unit="h")

            if print_extrema:
                print(f"    {kind} {rank}: {value:.6g} @ {time_str}")

            if not annotate:
                continue

            if kind == "min" and min_ranks is not None and rank not in min_ranks:
                continue

            if kind == "max" and max_ranks is not None and rank not in max_ranks:
                continue

            _annotate_timestamp(
                ax,
                time=time,
                value=value,
                text=f"{period} {kind}{rank}\n{time_str}\n{value:.4g}",
                color=color,
                index=annotation_index,
            )

            annotation_index += 1

    return annotation_index


def _annotate_selected_times(
    ax: Axes,
    series: xr.DataArray,
    *,
    time_dim: str,
    annotate_times: Sequence[str] | None,
    color: ColorType,
    annotation_index: int,
) -> None:
    if not annotate_times:
        return

    times = np.asarray(series[time_dim].values, dtype="datetime64[ns]")
    values = np.asarray(series.values, dtype=float)

    requested_times = pd.to_datetime(
            list(annotate_times)
        ).to_numpy(
            dtype="datetime64[ns]",
        )

    for requested_time in requested_times:
        indices = np.flatnonzero(times == requested_time)

        if not indices.size:
            continue

        value = float(values[indices[0]])

        if not np.isfinite(value):
            continue

        time_str = np.datetime_as_string(requested_time, unit="h")

        _annotate_timestamp(
            ax,
            time=requested_time,
            value=value,
            text=f"{time_str}\n{value:.4g}",
            color=color,
            index=annotation_index,
        )

        annotation_index += 1


# ==========================================================
# Shared figure and axis helpers
# ==========================================================


def _get_metric_labels(
    metric: str,
    *,
    plot_unit: str,
    improvement_unit: ImprovementRepresentation | None,
) -> tuple[str, str]:
    metric_name = METRIC_NAMES.get(metric, metric)

    if improvement_unit == "%":
        title_metric = f"{metric_name} improvement"
        ylabel = f"{title_metric} [%]"

    elif improvement_unit == "Δ":
        title_metric = f"{metric_name} improvement difference"
        ylabel = f"{title_metric} [{plot_unit}]" if plot_unit else title_metric

    elif improvement_unit == "normalized":
        title_metric = f"{metric_name} normalized improvement"
        ylabel = title_metric

    elif improvement_unit == "improved_percentage":
        title_metric = f"{metric_name} improved samples"
        ylabel = "Improved samples [%]"

    else:
        metric_unit = METRIC_UNITS.get(metric, "")
        metric_unit = metric_unit.format(unit=plot_unit) if metric_unit else ""

        title_metric = metric_name
        ylabel = f"{metric_name} [{metric_unit}]" if metric_unit else metric_name

    return title_metric, ylabel


def _get_metric_title(
    sample_da: xr.DataArray,
    *,
    var: str,
    variable_name_type: Literal["short", "long"],
    title_metric: str,
    time_range: tuple[str, str],
    title_strftime: str,
    title_suffix: str,
    lead_value: object | None,
    leadtime_dim: str,
) -> str:
    start_time = datetime.strptime(time_range[0], "%Y-%m-%d").strftime(title_strftime)
    end_time = datetime.strptime(time_range[1], "%Y-%m-%d").strftime(title_strftime)

    lead_label_str = ""

    if lead_value is not None:
        lead_label_str = f" · leadtime={lead_label(sample_da, lead_value, leadtime_dim)}"

    return (
        f"{get_variable_name(var, variable_name_type)} · "
        f"{title_metric} · {start_time}-{end_time}"
        f"{lead_label_str}{title_suffix}"
    )


def _add_reference_lines(
    ax: Axes,
    *,
    train_end: str | None,
    val_end: str | None,
    train_color: ColorType,
    val_color: ColorType,
    val_label: str,
    linestyle: str,
    linewidth: float,
    alpha: float = 1.0,
    time_range: tuple[str, str] | None = None,
) -> None:
    for value, color, label in (
        (train_end, train_color, "Train end"),
        (val_end, val_color, val_label),
    ):
        if value is None:
            continue

        time = np.datetime64(value)

        if time_range is not None:
            plot_start = np.datetime64(time_range[0])
            plot_end = np.datetime64(time_range[1])

            if not plot_start <= time <= plot_end:
                continue

            ax.axvline(
                float(date2num(time)),
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha,
                label=label,
            )


def _add_secondary_ticks(
    ax: Axes,
    *,
    values: Sequence[float],
    labels: Sequence[str],
    colors: Sequence[ColorType | None],
    tick_size: float | None,
    tick_length: float | None = None,
) -> None:
    """Display colored mean or offset ticks on a secondary y-axis."""

    ax_secondary = ax.twinx()
    ax_secondary.set_ylim(ax.get_ylim())
    ax_secondary.set_yticks(values)
    ax_secondary.set_yticklabels(labels)

    for tick_label, color in zip(ax_secondary.get_yticklabels(), colors, strict=True):
        if color is not None:
            tick_label.set_color(color)

    ax_secondary.tick_params(
        axis="y",
        labelsize=tick_size,
    )

    if tick_length is not None:
        ax_secondary.tick_params(axis="y", length=tick_length)


def _format_timeseries_axes(
    ax: Axes,
    *,
    title: str | None,
    xlabel: str,
    ylabel: str,
    plot_labels: bool,
    title_size: float | None,
    label_size: float | None,
    tick_size: float | None,
    ylim: tuple[float, float] | None = None,
) -> None:
    if title is not None:
        ax.set_title(title, fontsize=title_size)

    if plot_labels:
        ax.set_xlabel(xlabel, fontsize=label_size)
        ax.set_ylabel(ylabel, fontsize=label_size)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.tick_params(axis="both", labelsize=tick_size)


def _save_timeseries(
    fig: Figure,
    *,
    out_file: Path,
    dpi: int,
) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(
        out_file,
        dpi=dpi,
        bbox_inches="tight",
    )


# ==========================================================
# Metric time series
# ==========================================================


def plot_metric_timeseries(
    das: xr.DataArray | xr.Dataset | Sequence[xr.DataArray | xr.Dataset],
    *,
    var: str,
    metric: str,
    models: str | Sequence[str],
    labels: str | Sequence[str] | None = None,

    out_file: Path,

    time_range: tuple[str, str],
    lead_value: object | None = None,
    leadtime_dim: str = "leadtime",
    time_dim: str | None = None,

    das_member: (
        xr.DataArray | xr.Dataset
        | Sequence[xr.DataArray | xr.Dataset | None]
        | None
    ) = None,
    realization_dim: str = "realization",
    physical_spread: Literal["std", "minmax"] | None = None,
    plot_single_members: bool = False,

    neural_spread: Literal["std", "minmax"] | None = None,
    neural_spread_alpha: float = 0.18,
    plot_neural_members: bool = False,

    train_start: str | None = None,
    train_end: str | None = None,
    val_end: str | None = None,
    test_end: str | None = None,

    # Extrema
    extrema_periods: Sequence[Literal["train", "val", "test", "full"]] | None = None,
    extrema_n_min: int = 0,
    extrema_n_max: int = 0,
    extrema_min_ranks: Sequence[int] | None = None,
    extrema_max_ranks: Sequence[int] | None = None,
    extrema_annotate: bool = True,
    extrema_print: bool = False,
    annotate_times: tuple[str, ...] | None = None,

    # Linestyles
    timeseries_linewidth: float = 1.4,
    timeseries_mean_linewidth: float = 1.5,
    timeseries_mean_linestyle: str = "--",

    physical_member_alpha: float = 0.25,
    physical_member_linewidth: float = 0.6,
    physical_member_linestyle: str = "-",

    neural_member_alpha: float = 0.35,
    neural_member_linewidth: float = 0.7,
    neural_member_linestyle: str = "-",

    # Labels and titles
    ylim: tuple[float, float] | None = None,
    plot_title: bool = True,
    plot_labels: bool = True,
    variable_name_type: Literal["short", "long"] = "long",
    x_label: str | None = None,
    title_suffix: str = "",
    plot_legend: bool = True,
    title_strftime: str = "%Y",

    improvement_unit: ImprovementRepresentation | None = None,
    var_plot_config: dict | None = None,
    force_scale: float | None = None,

    model_colors: Mapping[str, ColorType] | None = None,
    model_linestyles: Mapping[str, str] | None = None,
    timeseries_mean_line: bool = False,
    timeseries_zero_line: bool = False,
    timeseries_zero_line_color: ColorType = "red",
    timeseries_improved_percentage: float | None = None,

    figsize: tuple[float, float] = (12.0, 6.0),
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 200,
) -> None:
    """Plot one or more metric time series and their optional ensemble spreads."""

    # ----------------------------------------------------------
    # Inputs and time dimension
    # ----------------------------------------------------------

    model_list, label_list, plot_das, plot_das_member = _prepare_metric_inputs(
        das,
        var=var,
        models=models,
        labels=labels,
        das_member=das_member,
    )

    sample_da = next((da for da in plot_das if da is not None), None)

    if sample_da is None:
        raise ValueError("No timeseries DataArray is available to plot.")

    if time_dim is None:
        time_dim = sample_da.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError("Could not determine time dimension.")

    # ----------------------------------------------------------
    # Improvement representation and plotting units
    # ----------------------------------------------------------

    improvement_unit, plot_unit, scale = _resolve_metric_units(
        sample_da,
        models=model_list,
        var=var,
        metric=metric,
        improvement_unit=improvement_unit,
        var_plot_config=var_plot_config or {},
        force_scale=force_scale,
    )

    fig, ax = plt.subplots(figsize=figsize)

    mean_values: list[float] = []
    mean_colors: list[ColorType] = []

    try:
        # ----------------------------------------------------------
        # Models
        # ----------------------------------------------------------

        for model, label, da, da_member in zip(
            model_list,
            label_list,
            plot_das,
            plot_das_member,
            strict=True,
        ):
            if da is None:
                continue

            series = _select_leadtime(
                da,
                leadtime_dim=leadtime_dim,
                lead_value=lead_value,
            )

            series, neural_members, neural_lower, neural_upper = _prepare_neural_series(
                series,
                time_dim=time_dim,
                spread=neural_spread,
                plot_members=plot_neural_members,
                scale=scale,
            )

            color: ColorType | None = MODEL_COLORS.get(model)

            if model_colors is not None and model in model_colors:
                color = model_colors[model]

            linestyle = model_linestyles.get(model, "-") if model_linestyles else "-"

            x = series[time_dim].values
            legend_label = label

            if timeseries_improved_percentage is not None:
                legend_label = f"{label} ({timeseries_improved_percentage:.1f}% improved)"

            # Draw the central metric curve first to resolve its automatic color.
            line, = ax.plot(
                x,
                series.values,
                linewidth=timeseries_linewidth,
                linestyle=linestyle,
                label=legend_label,
                color=color,
            )

            color = line.get_color()

            # ------------------------------------------------------
            # Neural ensemble
            # ------------------------------------------------------

            _draw_neural_ensemble(
                ax,
                x,
                members=neural_members,
                lower=neural_lower,
                upper=neural_upper,
                color=color,
                member_alpha=neural_member_alpha,
                member_linewidth=neural_member_linewidth,
                member_linestyle=neural_member_linestyle,
                spread_alpha=neural_spread_alpha,
            )

            # ------------------------------------------------------
            # Mean line
            # ------------------------------------------------------

            if timeseries_mean_line:
                plot_values = series.sel({time_dim: slice(*time_range)}).values
                finite_values = plot_values[np.isfinite(plot_values)]

                if finite_values.size:
                    mean_value = float(finite_values.mean())

                    mean_values.append(mean_value)
                    mean_colors.append(color)

                    ax.axhline(
                        mean_value,
                        linewidth=timeseries_mean_linewidth,
                        linestyle=timeseries_mean_linestyle,
                        color=color,
                        alpha=0.8,
                    )

            # ------------------------------------------------------
            # Extrema and selected timestamps
            # ------------------------------------------------------

            annotation_index = _annotate_extrema(
                ax,
                series,
                time_dim=time_dim,
                time_range=time_range,
                model=model,
                metric=metric,
                lead_value=lead_value,
                color=color,
                periods=extrema_periods,
                n_min=extrema_n_min,
                n_max=extrema_n_max,
                min_ranks=extrema_min_ranks,
                max_ranks=extrema_max_ranks,
                annotate=extrema_annotate,
                print_extrema=extrema_print,
                train_start=train_start,
                train_end=train_end,
                val_end=val_end,
                test_end=test_end,
            )

            _annotate_selected_times(
                ax,
                series,
                time_dim=time_dim,
                annotate_times=annotate_times,
                color=color,
                annotation_index=annotation_index,
            )

            # ------------------------------------------------------
            # Physical ensemble
            # ------------------------------------------------------

            if da_member is not None and (plot_single_members or physical_spread is not None):
                da_member = _select_leadtime(
                    da_member,
                    leadtime_dim=leadtime_dim,
                    lead_value=lead_value,
                )

                _draw_physical_ensemble(
                    ax,
                    da_member,
                    time_dim=time_dim,
                    realization_dim=realization_dim,
                    color=color,
                    plot_members=plot_single_members,
                    spread=physical_spread,
                    member_alpha=physical_member_alpha,
                    member_linewidth=physical_member_linewidth,
                    member_linestyle=physical_member_linestyle,
                    scale=scale,
                    reference=series,
                )

        # ----------------------------------------------------------
        # Labels and title
        # ----------------------------------------------------------

        title_metric, ylabel = _get_metric_labels(
            metric,
            plot_unit=plot_unit,
            improvement_unit=improvement_unit,
        )

        title = None

        if plot_title:
            title = _get_metric_title(
                sample_da,
                var=var,
                variable_name_type=variable_name_type,
                title_metric=title_metric,
                time_range=time_range,
                title_strftime=title_strftime,
                title_suffix=title_suffix,
                lead_value=lead_value,
                leadtime_dim=leadtime_dim,
            )

        _format_timeseries_axes(
            ax,
            title=title,
            xlabel="Time" if x_label is None else str(x_label),
            ylabel=ylabel,
            plot_labels=plot_labels,
            title_size=title_size,
            label_size=label_size,
            tick_size=tick_size,
            ylim=ylim,
        )

        # ----------------------------------------------------------
        # Reference lines and mean-value axis
        # ----------------------------------------------------------

        if timeseries_zero_line:
            ax.axhline(
                0.0,
                linewidth=1.0,
                linestyle="--",
                color=timeseries_zero_line_color,
                alpha=0.8,
            )

        _add_reference_lines(
            ax,
            train_end=train_end,
            val_end=val_end,
            train_color="black",
            val_color="black",
            val_label="Validation end",
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
            time_range=time_range,
        )

        if timeseries_mean_line and mean_values:
            _add_secondary_ticks(
                ax,
                values=mean_values,
                labels=[f"{value:.4g}" for value in mean_values],
                colors=mean_colors,
                tick_size=tick_size,
                tick_length=0,
            )

        ax.grid(True, alpha=0.3)

        if plot_legend:
            ax.legend()

        _save_timeseries(fig, out_file=out_file, dpi=dpi)

    finally:
        plt.close(fig)


# ==========================================================
# Field time series
# ==========================================================


def plot_field_timeseries(
    *,
    series: Mapping[str, xr.DataArray | None],
    member_series: Mapping[str, xr.DataArray | None] | None,
    var: str,
    title: str | None = None,

    out_file: Path,

    time_dim: str = "time",
    spatial_dims: tuple[str, str] = ("latitude", "longitude"),

    series_linestyle: str = "--",
    series_linewidth: float = 1.4,

    series_offsets: Mapping[str, float] | None = None,
    offset_linewidth: float = 1.0,
    offset_linestyle: str = "--",
    offset_alpha: float = 0.35,

    realization_dim: str = "realization",
    physical_spread: Literal["std", "minmax"] | None = None,
    plot_single_members: bool = True,
    member_linestyle: str = "-",
    member_linewidth: float = 0.5,
    member_alpha: float = 0.2,

    neural_spread: Literal["std", "minmax"] | None = None,
    neural_spread_alpha: float = 0.18,
    plot_neural_members: bool = False,
    neural_member_linestyle: str = "-",
    neural_member_linewidth: float = 0.7,
    neural_member_alpha: float = 0.35,

    val_end: str | None = None,
    train_end: str | None = None,
    reference_linestyle: str = "--",
    reference_linewidth: float = 1.3,

    plot_title: bool = True,
    plot_labels: bool = True,
    variable_name_type: Literal["short", "long"] = "long",
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    figsize: tuple[float, float] = (16, 8),
    dpi: int = 200,
) -> None:
    """Plot spatially reduced fields and their optional ensemble spreads."""

    # ----------------------------------------------------------
    # Field preparation and alignment
    # ----------------------------------------------------------

    reduced, reduced_members, plot_unit = _prepare_field_inputs(
        series,
        member_series,
        var=var,
        realization_dim=realization_dim,
        spatial_dims=spatial_dims,
    )

    if not reduced and not reduced_members:
        return

    variable_name = get_variable_name(var, variable_name_type)
    ylabel = f"{variable_name} ({plot_unit})" if plot_unit else variable_name

    plot_names = list(dict.fromkeys([*reduced, *reduced_members]))

    fig, ax = plt.subplots(figsize=figsize)

    try:
        # ----------------------------------------------------------
        # Offset reference lines
        # ----------------------------------------------------------

        if series_offsets:
            for name, offset in series_offsets.items():
                ax.axhline(
                    offset,
                    color=SERIES_COLORS.get(name),
                    linewidth=offset_linewidth,
                    alpha=offset_alpha,
                    linestyle=offset_linestyle,
                    zorder=0,
                )

        # ----------------------------------------------------------
        # Fields
        # ----------------------------------------------------------

        for name in plot_names:
            color: ColorType | None = SERIES_COLORS.get(name)
            offset = series_offsets.get(name, 0.0) if series_offsets else 0.0

            da = reduced.get(name)
            member_da = reduced_members.get(name)

            # Neural ensemble is drawn before the central field curve.
            if da is not None:
                da, neural_members, neural_lower, neural_upper = _prepare_neural_series(
                    da,
                    time_dim=time_dim,
                    spread=neural_spread,
                    plot_members=plot_neural_members,
                )

                _draw_neural_ensemble(
                    ax,
                    da[time_dim].values,
                    members=neural_members,
                    lower=neural_lower,
                    upper=neural_upper,
                    color=color,
                    member_alpha=neural_member_alpha,
                    member_linewidth=neural_member_linewidth,
                    member_linestyle=neural_member_linestyle,
                    spread_alpha=neural_spread_alpha,
                    offset=offset,
                    spread_zorder=1,
                )

            # Physical ensemble can also be plotted without a central field.
            _draw_physical_ensemble(
                ax,
                member_da,
                time_dim=time_dim,
                realization_dim=realization_dim,
                color=color,
                plot_members=plot_single_members,
                spread=physical_spread,
                member_alpha=member_alpha,
                member_linewidth=member_linewidth,
                member_linestyle=member_linestyle,
                offset=offset,
                reference=da,
            )

            if da is not None:
                ax.plot(
                    da[time_dim].values,
                    da.values + offset,
                    linewidth=series_linewidth,
                    linestyle=series_linestyle,
                    color=color,
                    label=name,
                )

        # ----------------------------------------------------------
        # Reference lines, labels and axes
        # ----------------------------------------------------------

        _add_reference_lines(
            ax,
            train_end=train_end,
            val_end=val_end,
            train_color="red",
            val_color="blue",
            val_label="Val end",
            linestyle=reference_linestyle,
            linewidth=reference_linewidth,
        )

        _format_timeseries_axes(
            ax,
            title=title if plot_title else None,
            xlabel=time_dim,
            ylabel=ylabel,
            plot_labels=plot_labels,
            title_size=title_size,
            label_size=label_size,
            tick_size=tick_size,
        )

        ax.grid(True, alpha=0.3)
        ax.legend()

        # ----------------------------------------------------------
        # Offset axis
        # ----------------------------------------------------------

        if series_offsets:
            tick_names = [name for name in plot_names if name in series_offsets]

            _add_secondary_ticks(
                ax,
                values=[series_offsets[name] for name in tick_names],
                labels=["0" for _ in tick_names],
                colors=[SERIES_COLORS.get(name) for name in tick_names],
                tick_size=tick_size,
            )

        _save_timeseries(fig, out_file=out_file, dpi=dpi)

        print(f"Saved timeseries: {out_file}")

    finally:
        plt.close(fig)

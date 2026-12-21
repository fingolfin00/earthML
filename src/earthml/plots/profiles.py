from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from matplotlib.axes import Axes
from matplotlib.patches import Patch
from matplotlib.typing import ColorType

from .defaults import (
    METRIC_NAMES,
    METRIC_UNITS,
    MODEL_COLORS,
)
from .definitions import ImprovementRepresentation
from .utils import (
    convert_to_da_list,
    get_improvement_unit_from_model,
    get_plot_metric_unit_and_scale,
    get_variable_name,
    lighten,
    smart_tick_formatter,
)

# ==========================================================
# Profile preparation
# ==========================================================

def _prepare_profile_inputs(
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
    """Resolve model labels and align the profile and member array lists."""

    model_list = (
        [models]
        if isinstance(models, str)
        else list(models)
    )

    label_list = (
        model_list
        if labels is None
        else (
            [labels]
            if isinstance(labels, str)
            else list(labels)
        )
    )

    if len(label_list) != len(model_list):
        raise ValueError(
            "Select the same number of labels and models. "
            f"Got {len(label_list)} labels and "
            f"{len(model_list)} models."
        )

    plot_das = convert_to_da_list(
        das,
        var,
    )

    if len(model_list) != len(plot_das):
        raise ValueError(
            "Select the same number of models and profile DataArrays. "
            f"Got {len(model_list)} models and "
            f"{len(plot_das)} DataArrays."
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
                "Select the same number of profile and member DataArrays. "
                f"Got {len(plot_das)} profiles and "
                f"{len(plot_das_member)} member arrays."
            )

    return model_list, label_list, plot_das, plot_das_member


def _prepare_profile_bands(
    plot_das: Sequence[xr.DataArray | None],
    *,
    var: str,
    metric: str,
    profile_band_bounds: dict[str, tuple[float, float]] | None,
    profile_band_lower: (
        xr.DataArray | xr.Dataset
        | Sequence[xr.DataArray | xr.Dataset | None]
        | None
    ),
    profile_band_upper: (
        xr.DataArray | xr.Dataset
        | Sequence[xr.DataArray | xr.Dataset | None]
        | None
    ),
) -> tuple[list[xr.DataArray | None], list[xr.DataArray | None]]:
    """Resolve explicit or metric-dependent profile bands."""

    plot_bands_lower: list[xr.DataArray | None] = (
        [None] * len(plot_das)
        if profile_band_lower is None
        else convert_to_da_list(
            profile_band_lower,
            var,
        )
    )

    plot_bands_upper: list[xr.DataArray | None] = (
        [None] * len(plot_das)
        if profile_band_upper is None
        else convert_to_da_list(
            profile_band_upper,
            var,
        )
    )

    if (
        len(plot_bands_lower) != len(plot_das)
        or len(plot_bands_upper) != len(plot_das)
    ):
        raise ValueError("Profile bands must match the number of models")

    if any(
        (lower is None) != (upper is None)
        for lower, upper in zip(
            plot_bands_lower,
            plot_bands_upper,
            strict=True,
        )
    ):
        raise ValueError("Each profile band requires both lower and upper bounds")

    if profile_band_bounds is not None:
        bounds = profile_band_bounds.get(metric)

        if bounds is not None:
            if profile_band_lower is not None or profile_band_upper is not None:
                raise ValueError(
                    "Cannot combine profile_band_bounds with "
                    "explicit profile_band_lower/upper"
                )

            lower_offset, upper_offset = bounds

            if lower_offset > upper_offset:
                raise ValueError("Profile band lower offset exceeds upper offset")

            plot_bands_lower = [
                None if da is None else da + lower_offset
                for da in plot_das
            ]

            plot_bands_upper = [
                None if da is None else da + upper_offset
                for da in plot_das
            ]

    return plot_bands_lower, plot_bands_upper


def _resolve_profile_units(
    plot_das: Sequence[xr.DataArray | None],
    *,
    model_list: Sequence[str],
    var: str,
    metric: str,
    improvement_unit: ImprovementRepresentation | None,
    var_plot_config: dict,
    force_scale: float | None,
) -> tuple[ImprovementRepresentation | None, xr.DataArray, str, float]:
    """Resolve the common improvement representation and plotting scale."""

    if improvement_unit is None:

        inferred_units: set[ImprovementRepresentation] = {
            unit
            for model in model_list
            if (unit := get_improvement_unit_from_model(model)) is not None
        }

        if len(inferred_units) > 1:
            raise ValueError(
                "All curves in one profile must use the same "
                "improvement representation, got "
                f"{sorted(inferred_units)!r}."
            )

        if inferred_units:
            improvement_unit = next(iter(inferred_units))

    sample_da = next(
        (
            da
            for da in plot_das
            if da is not None
        ),
        None,
    )

    if sample_da is None:
        raise ValueError(
            "No profile DataArray is available to plot."
        )

    if improvement_unit in {
        "%",
        "normalized",
        "improved_percentage",
    }:
        plot_unit = (
            "%"
            if improvement_unit in {"%", "improved_percentage"}
            else ""
        )
        scale = 1.0

    else:
        plot_unit, scale = (
            get_plot_metric_unit_and_scale(
                sample_da,
                var=var,
                metric=metric,
                var_plot_config=var_plot_config,
            )
        )

    if force_scale is not None:
        scale = float(force_scale)

    return improvement_unit, sample_da, plot_unit, scale


def _get_profile_x(
    profile: xr.DataArray,
    profile_dim: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return plottable x values and optional categorical labels."""

    values = np.asarray(
        profile[profile_dim].values
    )

    if values.dtype.kind in {"U", "S", "O"}:
        return (
            np.arange(values.size),
            values,
        )

    return values, None


def _get_selection_color(
    base_color: ColorType | None,
    *,
    index: int,
    n_select: int,
    select_colors: Literal["shades", "colors"],
    color_cycle: Sequence[str],
) -> ColorType | None:
    """Encode multiple selection values with shades or independent colors."""

    if n_select <= 1:
        return base_color

    if select_colors == "shades":
        if base_color is None:
            return None

        shade_amount = (
            0.65
            * (n_select - 1 - index)
            / max(1, n_select - 1)
        )

        return lighten(
            base_color,
            shade_amount,
        )

    if select_colors == "colors":
        return color_cycle[index % len(color_cycle)]

    raise ValueError(
        f"Unsupported select_colors={select_colors!r}. "
        "Choose 'shades' or 'colors'."
    )

# ==========================================================
# Ensemble and profile rendering
# ==========================================================

def _prepare_neural_profile(
    profile: xr.DataArray,
    *,
    profile_dim: str,
    plot_neural_members: bool,
    neural_spread: Literal["std", "minmax"] | None,
    scale: float,
) -> tuple[
    xr.DataArray,
    xr.DataArray | None,
    xr.DataArray | None,
    xr.DataArray | None,
]:
    """Prepare the central curve and optional neural members and spread."""

    neural_lower = neural_upper = None
    neural_members = None

    if "neural_member" in profile.dims:
        if plot_neural_members:
            neural_members = profile

        if neural_spread not in {None, "std", "minmax"}:
            raise ValueError(
                f"Unsupported neural_spread={neural_spread!r}"
            )

        neural_mean = profile.mean(
            "neural_member",
            skipna=True,
        )

        if neural_spread == "std":
            neural_std = profile.std(
                "neural_member",
                skipna=True,
            )

            neural_lower = neural_mean - neural_std
            neural_upper = neural_mean + neural_std

        elif neural_spread == "minmax":
            neural_lower = profile.min(
                "neural_member",
                skipna=True,
            )

            neural_upper = profile.max(
                "neural_member",
                skipna=True,
            )

        profile = neural_mean

    elif (
        neural_spread is not None
        and {"neural_band_lower", "neural_band_upper"} <= set(profile.coords)
    ):
        neural_lower = profile.coords["neural_band_lower"]
        neural_upper = profile.coords["neural_band_upper"]

    extra_dims = [
        dim
        for dim in profile.dims
        if dim != profile_dim
    ]

    if extra_dims:
        raise ValueError(
            "Unexpected dimensions remain "
            "before plotting profile: "
            f"{extra_dims}. Expected only "
            f"{profile_dim!r}, "
            f"got {profile.dims}."
        )

    with ProgressBar():
        profile = (
            profile
            .reset_coords(
                drop=True
            )
            .compute()
            / scale
        )

    return profile, neural_members, neural_lower, neural_upper


def _draw_neural_ensemble(
    ax: Axes,
    profile: xr.DataArray,
    x: np.ndarray,
    *,
    neural_members: xr.DataArray | None,
    neural_lower: xr.DataArray | None,
    neural_upper: xr.DataArray | None,
    profile_dim: str,
    model: str,
    metric: str,
    scale: float,
    color: ColorType | None,
    neural_member_alpha: float,
    neural_member_linewidth: float,
    neural_member_linestyle: str,
    neural_spread_alpha: float,
) -> None:
    """Draw neural member curves and neural ensemble spread."""

    # Neural members
    if neural_members is not None:
        with ProgressBar():
            neural_members = (
                neural_members.reset_coords(drop=True) / scale
            ).compute()

        for j in range(neural_members.sizes["neural_member"]):
            member_profile = neural_members.isel(neural_member=j)

            ax.plot(
                x,
                member_profile.values,
                color=color,
                alpha=neural_member_alpha,
                linewidth=neural_member_linewidth,
                linestyle=neural_member_linestyle,
                zorder=2,
            )

    # Neural spread
    if neural_lower is not None and neural_upper is not None:
        with ProgressBar():
            neural_lower = (
                neural_lower.reset_coords(drop=True) / scale
            ).compute()

            neural_upper = (
                neural_upper.reset_coords(drop=True) / scale
            ).compute()

        if (
            neural_lower.dims != (profile_dim,)
            or neural_upper.dims != (profile_dim,)
        ):
            raise ValueError(
                f"Invalid neural spread for model={model!r}, "
                f"metric={metric!r}, profile_dim={profile_dim!r}.\n"
                f"Profile: dims={profile.dims}, shape={profile.shape}\n"
                f"Lower: dims={neural_lower.dims}, shape={neural_lower.shape}\n"
                f"Upper: dims={neural_upper.dims}, shape={neural_upper.shape}"
            )

        if profile_dim == "experiment":
            center = profile.values
            ax.errorbar(
                x,
                center,
                yerr=np.stack([
                    np.maximum(0, center - neural_lower.values),
                    np.maximum(0, neural_upper.values - center),
                ]),
                fmt="none",
                ecolor=color,
                alpha=max(neural_spread_alpha, 0.5),
                capsize=3,
                zorder=2,
            )
        else:
            ax.fill_between(
                x,
                neural_lower.values,
                neural_upper.values,
                color=color,
                alpha=neural_spread_alpha,
                linewidth=0,
                zorder=1,
            )


def _draw_profile_band(
    ax: Axes,
    profile: xr.DataArray,
    x: np.ndarray,
    *,
    band_lower: xr.DataArray | None,
    band_upper: xr.DataArray | None,
    profile_dim: str,
    select_dim: str | None,
    value: str | float,
    scale: float,
    color: ColorType | None,
    profile_band_alpha: float,
) -> None:
    """Draw an aligned custom lower and upper profile band."""

    if band_lower is not None and band_upper is not None:
        lower = band_lower
        upper = band_upper

        if select_dim is not None:
            lower = lower.sel({select_dim: value})
            upper = upper.sel({select_dim: value})

        lower, upper = xr.align(
            lower,
            upper,
            join="exact",
        )

        lower = lower.sel({profile_dim: profile[profile_dim]})
        upper = upper.sel({profile_dim: profile[profile_dim]})

        if (
            lower.dims != (profile_dim,)
            or upper.dims != (profile_dim,)
        ):
            raise ValueError(
                "Profile band bounds must contain only "
                f"{profile_dim!r} after selection."
            )

        with ProgressBar():
            lower = (
                lower.reset_coords(drop=True) / scale
            ).compute()

            upper = (
                upper.reset_coords(drop=True) / scale
            ).compute()

        if np.any(lower.values > upper.values):
            raise ValueError(
                "Profile band lower bound exceeds upper bound."
            )

        ax.fill_between(
            x,
            lower.values,
            upper.values,
            color=color,
            alpha=profile_band_alpha,
            linewidth=0,
            zorder=1,
        )


def _draw_physical_profiles(
    ax: Axes,
    da_member: xr.DataArray | None,
    *,
    profile_dim: str,
    realization_dim: str,
    select_dim: str | None,
    select_values: Sequence[str | int | float],
    n_select: int,
    select_colors: Literal["shades", "colors"],
    color_cycle: Sequence[str],
    base_color: ColorType | None,
    scale: float,
    plot_single_members: bool,
    physical_spread: Literal["std", "minmax"] | None,
    physical_member_linewidth: float,
    physical_member_linestyle: str,
    physical_member_alpha: float,
) -> None:
    """Draw physical realization curves and their spread."""

    if not plot_single_members and physical_spread is None:
        return

    if (
        da_member is None
        or realization_dim
        not in da_member.dims
    ):
        return

    for i, value in enumerate(
        select_values
    ):
        member_profile = da_member

        if select_dim is not None:
            if (
                select_dim
                not in member_profile.dims
            ):
                raise ValueError(
                    f"Selection dimension "
                    f"{select_dim!r} not found "
                    f"in member profile dimensions "
                    f"{member_profile.dims}."
                )

            member_profile = member_profile.sel(
                {select_dim: value}
            )

        if (
            profile_dim
            not in member_profile.dims
        ):
            raise ValueError(
                f"Profile dimension "
                f"{profile_dim!r} not found "
                f"in member profile dimensions "
                f"{member_profile.dims}."
            )

        extra_dims = [
            dim
            for dim in member_profile.dims
            if dim not in {
                profile_dim,
                realization_dim,
            }
        ]

        if extra_dims:
            raise ValueError(
                "Unexpected dimensions remain "
                "before plotting member profile: "
                f"{extra_dims}. Expected only "
                f"{profile_dim!r} and "
                f"{realization_dim!r}, "
                f"got {member_profile.dims}."
            )

        with ProgressBar():
            member_profile = (
                member_profile
                .reset_coords(
                    drop=True
                )
                .compute()
                / scale
            )

        x, _ = _get_profile_x(
            member_profile,
            profile_dim,
        )

        color = _get_selection_color(
            base_color,
            index=i,
            n_select=n_select,
            select_colors=select_colors,
            color_cycle=color_cycle,
        )

        if plot_single_members:
            for j in range(
                member_profile.sizes[
                    realization_dim
                ]
            ):
                ax.plot(
                    x,
                    member_profile.isel(
                        {realization_dim: j}
                    ).values,
                    linewidth=physical_member_linewidth,
                    linestyle=physical_member_linestyle,
                    alpha=physical_member_alpha,
                    color=color,
                )

        member_mean = member_profile.mean(
            realization_dim,
            skipna=True,
        )

        if physical_spread is not None:
            if physical_spread == "std":
                member_spread = (
                    member_profile.std(
                        realization_dim,
                        skipna=True,
                    )
                )

                lower = member_mean - member_spread
                upper = member_mean + member_spread

            elif physical_spread == "minmax":
                lower = (
                    member_profile.min(
                        realization_dim,
                        skipna=True,
                    )
                )

                upper = (
                    member_profile.max(
                        realization_dim,
                        skipna=True,
                    )
                )

            else:
                raise ValueError(
                    f"Unsupported physical_spread="
                    f"{physical_spread!r}. "
                    "Choose 'std' or 'minmax'."
                )

            ax.fill_between(
                x,
                lower.values,
                upper.values,
                alpha=0.18,
                color=color,
            )

# ==========================================================
# Labels, axes and legends
# ==========================================================

def _get_profile_labels(
    metric: str,
    *,
    metric_agg_mode: str | None,
    improvement_unit: ImprovementRepresentation | None,
    plot_unit: str,
) -> tuple[str, str, str]:
    """Resolve the metric name, title and y-axis label."""

    metric_name = METRIC_NAMES.get(
        metric,
        metric,
    )

    metric_agg_prefix = None

    if metric_agg_mode is not None:
        metric_agg_prefix = {
            "timeseries_avg": "Average spatial",
            "spatial_avg": "Average temporal",
            "global": "Global",
        }.get(metric_agg_mode)

    if improvement_unit == "improved_percentage":
        title_metric = f"{metric_name} improved samples"
        ylabel = "Improved samples [%]"

    elif improvement_unit == "%":
        title_metric = f"Δ {metric_name} [%]"

        ylabel = (
            f"{metric_name} improvement [%]"
        )

    elif improvement_unit == "Δ":
        title_metric = f"Δ {metric_name}"

        ylabel = (
            f"{metric_name} "
            f"improvement difference "
            f"[{plot_unit}]"
            if plot_unit
            else (
                f"{metric_name} "
                "improvement difference"
            )
        )

    elif improvement_unit == "normalized":
        title_metric = f"Δ {metric_name} [norm.]"

        ylabel = title_metric

    else:
        metric_unit = METRIC_UNITS.get(
            metric,
            "",
        )

        metric_unit = (
            metric_unit.format(
                unit=plot_unit
            )
            if metric_unit
            else ""
        )

        title_metric = metric_name

        ylabel = (
            f"{metric_name} "
            f"[{metric_unit}]"
            if metric_unit
            else metric_name
        )

    if metric_agg_prefix is not None:
        if title_metric.startswith("Δ "):
            title_metric = f"Δ {metric_agg_prefix} {title_metric[2:]}"
        else:
            title_metric = f"{metric_agg_prefix} {title_metric}"

    return metric_name, title_metric, ylabel


def _set_profile_title(
    ax: Axes,
    *,
    var: str,
    variable_name_type: Literal["short", "long"],
    title_metric: str,
    time_range: tuple[str, str],
    title_strftime: str,
    title_suffix: str,
    select_dim: str | None,
    select_values: Sequence[str | int | float],
    select_unit: str | None,
    title_size: float | None,
) -> None:
    """Set the profile title using its metric, period and selection."""

    start_time = datetime.strptime(
        time_range[0],
        "%Y-%m-%d",
    ).strftime(
        title_strftime
    )

    end_time = datetime.strptime(
        time_range[1],
        "%Y-%m-%d",
    ).strftime(
        title_strftime
    )

    selection_label = ""

    if (
        select_dim is not None
        and len(select_values) == 1
        and select_values[0] != "all"
    ):
        unit = (
            select_unit[:1].upper()
            if select_unit
            else ""
        )

        selection_label = (
            f" · {select_dim}="
            f"{select_values[0]}"
            f"{unit}"
        )

    ax.set_title(
        f"{get_variable_name(var, variable_name_type)} · "
        f"{title_metric} · "
        f"{start_time}-{end_time}"
        f"{selection_label}"
        f"{title_suffix}",
        fontsize=title_size,
    )


def _format_profile_xaxis(
    ax: Axes,
    sample_da: xr.DataArray,
    *,
    profile_dim: str,
    profile_label: str,
    plot_labels: bool,
    label_size: float | None,
    profile_tick_rotation: float,
) -> None:
    """Format monthly, daily, lead-time and categorical profile axes."""

    month_labels = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]

    if profile_dim.endswith("month"):

        ax.set_xticks(
            np.arange(1, 13)
        )

        ax.set_xticklabels(
            month_labels
        )

    elif profile_dim.endswith("dayofyear"):

        month_ticks = np.array(
            [
                pd.Timestamp(
                    2001,
                    month,
                    15,
                ).dayofyear
                for month in range(1, 13)
            ]
        )

        ax.set_xticks(
            month_ticks
        )

        ax.set_xticklabels(
            month_labels
        )

    elif profile_dim in {
        "leadtime",
        "leadtime_seasonal",
    }:

        leadtime_values = np.asarray(
            sample_da[profile_dim].values
        )

        ax.set_xticks(
            leadtime_values
        )

        formatter = smart_tick_formatter(leadtime_values)
        ax.set_xticklabels(
            [
                formatter(float(value), None)
                for value in leadtime_values
            ]
        )

    elif np.asarray(
        sample_da[profile_dim].values
    ).dtype.kind in {"U", "S", "O"}:

        categorical_values = np.asarray(
            sample_da[profile_dim].values
        )

        ax.set_xticks(
            np.arange(categorical_values.size)
        )

        ax.set_xticklabels(
            categorical_values,
            rotation=profile_tick_rotation,
            ha=(
                "right"
                if profile_tick_rotation
                else "center"
            ),
        )

    if plot_labels:
        ax.set_xlabel(
            profile_label,
            fontsize=label_size,
        )


def _draw_difference_profile(
    ax: Axes,
    difference_da: xr.DataArray | None,
    sample_da: xr.DataArray,
    *,
    profile_dim: str,
    select_dim: str | None,
    select_values: Sequence[str | int | float],
    scale: float,
    metric_name: str,
    ylabel: str,
    difference_color: str,
    difference_linestyle: str,
    difference_linewidth: float,
    difference_ylim: tuple[float, float] | None,
    plot_labels: bool,
    label_size: float | None,
    tick_size: float | None,
) -> Axes | None:
    """Draw an optional improvement profile on a secondary axis."""

    ax_difference = None

    if difference_da is not None:
        difference_unit = get_improvement_unit_from_model(
            str(difference_da.name)
        ) or "Δ"

        difference_scale = (
            scale if difference_unit == "Δ" else 1.0
        )

        difference_unit_label = (
            "norm." if difference_unit == "normalized"
            else difference_unit
        )

        ax_difference = ax.twinx()

        for value in select_values:
            difference = difference_da

            if select_dim is not None:
                difference = difference.sel({select_dim: value})

            if "neural_member" in difference.dims:
                difference = difference.mean(
                    "neural_member",
                    skipna=True,
                )

            if difference.dims != (profile_dim,):
                raise ValueError(
                    f"Unexpected difference profile dimensions: "
                    f"{difference.dims}"
                )

            difference = difference.sel(
                {profile_dim: sample_da[profile_dim]}
            )

            with ProgressBar():
                difference = (
                    difference.reset_coords(drop=True).compute()
                    / difference_scale
                )

            x, _ = _get_profile_x(
                difference,
                profile_dim,
            )

            ax_difference.plot(
                x,
                difference.values,
                color=difference_color,
                linestyle=difference_linestyle,
                linewidth=difference_linewidth,
                label=f"MLFC vs FC [{difference_unit_label}]",
            )

        if plot_labels:
            difference_ylabel = (
                f"Δ {ylabel}"
                if difference_unit == "Δ"
                else f"Δ {metric_name} [{difference_unit_label}]"
            )

            ax_difference.set_ylabel(
                difference_ylabel,
                fontsize=label_size,
                color=difference_color,
            )

        ax_difference.tick_params(
            axis="y",
            labelsize=tick_size,
            colors=difference_color,
        )

        ax_difference.spines["right"].set_color(
            difference_color
        )

        if difference_ylim is not None:
            ax_difference.set_ylim(*difference_ylim)

    return ax_difference


def _add_profile_legend(
    ax: Axes,
    *,
    ax_difference: Axes | None,
    profile_dim: str,
    profile_point_colors: dict[str, ColorType] | None,
    legend_descriptions: dict[str, str] | None,
    legend_separate: bool,
    legend_size: float | None,
    legend_ncol: int,
    out_file: Path,
    dpi: int,
) -> None:
    """Build the combined legend or save it as a separate figure."""

    handles, legend_labels = ax.get_legend_handles_labels()

    if ax_difference is not None:
        difference_handles, difference_labels = (
            ax_difference.get_legend_handles_labels()
        )

        handles.extend(difference_handles)
        legend_labels.extend(difference_labels)

    if legend_descriptions:
        if profile_dim == "experiment":
            # Experiment descriptions correspond to colored points
            for index, description in legend_descriptions.items():
                point_color = (profile_point_colors or {}).get(
                    index,
                    "none",
                )

                handles.append(
                    Patch(
                        facecolor=point_color,
                        edgecolor=(
                            "black"
                            if point_color == "none"
                            else "none"
                        ),
                    )
                )
                legend_labels.append(f"{index}: {description}")

        else:
            legend_labels = [
                f"{label}: {legend_descriptions[label]}"
                if label in legend_descriptions
                else label
                for label in legend_labels
            ]

    if handles:
        if legend_separate:
            legend_fig = plt.figure(
                figsize=(8, max(1.2, 0.38 * len(handles)))
            )

            try:
                legend_fig.legend(
                    handles,
                    legend_labels,
                    loc="center",
                    frameon=False,
                    fontsize=legend_size,
                    ncol=legend_ncol,
                )

                legend_file = out_file.with_name(
                    f"{out_file.stem}_legend.png"
                )
                legend_file.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                legend_fig.savefig(
                    legend_file,
                    dpi=dpi,
                    bbox_inches="tight",
                )
            finally:
                plt.close(legend_fig)
        else:
            ax.legend(
                handles,
                legend_labels,
                loc="upper left",
                bbox_to_anchor=(
                    1.15 if ax_difference is not None else 1.02,
                    1,
                ),
                borderaxespad=0,
                fontsize=legend_size,
                ncol=legend_ncol,
            )

# ==========================================================
# Metric profiles
# ==========================================================

def plot_metric_profile(
    das: xr.DataArray | xr.Dataset | Sequence[xr.DataArray | xr.Dataset],
    *,
    var: str,
    metric: str,
    models: str | Sequence[str],
    labels: str | Sequence[str] | None = None,
    out_file: Path,
    time_range: tuple[str, str],

    profile_dim: str = "leadtime",
    profile_label: str,
    realization_dim: str = "realization",
    metric_agg_mode: str | None = None,

    select_dim: str | None = "start_date",
    select_value: str | float | Sequence[str | float] = "all",
    select_unit: str | None = "months",
    select_colors: Literal["shades", "colors"] = "shades",

    das_member: (
        xr.DataArray | xr.Dataset
        | Sequence[xr.DataArray | xr.Dataset | None]
        | None
    ) = None,
    physical_spread: Literal["std", "minmax"] | None = None,
    plot_single_members: bool = False,
    ylim: tuple[float, float] | None = None,

    plot_title: bool = True,
    plot_labels: bool = True,
    variable_name_type: Literal["short", "long"] = "long",
    title_strftime: str = "%Y",
    title_suffix: str = "",

    plot_legend: bool = True,
    legend_separate: bool = False,
    legend_descriptions: dict[str, str] | None = None,
    legend_ncol: int = 1,

    improvement_unit: ImprovementRepresentation | None = None,
    var_plot_config: dict | None = None,
    force_scale: float | None = None,
    model_colors: dict[str, ColorType] | None = None,
    model_linestyles: dict[str, str] | None = None,

    # Categorical/profile-axis styling
    profile_point_colors: dict[str, ColorType] | None = None,
    profile_markers: bool | dict[str, bool] = False,
    profile_marker_size: float = 50,
    profile_connect: bool = True,
    profile_tick_rotation: float = 0,
    profile_zero_line: bool = False,

    # Difference line
    difference_da: xr.DataArray | None = None,
    difference_color: str = "tab:green",
    difference_ylim: tuple[float, float] | None = None,

    figsize: tuple[float, float] = (12.0, 8.0),
    title_size: float | None = None,
    label_size: float | None = None,
    legend_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 200,

    # Custom profile bands
    profile_band_bounds: dict[str, tuple[float, float]] | None = None,
    profile_band_lower: (
        xr.DataArray | xr.Dataset
        | Sequence[xr.DataArray | xr.Dataset | None]
        | None
    ) = None,
    profile_band_upper: (
        xr.DataArray | xr.Dataset
        | Sequence[xr.DataArray | xr.Dataset | None]
        | None
    ) = None,
    profile_band_alpha: float = 0.18,

    # Neural ensemble
    neural_spread: Literal["std", "minmax"] | None = None,
    neural_spread_alpha: float = 0.18,
    plot_neural_members: bool = False,

    # Linestyles
    profile_linewidth: float = 1.4,
    physical_member_alpha: float = 0.25,
    physical_member_linewidth: float = 0.6,
    physical_member_linestyle: str = "-",
    difference_linestyle: str = "--",
    difference_linewidth: float = 1.4,
    neural_member_alpha: float = 0.35,
    neural_member_linewidth: float = 0.7,
    neural_member_linestyle: str = "-",
) -> None:
    """Plot one or more 1-D metric profiles.

    ``profile_dim`` is the dimension shown on the x axis.
    ``profile_label`` explicitly defines the x-axis label.

    Examples
    --------
    Lead-time profile:
        profile_dim="leadtime"
        select_dim="start_month"
        select_value="all"

    Climatological monthly profile:
        profile_dim="month"
        select_dim="leadtime"
        select_value=<leadtime>

    ``improvement_unit`` should be passed explicitly for combined comparison
    plots whose curve labels are experiment names. For ordinary comparison
    names generated by ``build_metric_improvements`` it is inferred from the
    model-name suffix when possible.
    """

    var_plot_config = var_plot_config or {}

    # ----------------------------------------------------------
    # Profile inputs and custom bands
    # ----------------------------------------------------------

    model_list, label_list, plot_das, plot_das_member = _prepare_profile_inputs(
        das,
        var=var,
        models=models,
        labels=labels,
        das_member=das_member,
    )

    plot_bands_lower, plot_bands_upper = _prepare_profile_bands(
        plot_das,
        var=var,
        metric=metric,
        profile_band_bounds=profile_band_bounds,
        profile_band_lower=profile_band_lower,
        profile_band_upper=profile_band_upper,
    )

    # ----------------------------------------------------------
    # Improvement representation and plotting units
    # ----------------------------------------------------------

    improvement_unit, sample_da, plot_unit, scale = _resolve_profile_units(
        plot_das,
        model_list=model_list,
        var=var,
        metric=metric,
        improvement_unit=improvement_unit,
        var_plot_config=var_plot_config,
        force_scale=force_scale,
    )

    # ----------------------------------------------------------
    # Selection values
    # ----------------------------------------------------------

    select_values: list[str | float]

    if isinstance(select_value, (str, int, float)):
        select_values = [select_value]

    else:
        select_values = list(select_value)

    n_select = len(select_values)

    n_select = len(select_values)

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(
        figsize=figsize,
    )

    try:
        # ----------------------------------------------------------
        # Models
        # ----------------------------------------------------------

        for (
            model,
            label,
            da,
            da_member,
            band_lower,
            band_upper,
        ) in zip(
            model_list,
            label_list,
            plot_das,
            plot_das_member,
            plot_bands_lower,
            plot_bands_upper,
            strict=True,
        ):
            base_color = (
                model_colors[model]
                if (
                    model_colors is not None
                    and model in model_colors
                )
                else MODEL_COLORS.get(model)
            )

            linestyle = (
                model_linestyles.get(
                    model,
                    "-",
                )
                if model_linestyles is not None
                else "-"
            )

            # ------------------------------------------------------
            # Main profiles
            # ------------------------------------------------------

            if da is not None:

                for i, value in enumerate(
                    select_values
                ):
                    profile = da

                    if select_dim is not None:
                        if select_dim not in profile.dims:
                            raise ValueError(
                                f"Selection dimension "
                                f"{select_dim!r} not found "
                                f"in profile dimensions "
                                f"{profile.dims}."
                            )

                        profile = profile.sel(
                            {select_dim: value}
                        )

                    if profile_dim not in profile.dims:
                        raise ValueError(
                            f"Profile dimension "
                            f"{profile_dim!r} not found "
                            f"in profile dimensions "
                            f"{profile.dims}."
                        )

                    (
                        profile,
                        neural_members,
                        neural_lower,
                        neural_upper,
                    ) = _prepare_neural_profile(
                        profile,
                        profile_dim=profile_dim,
                        plot_neural_members=plot_neural_members,
                        neural_spread=neural_spread,
                        scale=scale,
                    )

                    x, _ = _get_profile_x(
                        profile,
                        profile_dim,
                    )

                    color = _get_selection_color(
                        base_color,
                        index=i,
                        n_select=n_select,
                        select_colors=select_colors,
                        color_cycle=color_cycle,
                    )

                    # Neural ensemble
                    _draw_neural_ensemble(
                        ax,
                        profile,
                        x,
                        neural_members=neural_members,
                        neural_lower=neural_lower,
                        neural_upper=neural_upper,
                        profile_dim=profile_dim,
                        model=model,
                        metric=metric,
                        scale=scale,
                        color=color,
                        neural_member_alpha=neural_member_alpha,
                        neural_member_linewidth=neural_member_linewidth,
                        neural_member_linestyle=neural_member_linestyle,
                        neural_spread_alpha=neural_spread_alpha,
                    )

                    # Custom profile band
                    _draw_profile_band(
                        ax,
                        profile,
                        x,
                        band_lower=band_lower,
                        band_upper=band_upper,
                        profile_dim=profile_dim,
                        select_dim=select_dim,
                        value=value,
                        scale=scale,
                        color=color,
                        profile_band_alpha=profile_band_alpha,
                    )

                    # Central curve and markers
                    curve_label = label

                    if profile_connect:
                        ax.plot(
                            x,
                            profile.values,
                            linestyle=linestyle,
                            linewidth=profile_linewidth,
                            label=curve_label,
                            color=color,
                        )

                    show_marker = (
                        profile_markers.get(model, False)
                        if isinstance(profile_markers, dict)
                        else profile_markers
                    )

                    if show_marker:
                        for j, (xpos, coord_value, yvalue) in enumerate(
                            zip(
                                x,
                                profile[profile_dim].values,
                                profile.values,
                                strict=True,
                            )
                        ):
                            point_color = color
                            if profile_point_colors is not None:
                                point_color = profile_point_colors.get(
                                    str(coord_value),
                                    color,
                                )

                            ax.scatter(
                                xpos,
                                yvalue,
                                s=profile_marker_size,
                                color=point_color,
                                zorder=3,
                                label=(
                                    curve_label
                                    if not profile_connect and j == 0
                                    else None
                                ),
                            )

            # ------------------------------------------------------
            # Physical ensemble
            # ------------------------------------------------------

            _draw_physical_profiles(
                ax,
                da_member,
                profile_dim=profile_dim,
                realization_dim=realization_dim,
                select_dim=select_dim,
                select_values=select_values,
                n_select=n_select,
                select_colors=select_colors,
                color_cycle=color_cycle,
                base_color=base_color,
                scale=scale,
                plot_single_members=plot_single_members,
                physical_spread=physical_spread,
                physical_member_linewidth=physical_member_linewidth,
                physical_member_linestyle=physical_member_linestyle,
                physical_member_alpha=physical_member_alpha,
            )

        # ----------------------------------------------------------
        # Labels and title
        # ----------------------------------------------------------

        metric_name, title_metric, ylabel = _get_profile_labels(
            metric,
            metric_agg_mode=metric_agg_mode,
            improvement_unit=improvement_unit,
            plot_unit=plot_unit,
        )

        if plot_title:
            _set_profile_title(
                ax,
                var=var,
                variable_name_type=variable_name_type,
                title_metric=title_metric,
                time_range=time_range,
                title_strftime=title_strftime,
                title_suffix=title_suffix,
                select_dim=select_dim,
                select_values=select_values,
                select_unit=select_unit,
                title_size=title_size,
            )

        # ----------------------------------------------------------
        # Axes
        # ----------------------------------------------------------

        _format_profile_xaxis(
            ax,
            sample_da,
            profile_dim=profile_dim,
            profile_label=profile_label,
            plot_labels=plot_labels,
            label_size=label_size,
            profile_tick_rotation=profile_tick_rotation,
        )

        if ylim is not None:
            ax.set_ylim(*ylim)

        if plot_labels:
            ax.set_ylabel(
                ylabel,
                fontsize=label_size,
            )

        ax.tick_params(
            axis="both",
            labelsize=tick_size,
        )

        if profile_zero_line:
            ax.axhline(
                0.0,
                linewidth=1.0,
                linestyle="--",
                alpha=0.6,
            )

        ax.grid(True, alpha=0.3)

        # ----------------------------------------------------------
        # Secondary difference axis
        # ----------------------------------------------------------

        ax_difference = _draw_difference_profile(
            ax,
            difference_da,
            sample_da,
            profile_dim=profile_dim,
            select_dim=select_dim,
            select_values=select_values,
            scale=scale,
            metric_name=metric_name,
            ylabel=ylabel,
            difference_color=difference_color,
            difference_linestyle=difference_linestyle,
            difference_linewidth=difference_linewidth,
            difference_ylim=difference_ylim,
            plot_labels=plot_labels,
            label_size=label_size,
            tick_size=tick_size,
        )

        # ----------------------------------------------------------
        # Legend
        # ----------------------------------------------------------

        if plot_legend:
            _add_profile_legend(
                ax,
                ax_difference=ax_difference,
                profile_dim=profile_dim,
                profile_point_colors=profile_point_colors,
                legend_descriptions=legend_descriptions,
                legend_separate=legend_separate,
                legend_size=legend_size,
                legend_ncol=legend_ncol,
                out_file=out_file,
                dpi=dpi,
            )

        # ----------------------------------------------------------
        # Save
        # ----------------------------------------------------------

        out_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.tight_layout()

        fig.savefig(
            out_file,
            dpi=dpi,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

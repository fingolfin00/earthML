from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
from cartopy.util import add_cyclic_point
from cmap import Colormap as CmapColormap
from dask.diagnostics.progress import ProgressBar
from matplotlib.colors import (
    Colormap,
    Normalize,
    TwoSlopeNorm,
)
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FuncFormatter

from earthml.base import ClimPeriod

from .defaults import METRIC_NAMES
from .utils import (
    adapt_colorbar_tick_sizes,
    add_max_size_colorbar,
    get_improvement_unit_from_model,
    get_plot_metric_unit_and_scale,
    get_plot_unit_and_scale,
    get_variable_name,
    is_skill_metric,
    lead_label,
    metric_style,
    smart_tick_formatter,
)

# ==========================================================
# Geographic helpers
# ==========================================================

def normalize_longitudes(da: xr.DataArray, lon_name: str) -> xr.DataArray:
    if float(da[lon_name].max(skipna=True)) <= 180:
        return da

    lon = (da[lon_name] + 180) % 360 - 180
    original_span = float(da[lon_name].max() - da[lon_name].min())
    wrapped_span = float(lon.max() - lon.min())

    if original_span < 350 and wrapped_span > original_span + 1e-6:
        return da

    return da.assign_coords({lon_name: lon}).sortby(lon_name)


def prepare_map_da(
    da: xr.DataArray,
    spatial_dims: tuple[str, str] = ("latitude", "longitude"),
) -> xr.DataArray:
    lat, lon = spatial_dims
    # Do not squeeze spatial axes, even when they have length one.
    extra = [dim for dim in da.dims if dim not in spatial_dims]

    if extra:
        da = da.squeeze(extra, drop=True)
    da = normalize_longitudes(da, lon).sortby(lon)

    if da.get_index(lon).has_duplicates:
        da = da.drop_duplicates(lon)

    return da.transpose(lat, lon)


def add_spatial_regions(
    ax: GeoAxes,
    regions: Sequence[dict] | None,
) -> None:
    for region in regions or ():
        region_type = region.get("type", "rectangle")
        kwargs = {
            "edgecolor": region.get("edgecolor", "black"),
            "facecolor": region.get("facecolor", "none"),
            "linewidth": region.get("linewidth", 2),
            "linestyle": region.get("linestyle", "-"),
            "transform": ccrs.PlateCarree(),
            "zorder": region.get("zorder", 10),
        }

        if region_type == "rectangle":
            lon_min, lon_max = region["lon_range"]
            lat_min, lat_max = sorted(region["lat_range"])
            patch = Rectangle(
                (lon_min, lat_min),
                lon_max - lon_min,
                lat_max - lat_min,
                **kwargs,
            )
            default_position = ((lon_min + lon_max) / 2, lat_max)

        elif region_type == "polygon":
            coordinates = region["coordinates"]
            patch = Polygon(
                coordinates,
                closed=True,
                **kwargs,
            )
            coords = np.asarray(coordinates)
            default_position = (float(coords[:, 0].mean()), float(coords[:, 1].max()))

        else:
            raise ValueError(f"Unsupported region type {region_type!r}")

        ax.add_patch(patch)

        if region.get("name") is not None:
            label_lon, label_lat = region.get("label_position", default_position)
            ax.text(
                label_lon,
                label_lat,
                region["name"],
                transform=ccrs.PlateCarree(),
                ha=region.get("label_ha", "center"),
                va=region.get("label_va", "bottom"),
                fontsize=region.get("label_size", 10),
                color=region.get("label_color", "black"),
                zorder=region.get("label_zorder", 11),
            )


def _is_periodic_longitude(values: np.ndarray) -> bool:
    """True for a regular global grid without a duplicated endpoint."""

    if values.size < 2 or not np.isfinite(values).all():
        return False
    steps = np.diff(values)
    step = steps[0]

    return bool(
        step > 0
        and np.allclose(
            steps,
            step,
            rtol=1e-4,
            atol=1e-6,
        )
        and np.isclose(
            values[-1] - values[0] + step,
            360,
            rtol=1e-5,
            atol=1e-4,
        )
    )


def _map_bounds(
    da: xr.DataArray,
    lat: str,
    lon: str,
) -> tuple[float, float, float, float]:
    bounds = []

    for dim in (lon, lat):
        values = np.asarray(da[dim].values, dtype=float)

        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"Expected finite one-dimensional coordinates for {dim!r}")
        lower, upper = float(values.min()), float(values.max())

        if lower == upper:
            lower, upper = lower - 0.5, upper + 0.5
        bounds.extend((lower, upper))

    return tuple(bounds)


def get_map_figsize(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    lon_min, lon_max, lat_min, lat_max = bounds
    aspect = (lon_max - lon_min) / (lat_max - lat_min)

    return (
        10.0,
        float(np.clip(10.0 / aspect + 1.4, 3.2, 7.0)),
    )


def add_significance_stippling(
    ax: GeoAxes,
    significance: xr.DataArray,
    *,
    spatial_dims: tuple[str, str],
    stride: int = 3,
    size: float = 2.0,
    alpha: float = 0.6,
) -> None:
    if stride < 1:
        raise ValueError("significance_stride must be >= 1")
    lat, lon = spatial_dims
    sig = significance.isel(
        {
            lat: slice(None, None, stride),
            lon: slice(None, None, stride),
        }
    )
    x, y = np.meshgrid(sig[lon].values, sig[lat].values)
    values = np.asarray(sig.values)
    mask = np.isfinite(values) & values.astype(bool) & np.isfinite(x) & np.isfinite(y)
    ax.scatter(
        x[mask],
        y[mask],
        s=size,
        marker=".",
        color="black",
        alpha=alpha,
        linewidths=0,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )

# ==========================================================
# Shared rendering helpers
# ==========================================================

def _resolve_cmap(cmap: str | Colormap | CmapColormap) -> Colormap:
    if isinstance(cmap, str):
        return CmapColormap(cmap).to_mpl()

    if isinstance(cmap, CmapColormap):
        return cmap.to_mpl()

    return cmap


def _finite_limits(
    da: xr.DataArray,
    vmin: float | None,
    vmax: float | None,
) -> tuple[float, float]:
    values = np.asarray(da.values)
    finite = values[np.isfinite(values)]

    if not finite.size and (vmin is None or vmax is None):
        raise ValueError("Cannot infer color limits from an entirely nonfinite field")
    lower = float(finite.min()) if vmin is None else float(vmin)
    upper = float(finite.max()) if vmax is None else float(vmax)

    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError(f"Invalid color limits: {lower}, {upper}")

    if lower == upper:
        delta = max(abs(lower) * 1e-6, 1e-12)
        lower, upper = lower - delta, upper + delta

    return lower, upper


def _draw_2d(
    ax,
    da: xr.DataArray,
    *,
    x_dim: str,
    y_dim: str,
    plot_type: Literal["pcolormesh", "contourf"],
    cmap: Colormap,
    norm: Normalize | None,
    vmin: float | None,
    vmax: float | None,
    levels: int | Sequence[float] | np.ndarray,
    geographic: bool = False,
):
    da = da.where(np.isfinite(da)).transpose(y_dim, x_dim)
    x, y = da[x_dim].values, da[y_dim].values
    kwargs = {"cmap": cmap, "norm": norm}

    if norm is None:
        kwargs.update(vmin=vmin, vmax=vmax)

    if geographic:
        kwargs["transform"] = ccrs.PlateCarree()

    if plot_type == "pcolormesh":
        return ax.pcolormesh(
            x,
            y,
            da,
            shading="auto",
            **kwargs,
        )

    if plot_type != "contourf":
        raise ValueError(f"Unsupported plot_type={plot_type!r}")

    data = da.values

    if geographic and _is_periodic_longitude(x):
        data, x = add_cyclic_point(
            data,
            coord=x,
            axis=1,
        )

    if isinstance(levels, int):
        lower, upper = _finite_limits(
            da,
            norm.vmin if norm is not None else vmin,
            norm.vmax if norm is not None else vmax,
        )
        levels = np.linspace(
            lower,
            upper,
            levels,
        )

    return ax.contourf(
        x,
        y,
        data,
        levels=levels,
        extend="both",
        **kwargs,
    )


def _format_colorbar(
    fig,
    cb,
    *,
    label: str | None,
    label_size: float | None,
    tick_size: float | None,
) -> None:
    if label is not None:
        cb.set_label(label, fontsize=label_size)
    axis = cb.ax.xaxis if cb.orientation == "horizontal" else cb.ax.yaxis
    axis.set_major_formatter(FuncFormatter(smart_tick_formatter(cb.get_ticks())))
    adapt_colorbar_tick_sizes(
        fig,
        cb,
        tick_size=tick_size,
    )

# ==========================================================
# Generic map and Hovmoller rendering
# ==========================================================

def plot_spatial_map(
    da: xr.DataArray,
    *,
    out_file: Path,
    spatial_dims: tuple[str, str] = ("latitude", "longitude"),
    title: str | None = None,
    colorbar_label: str | None = None,
    plot_type: Literal["pcolormesh", "contourf"] = "pcolormesh",
    cmap: str | Colormap | CmapColormap = "viridis",
    norm: Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    levels: int | Sequence[float] | np.ndarray = 21,
    ticks: Sequence[float] | np.ndarray | None = None,
    regions: Sequence[dict] | None = None,
    gridlines: bool = True,
    significance: xr.DataArray | None = None,
    significance_stride: int = 3,
    significance_size: float = 2.0,
    significance_alpha: float = 0.6,
    figsize: tuple[float, float] | None = None,
    plot_title: bool = True,
    plot_labels: bool = True,
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 300,
) -> None:
    """Render a prepared spatial field; all values and limits are in plot units."""

    # ----------------------------------------------------------
    # Validate and prepare spatial data
    # ----------------------------------------------------------

    if norm is not None and (vmin is not None or vmax is not None):
        raise ValueError("Pass either norm or vmin/vmax, not both")
    lat, lon = spatial_dims
    da = prepare_map_da(da, spatial_dims)

    if significance is not None:
        significance = prepare_map_da(significance, spatial_dims)
        da, significance = xr.align(
            da,
            significance,
            join="exact",
        )

    with ProgressBar():
        da = da.compute()

        if significance is not None:
            significance = significance.compute()

    # ----------------------------------------------------------
    # Map projection and figure size
    # ----------------------------------------------------------

    bounds = _map_bounds(
        da,
        lat,
        lon,
    )
    lon_min, lon_max, lat_min, lat_max = bounds
    global_lon = _is_periodic_longitude(da[lon].values) or lon_max - lon_min >= 350
    central_longitude = (
        (lon_min + lon_max) / 2
        if not global_lon and (lon_max > 180 or lon_min < -180)
        else 0
    )
    projection = ccrs.PlateCarree(central_longitude=central_longitude)
    fig, axes = plt.subplots(
        figsize=figsize or get_map_figsize(bounds),
        subplot_kw={"projection": projection},
    )
    ax = cast(GeoAxes, axes)

    try:
        ax.set_anchor("N")

        if global_lon and lat_max - lat_min >= 170:
            ax.set_global()

        else:
            ax.set_extent(
                [-180, 180, lat_min, lat_max] if global_lon else
                (lon_min - central_longitude, lon_max - central_longitude, lat_min, lat_max),
                crs=projection,
            )

        # ----------------------------------------------------------
        # Render spatial data
        # ----------------------------------------------------------

        im = _draw_2d(
            ax,
            da,
            x_dim=lon,
            y_dim=lat,
            plot_type=plot_type,
            cmap=_resolve_cmap(cmap),
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            levels=levels,
            geographic=True,
        )

        # ----------------------------------------------------------
        # Statistical significance stippling
        # ----------------------------------------------------------

        if significance is not None:
            add_significance_stippling(
                ax,
                significance,
                spatial_dims=spatial_dims,
                stride=significance_stride,
                size=significance_size,
                alpha=significance_alpha,
            )

        # ----------------------------------------------------------
        # Geographic features and gridlines
        # ----------------------------------------------------------

        add_spatial_regions(ax, regions)
        ax.coastlines(linewidth=0.7)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=0.5 if gridlines else 0,
            color="gray",
            alpha=0.4,
            linestyle="--",
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER

        if tick_size is not None:
            gl.xlabel_style = {"size": tick_size}
            gl.ylabel_style = {"size": tick_size}

        # ----------------------------------------------------------
        # Title and layout
        # ----------------------------------------------------------

        show_title = plot_title and title is not None

        if show_title:
            fig.suptitle(
                title,
                fontsize=title_size,
                y=0.98,
                linespacing=1.05,
            )
        fig.subplots_adjust(
            top=0.91 if show_title else 0.97,
            bottom=0.20 if show_title else 0.15,
            left=0.06,
            right=0.97,
        )

        # ----------------------------------------------------------
        # Colorbar
        # ----------------------------------------------------------

        cb = add_max_size_colorbar(
            fig,
            ax,
            im,
            ticks=ticks,
        )
        _format_colorbar(
            fig,
            cb,
            label=colorbar_label if plot_labels else None,
            label_size=label_size,
            tick_size=tick_size,
        )

        # ----------------------------------------------------------
        # Save figure
        # ----------------------------------------------------------

        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_file,
            dpi=dpi,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)


def plot_hovmoller(
    da: xr.DataArray,
    *,
    out_file: Path,
    time_dim: str,
    spatial_dim: str,
    spatial_label: str,
    clim_period: ClimPeriod | None = None,
    title: str | None = None,
    colorbar_label: str | None = None,
    plot_type: Literal["pcolormesh", "contourf"] = "pcolormesh",
    cmap: str | Colormap | CmapColormap = "viridis",
    norm: Normalize | None = None,
    levels: int | Sequence[float] | np.ndarray = 21,
    ticks: Sequence[float] | np.ndarray | None = None,
    figsize: tuple[float, float] = (9, 5.5),
    plot_title: bool = True,
    plot_labels: bool = True,
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 300,
) -> None:
    """Render a time-longitude or time-latitude diagram."""

    # ----------------------------------------------------------
    # Prepare data
    # ----------------------------------------------------------

    with ProgressBar():
        da = da.transpose(time_dim, spatial_dim).compute()
    fig, ax = plt.subplots(figsize=figsize)

    try:

        # ----------------------------------------------------------
        # Render data
        # ----------------------------------------------------------

        im = _draw_2d(
            ax,
            da,
            x_dim=spatial_dim,
            y_dim=time_dim,
            plot_type=plot_type,
            cmap=_resolve_cmap(cmap),
            norm=norm,
            vmin=None,
            vmax=None,
            levels=levels,
        )

        # ----------------------------------------------------------
        # Axis labels and ticks
        # ----------------------------------------------------------

        if plot_labels:
            ax.set_xlabel(spatial_label, fontsize=label_size)
            ax.set_ylabel("Month" if clim_period == ClimPeriod.MONTH else "Time", fontsize=label_size)

        if clim_period == ClimPeriod.MONTH:
            ax.set_yticks(np.arange(1, 13))
            ax.set_yticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        ax.tick_params(axis="both", labelsize=tick_size)
        ax.grid(True, alpha=0.2)
        # Preserve the original Hovmoller axis limits.
        if spatial_label == "Longitude":
            ax.set_xlim(float(da[spatial_dim].min()), float(da[spatial_dim].max()))

        else:
            ax.set_ylim(da[time_dim].min().values, da[time_dim].max().values)

        if plot_title and title is not None:
            ax.set_title(
                title,
                pad=10,
                fontsize=title_size,
            )

        # ----------------------------------------------------------
        # Colorbar
        # ----------------------------------------------------------

        cb = fig.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            pad=0.13,
            fraction=0.15,
            aspect=20,
            ticks=ticks,
        )
        _format_colorbar(
            fig,
            cb,
            label=colorbar_label if plot_labels else None,
            label_size=label_size,
            tick_size=tick_size,
        )

        # ----------------------------------------------------------
        # Save figure
        # ----------------------------------------------------------

        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=dpi)

    finally:
        plt.close(fig)

# ==========================================================
# High-level plotting functions
# ==========================================================

def plot_field_map(
    da: xr.DataArray,
    *,
    var: str,
    title: str | None = None,
    out_file: Path,
    cmap: str | Colormap | CmapColormap = "viridis",
    centered: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    spatial_dims: tuple[str, str] = ("latitude", "longitude"),
    plot_type: Literal["pcolormesh", "contourf"] = "pcolormesh",
    levels: int = 21,
    figsize: tuple[float, float] | None = (7, 5),
    regions: Sequence[dict] | None = None,
    plot_title: bool = True,
    plot_labels: bool = True,
    variable_name_type: Literal["short", "long"] = "long",
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 200,
    gridlines: bool = False,
) -> None:

    # ----------------------------------------------------------
    # Convert to plotting units
    # ----------------------------------------------------------

    plot_unit, scale = get_plot_unit_and_scale(da, var)
    da = da / scale
    vmin = None if vmin is None else vmin / scale
    vmax = None if vmax is None else vmax / scale

    # ----------------------------------------------------------
    # Color normalization
    # ----------------------------------------------------------

    norm = None

    if centered:
        if vmin is None or vmax is None:
            lower, upper = _finite_limits(
                da,
                None,
                None,
            )
            limit = max(abs(lower), abs(upper))

        else:
            limit = max(
                abs(vmin),
                abs(vmax),
                1e-12,
            )
        norm = TwoSlopeNorm(
            vmin=-limit,
            vcenter=0,
            vmax=limit,
        )
        vmin = vmax = None

    # ----------------------------------------------------------
    # Colorbar label
    # ----------------------------------------------------------

    name = get_variable_name(var, variable_name_type)
    label = f"{name} ({plot_unit})" if plot_unit else name

    # ----------------------------------------------------------
    # Render field
    # ----------------------------------------------------------

    plot_spatial_map(
        da,
        out_file=out_file,
        spatial_dims=spatial_dims,
        title=title,
        colorbar_label=label,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        levels=levels,
        plot_type=plot_type,
        figsize=figsize,
        regions=regions,
        gridlines=gridlines,
        plot_title=plot_title,
        plot_labels=plot_labels,
        title_size=title_size,
        label_size=label_size,
        tick_size=tick_size,
        dpi=dpi,
    )
    print(f"Saved map: {out_file}")


def plot_metric_map(
    da: xr.DataArray,
    *,
    var: str,
    metric: str,
    model: str,
    start_period: str | int,
    lead_value: object,
    out_file: Path,
    time_range: tuple[str, str],
    plot_kind: Literal["maps", "time_lon", "time_lat"] = "maps",
    plot_type: Literal["pcolormesh", "contourf"] = "pcolormesh",
    leadtime_dim: str = "leadtime",
    leadtime_units: str = "months",
    period_dim: str = "start_month",
    clim_period: ClimPeriod | None = None,
    var_plot_config: dict | None = None,
    impro_plot_config: dict | None = None,
    force_scale: float | None = None,
    regions: Sequence[dict] | None = None,
    plot_title: bool = True,
    plot_labels: bool = True,
    variable_name_type: Literal["short", "long"] = "long",
    title_strftime: str = "%Y",
    significance: xr.DataArray | None = None,
    significance_stride: int = 3,
    significance_size: float = 2.0,
    significance_alpha: float = 0.6,
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 300,
    figsize: tuple[float, float] | None = None,
    gridlines: bool = True,
) -> None:

    # ----------------------------------------------------------
    # Metric configuration
    # ----------------------------------------------------------

    var_plot_config = var_plot_config or {}
    impro_plot_config = impro_plot_config or {}
    improvement_unit = get_improvement_unit_from_model(model)
    is_skill = improvement_unit is not None

    # ----------------------------------------------------------
    # Select and validate dimensions
    # ----------------------------------------------------------

    dims = da.earthml.guessed_dims
    lat, lon = dims.latitude, dims.longitude
    time_dim = dims.time or clim_period
    selectors = {leadtime_dim: lead_value, period_dim: start_period}
    da = da.sel(selectors)
    required_dims = {
        "maps": (lat, lon),
        "time_lon": (time_dim, lon),
        "time_lat": (time_dim, lat),
    }.get(plot_kind)

    if required_dims is None:
        raise ValueError(f"Unsupported plot_kind={plot_kind!r}")
    extra_dims = [dim for dim in da.dims if dim not in required_dims]

    if extra_dims and all(da.sizes[dim] == 1 for dim in extra_dims):
        da = da.squeeze(extra_dims, drop=True)

    if set(da.dims) != set(required_dims):
        raise ValueError(f"Expected dimensions {required_dims}, got {da.dims}")
    da = da.transpose(*required_dims)

    # ----------------------------------------------------------
    # Align significance field
    # ----------------------------------------------------------

    if significance is not None:
        if plot_kind != "maps":
            raise ValueError("Significance stippling is supported only for spatial maps")
        significance = significance.sel(
            {
                k: v
                for k, v in selectors.items()
                if k in significance.dims
            }
        )
        extra_dims = [dim for dim in significance.dims if dim not in required_dims]

        if extra_dims:
            significance = significance.squeeze(extra_dims, drop=True)
        significance = significance.transpose(*required_dims)
        da, significance = xr.align(
            da,
            significance,
            join="exact",
        )

    # ----------------------------------------------------------
    # Materialize evaluation data
    # ----------------------------------------------------------

    with ProgressBar():
        da = da.compute()

        if significance is not None:
            significance = significance.compute()

    # ----------------------------------------------------------
    # Convert to plotting units
    # ----------------------------------------------------------

    if improvement_unit in {"%", "improved_percentage"}:
        plot_unit = "%"
        scale = 1.0

    elif improvement_unit == "normalized":
        plot_unit = ""
        scale = 1.0

    else:
        plot_unit, scale = get_plot_metric_unit_and_scale(
            da,
            var=var,
            metric=metric,
            var_plot_config=var_plot_config,
        )

    if force_scale is not None:
        scale = force_scale

    da = da / scale

    # ----------------------------------------------------------
    # Metric and improvement labels
    # ----------------------------------------------------------

    metric_name = METRIC_NAMES[metric]
    unit_label = f"({plot_unit})" if plot_unit else ""

    if is_skill_metric(metric) and not is_skill:
        unit_label, cb_label = "", metric_name

    elif improvement_unit == "%":
        unit_label, cb_label = "(%)", f"{metric_name} improvement"

    elif improvement_unit == "Δ":
        cb_label = f"{metric_name} improvement difference {unit_label}"

    elif improvement_unit == "normalized":
        unit_label, cb_label = "", f"{metric_name} normalized improvement"

    elif improvement_unit == "improved_percentage":
        unit_label = "(%)"
        cb_label = f"{metric_name} improved samples (%)"

    else:
        cb_label = f"{metric_name} {unit_label}" if unit_label else metric_name

    # ----------------------------------------------------------
    # Summary statistics
    # ----------------------------------------------------------

    avg = float(da.mean(skipna=True).values)
    summary = f"avg={avg:.3f} {unit_label}"

    if plot_kind == "maps":
        geo_avg = float(da.earthml.geo_mean().values)
        summary += f" · geoavg={geo_avg:.3f} {unit_label}"

    # ----------------------------------------------------------
    # Metric styling
    # ----------------------------------------------------------

    cmap, norm, ticks = metric_style(
        var,
        metric,
        da,
        var_plot_config=var_plot_config,
        impro_plot_config=impro_plot_config,
        is_skill=is_skill,
        improvement_unit=improvement_unit,
    )

    # ----------------------------------------------------------
    # Figure title
    # ----------------------------------------------------------

    label_lt = lead_label(
        da,
        lead_value,
        leadtime_dim,
    )
    start_time, end_time = (
        datetime.strptime(t, "%Y-%m-%d").strftime(title_strftime)
        for t in time_range
    )
    kind_label = {
        "maps": "maps",
        "time_lon": "time-longitude",
        "time_lat": "time-latitude",
    }[plot_kind]
    title = (
        f"{get_variable_name(var, variable_name_type)} · {model} · {kind_label} · "
        f"{start_time}-{end_time} · {period_dim}={start_period}\n"
        f"leadtime={label_lt} {leadtime_units} · {summary}"
    )

    # ----------------------------------------------------------
    # Common rendering arguments
    # ----------------------------------------------------------

    kwargs = {
        "out_file": out_file,
        "title": title,
        "colorbar_label": cb_label,
        "plot_type": plot_type,
        "cmap": cmap,
        "norm": norm,
        "levels": ticks,
        "ticks": ticks,
        "plot_title": plot_title,
        "plot_labels": plot_labels,
        "title_size": title_size,
        "label_size": label_size,
        "tick_size": tick_size,
        "dpi": dpi,
    }

    # ----------------------------------------------------------
    # Render map or Hovmoller diagram
    # ----------------------------------------------------------

    if plot_kind == "maps":
        plot_spatial_map(
            da,
            spatial_dims=(lat, lon),
            regions=regions,
            gridlines=gridlines,
            significance=significance,
            significance_stride=significance_stride,
            significance_size=significance_size,
            significance_alpha=significance_alpha,
            figsize=figsize,
            **kwargs,
        )

    else:
        plot_hovmoller(
            da,
            time_dim=time_dim,
            spatial_dim=lon if plot_kind == "time_lon" else lat,
            spatial_label="Longitude" if plot_kind == "time_lon" else "Latitude",
            clim_period=clim_period,
            figsize=figsize or (9, 5.5),
            **kwargs,
        )

import itertools
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from ..base.climatology import calculate_climatology, select_clim_for_time
from ..base.datasets import open_zarr, safe_chunk_spec
from ..base.definitions import ClimPeriod, LeadtimeUnit, Region, TargetMode
from ..base.settings import Settings
from ..logging import get_logger

from .dataset import XarrayDataset

NeuralMember = tuple[int, int]  # seed, repeat


class XarrayPair(TypedDict):
    x: xr.Dataset
    y: xr.Dataset


class LeadtimeDatasets(TypedDict):
    train: XarrayDataset | XarrayPair
    val: XarrayDataset | XarrayPair | None
    test: XarrayDataset | XarrayPair
    x_clim: xr.Dataset | None
    y_clim: xr.Dataset | None
    source_initialization_times: dict[str, np.ndarray]


# ==========================================================
# Time and leadtime utilities
# ==========================================================

def compute_leadtimes(
    leadtime_value: float,
    leadtime_unit: LeadtimeUnit,
):
    if (
        leadtime_unit in {LeadtimeUnit.MONTHS, LeadtimeUnit.YEARS}
        and not float(leadtime_value).is_integer()
    ):
        raise ValueError(f"{leadtime_unit.value} leadtime must be an integer, got {leadtime_value}")

    if leadtime_unit == LeadtimeUnit.YEARS:
        return pd.DateOffset(years=int(leadtime_value))
    if leadtime_unit == LeadtimeUnit.MONTHS:
        return pd.DateOffset(months=int(leadtime_value))
    if leadtime_unit == LeadtimeUnit.DAYS:
        return pd.Timedelta(days=leadtime_value)
    if leadtime_unit == LeadtimeUnit.HOURS:
        return pd.Timedelta(hours=leadtime_value)
    raise ValueError(f"Unsupported leadtime_unit={leadtime_unit}")

def compute_valid_times(
    init_times,
    leadtime_value: float,
    leadtime_unit: LeadtimeUnit,
):
    init_times = pd.DatetimeIndex(init_times)

    leadtime = compute_leadtimes(leadtime_value, leadtime_unit)

    return init_times + leadtime


def infer_initialization_frequency_from_times(
    values: Sequence,
) -> pd.DateOffset | pd.Timedelta | None:
    """Infer nominal cadence from source initialization timestamps."""
    times = pd.DatetimeIndex(values).sort_values().unique()
    if len(times) < 2:
        return None

    # Only consider monthly cadence when no month contains two runs.
    months = times.year * 12 + times.month
    month_steps = np.diff(months)
    same_clock = (times.hour == times.hour[0]).all() and (
        times.minute == times.minute[0]
    ).all()
    if np.all(month_steps > 0) and same_clock:
        step = int(pd.Series(month_steps).mode().iloc[0])
        if times.is_month_start.all():
            return pd.offsets.MonthBegin(step)
        if times.is_month_end.all():
            return pd.offsets.MonthEnd(step)
        if (times.day == times.day[0]).all():
            return pd.DateOffset(months=step)

    intervals = pd.Series(times[1:] - times[:-1])
    intervals = intervals[intervals > pd.Timedelta(0)]
    return intervals.mode().iloc[0] if not intervals.empty else None

def infer_initialization_frequency(
    ds: xr.Dataset,
) -> pd.DateOffset | pd.Timedelta | None:
    time_dim = ds.earthml.guessed_dims.time
    return infer_initialization_frequency_from_times(ds[time_dim].values)

# ==========================================================
# Input encoders
# ==========================================================

def set_channel_metadata(
    ds: xr.Dataset,
    *,
    normalize: bool,
    temporal_offset: int | None = None,
) -> xr.Dataset:
    ds = ds.copy(deep=False)

    for name in ds.data_vars:
        ds[name].attrs = {
            **ds[name].attrs,
            "channel_normalize": normalize,
            "channel_variable": name,
            "channel_temporal_offset": temporal_offset,
        }

    return ds

def temporal_evolution_encoder(
    x_ds: xr.Dataset,
    y_ds: xr.Dataset,
    offsets: tuple[int, ...],
) -> tuple[xr.Dataset, xr.Dataset]:
    """Attach neighboring initialization forecasts, retaining only complete windows.

    Offsets are in initialization steps, not lead-time hours. Each neighbor
    belongs to the same already-selected train/val/test partition.
    """
    if not offsets:
        return x_ds, y_ds

    time_dim = x_ds.earthml.guessed_dims.time
    target_time_dim = y_ds.earthml.guessed_dims.time
    if time_dim != target_time_dim:
        raise ValueError("Input and target initialization time dimensions differ")

    times = pd.DatetimeIndex(x_ds[time_dim].values)
    target_times = pd.DatetimeIndex(y_ds[target_time_dim].values)

    if not times.equals(target_times):
        raise ValueError("Input and target initialization times must be aligned")

    if len(times) < 3 or not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Temporal encoding requires at least 3 sorted, unique initialization times")

    # Infer the forecast initialization cadence, allowing missing timestamps
    freq = pd.infer_freq(times)
    if freq is not None:
        cadence = pd.tseries.frequencies.to_offset(freq)
        expected_neighbor = lambda timestamp, offset: timestamp + offset * cadence
    else:
        diffs = np.diff(times.asi8)
        unique_diffs, counts = np.unique(diffs, return_counts=True)
        cadence_ns = int(unique_diffs[counts.argmax()])
        if cadence_ns <= 0 or counts.max() < len(diffs) / 2:
            raise ValueError("Could not infer initialization cadence reliably; supply a regular time axis")
        cadence = pd.Timedelta(cadence_ns, unit="ns")
        expected_neighbor = lambda timestamp, offset: timestamp + offset * cadence

    forecast_names = [
        name for name in x_ds.data_vars
        if x_ds[name].attrs.get("channel_temporal_offset") == 0
        and x_ds[name].attrs.get("channel_normalize", True)
    ]
    if not forecast_names:
        raise ValueError("No central forecast channels identified for temporal encoding")

    lookup = {timestamp: index for index, timestamp in enumerate(times)}

    keep = []
    neighbor_indices = {offset: [] for offset in offsets}
    for index, timestamp in enumerate(times):
        neighbors = {offset: lookup.get(expected_neighbor(timestamp, offset)) for offset in offsets}
        if any(neighbor is None for neighbor in neighbors.values()):
            continue
        keep.append(index)
        for offset, neighbor in neighbors.items():
            neighbor_indices[offset].append(neighbor)

    if not keep:
        raise ValueError(f"No complete temporal windows for offsets={offsets}")

    x_center = x_ds.isel({time_dim: keep})
    y_center = y_ds.isel({target_time_dim: keep})
    center_times = x_center[time_dim]

    extra = {}
    for offset in sorted(offsets):
        for name in forecast_names:
            channel_name = f"{name}_n{offset:+d}"
            if channel_name in x_ds.data_vars or channel_name in extra:
                raise ValueError(f"Temporal channel name collision: {channel_name}")

            neighbor = x_ds[name].isel({time_dim: neighbor_indices[offset]})
            neighbor = neighbor.assign_coords({time_dim: center_times})
            neighbor.attrs = {
                **neighbor.attrs,
                "channel_variable": x_ds[name].attrs.get("channel_variable", name),
                "channel_temporal_offset": offset,
                "channel_normalize": True,
            }
            extra[channel_name] = neighbor

    x_center = xr.merge([x_center, xr.Dataset(extra)], compat="no_conflicts")

    return x_center, y_center


def spatial_position_encoder(
    ds: xr.Dataset,
    *,
    latitude_dim: str | None = None,
    longitude_dim: str | None = None,
) -> xr.Dataset:
    """
    Add static spherical position channels.

    Channels:
        latitude_sin  = sin(latitude)
        latitude_cos  = cos(latitude)
        longitude_sin = sin(longitude)
        longitude_cos = cos(longitude)

    Latitude/longitude are interpreted in degrees.
    """

    if latitude_dim is None:
        latitude_dim = ds.earthml.guessed_dims.latitude

    if longitude_dim is None:
        longitude_dim = ds.earthml.guessed_dims.longitude

    if latitude_dim is None or latitude_dim not in ds.dims:
        raise ValueError("Could not determine latitude dimension.")

    if longitude_dim is None or longitude_dim not in ds.dims:
        raise ValueError("Could not determine longitude dimension.")

    latitude = np.deg2rad(
        ds[latitude_dim].values.astype(np.float32)
    )

    longitude = np.deg2rad(
        ds[longitude_dim].values.astype(np.float32)
    )

    spatial = xr.Dataset(
        {
            "latitude_sin": (
                (latitude_dim,),
                np.sin(latitude).astype(np.float32),
            ),
            "latitude_cos": (
                (latitude_dim,),
                np.cos(latitude).astype(np.float32),
            ),
            "longitude_sin": (
                (longitude_dim,),
                np.sin(longitude).astype(np.float32),
            ),
            "longitude_cos": (
                (longitude_dim,),
                np.cos(longitude).astype(np.float32),
            ),
        },
        coords={
            latitude_dim: ds[latitude_dim],
            longitude_dim: ds[longitude_dim],
        },
    )

    spatial = set_channel_metadata(
        spatial,
        normalize=False,
    )

    return xr.merge(
        [ds, spatial],
        compat="equals",
        join="exact",
    )

def orography_encoder(
    ds: xr.Dataset,
    oro_ds: xr.Dataset,
) -> xr.Dataset:
    """
    Add static orography channel, interpolated onto the input grid.
    """
    oro_ds = oro_ds.earthml.normalize_dims_and_coords()

    for dim in ("latitude", "longitude"):
        if dim not in ds.dims:
            raise ValueError(f"Input dataset has no {dim!r} dimension.")

        if dim not in oro_ds.dims:
            raise ValueError(f"Orography dataset has no {dim!r} dimension.")

    oro_ds = oro_ds.interp(
        latitude=ds["latitude"],
        longitude=ds["longitude"],
    )

    oro_ds = set_channel_metadata(
        oro_ds,
        normalize=True,
)

    if bool(oro_ds.to_array().isnull().any()):
        raise ValueError(
            "Orography interpolation produced NaNs. "
            "Check that the orography grid covers the input domain."
        )

    return xr.merge(
        [ds, oro_ds],
        compat="equals",
        join="exact",
    )

def seasonal_cycle_encoder(
    ds: xr.Dataset,
    *,
    leadtime: float,
    leadtime_unit: LeadtimeUnit,
    time_dim: str | None = None,
) -> xr.Dataset:
    if time_dim is None:
        time_dim = ds.earthml.guessed_dims.time

    if time_dim is None or time_dim not in ds.dims:
        raise ValueError("Could not determine dataset time dimension.")

    valid_times = compute_valid_times(
        ds[time_dim].values,
        leadtime_value=leadtime,
        leadtime_unit=leadtime_unit,
    )

    valid_times = pd.DatetimeIndex(valid_times)

    init_times = pd.DatetimeIndex(ds[time_dim].values)

    init_phase = (init_times.month.to_numpy() - 1) / 12.0
    init_angle = 2.0 * np.pi * init_phase

    valid_phase = (valid_times.month.to_numpy() - 1) / 12.0
    valid_angle = 2.0 * np.pi * valid_phase

    seasonal = xr.Dataset(
        {
            "valid_sin": ((time_dim,), np.sin(valid_angle).astype(np.float32)),
            "valid_cos": ((time_dim,), np.cos(valid_angle).astype(np.float32)),
            "init_sin": ((time_dim,), np.sin(init_angle).astype(np.float32)),
            "init_cos": ((time_dim,), np.cos(init_angle).astype(np.float32)),
        },
        coords={
            time_dim: ds[time_dim],
        },
    )

    seasonal = set_channel_metadata(
        seasonal,
        normalize=False,
    )

    return xr.merge(
        [ds, seasonal],
        compat="equals",
        join="exact",
    )


def average_input_realizations(ds: xr.Dataset) -> xr.Dataset:
    realization_dim = ds.earthml.guessed_dims.realization

    if realization_dim is None or realization_dim not in ds.dims:
        return ds

    return ds.mean(
        dim=realization_dim,
        skipna=True,
        keep_attrs=True,
    )

def ensemble_encoder(ds: xr.Dataset) -> xr.Dataset:
    realization_dim = ds.earthml.guessed_dims.realization

    # Deterministic dataset: nothing to encode.
    if realization_dim is None:
        return ds

    encoded: dict[str, xr.DataArray] = {}

    for name, da in ds.data_vars.items():
        if realization_dim not in da.dims:
            continue

        encoded[f"{name}_mean"] = da.mean(
            dim=realization_dim,
            keep_attrs=True,
            skipna=True,
        )

        encoded[f"{name}_spread"] = da.std(
            dim=realization_dim,
            keep_attrs=True,
            skipna=True,
            ddof=0,
        )

    if not encoded:
        return ds

    for channel in encoded.values():
        channel.attrs["channel_temporal_offset"] = None

    return xr.merge(
        [ds, xr.Dataset(encoded)],
        compat="equals",
        join="exact",
    )

# ==========================================================
# Spatial and initialization-period selection
# ==========================================================

def select_region(
    ds: xr.Dataset,
    region: dict[str, tuple[float, float]] | None,
) -> xr.Dataset:
    if region is None:
        return ds

    indexers = {}

    lat = region.get("lat")
    lon = region.get("lon")

    if lat is not None:
        indexers["latitude"] = slice(*lat)
    if lon is not None:
        indexers["longitude"] = slice(*lon)

    return ds.sel(indexers) if indexers else ds


def select_region_pair(
    pair: XarrayPair,
    region: dict[str, tuple[float, float]] | None,
) -> XarrayPair:
    return {
        "x": select_region(pair["x"], region),
        "y": select_region(pair["y"], region),
    }


def make_region_dataset(
    x: xr.Dataset,
    y: xr.Dataset,
    region: dict[str, tuple[float, float]] | None,
    *,
    dataset_kwargs: dict,
) -> XarrayDataset:
    return XarrayDataset(
        select_region(x, region),
        select_region(y, region),
        **dataset_kwargs,
    )

def make_regional_boxes(
    full_region: dict[str, tuple[float, float]] | None,
    lat_size: float = 30.0,
    lon_size: float = 30.0,
) -> list[dict[str, dict[str, tuple[float, float]]]]:
    if full_region is None:
        lat_min, lat_max = -90.0, 90.0
        lon_min, lon_max = -180.0, 180.0
    else:
        lat_min, lat_max = sorted(map(float, full_region["lat"]))
        lon_min, lon_max = sorted(map(float, full_region["lon"]))

    lat_edges = np.append(
        np.arange(lat_min, lat_max, lat_size),
        lat_max,
    )
    lon_edges = np.append(
        np.arange(lon_min, lon_max, lon_size),
        lon_max,
    )

    regions = []

    for lat0, lat1 in itertools.pairwise(lat_edges):
        for lon0, lon1 in itertools.pairwise(lon_edges):
            lat0 = float(lat0)
            lat1 = float(lat1)
            lon0 = float(lon0)
            lon1 = float(lon1)

            name = (
                f"lat_{lat0:+04.0f}_{lat1:+04.0f}_"
                f"lon_{lon0:+04.0f}_{lon1:+04.0f}"
            )

            regions.append(
                {
                    name: {
                        # Descending latitude.
                        "lat": (lat1, lat0),
                        "lon": (lon0, lon1),
                    }
                }
            )

    return regions

def make_init_month_dataset(
    x: xr.Dataset,
    y: xr.Dataset,
    month: int,
    *,
    dataset_kwargs: dict,
) -> XarrayDataset:
    x_time_dim = x.earthml.guessed_dims.time
    y_time_dim = y.earthml.guessed_dims.time

    if x_time_dim is None or y_time_dim is None:
        raise ValueError(
            "Could not determine input or target time dimension"
        )

    if x.sizes[x_time_dim] != y.sizes[y_time_dim]:
        raise ValueError(
            "Input and target have different sample counts: "
            f"{x.sizes[x_time_dim]} != {y.sizes[y_time_dim]}"
        )

    months = pd.DatetimeIndex(
        x[x_time_dim].values
    ).month.to_numpy()

    indices = np.flatnonzero(months == month)

    if indices.size == 0:
        raise ValueError(
            f"No samples found for initialization month {month}"
        )

    indexer: slice | np.ndarray = indices

    # Prefer a cheap regular slice whenever possible.
    if indices.size > 1:
        steps = np.diff(indices)

        if np.all(steps == steps[0]):
            step = int(steps[0])

            indexer = slice(
                int(indices[0]),
                int(indices[-1]) + step,
                step,
            )

    return XarrayDataset(
        x.isel({x_time_dim: indexer}),
        y.isel({y_time_dim: indexer}),
        **dataset_kwargs,
    )

# ==========================================================
# Dataset makers
# ==========================================================

def dataset_kwargs_from_settings(s: Settings) -> dict:
    """Construct XarrayDataset configuration from experiment settings."""

    return {
        "target_realization_avg": s.target_realization_avg,
        "channel_representation": s.channel_representation,
        "init_period_dim": s.init_period_dim,
        "output_realizations": s.output_realizations,
        "torch_mask": s.torch_mask,
        "fill_nan_value": s.fill_nan_value,
        "sample_target_mean": s.sample_target_mean,
        "sample_target_std": s.sample_target_std,
    }

def make_leadtime_datasets(
    s: Settings,
    leadtime: float,
    *,
    interpolate_analysis: bool = True,
    materialize: bool = False,
    orography_ds: xr.Dataset | None = None,
    defer_dataset_creation: bool | None = None,
    compute_climatologies: bool = False,
    materialize_test: bool = True,
) -> LeadtimeDatasets:
    """Construct leadtime datasets using experiment settings"""

    explicit_split = s.split_strategy == "explicit"

    if (
        s.temporal_evolution_encoding
        and not explicit_split
    ):
        raise NotImplementedError(
            "Temporal evolution encoding currently "
            "requires split_strategy='explicit'"
        )

    if defer_dataset_creation is None:
        defer_dataset_creation = (
            s.regional_training
            or s.separate_training_by_init_period is not None
        )

    forecast_vars = [
        s.var_fc,
        *s.extra_input_variables,
    ]

    if len(forecast_vars) != len(set(forecast_vars)):
        raise ValueError("Duplicate forecast input variables")

    return make_train_test_datasets_for_leadtime(
        forecast_ds_path=[
            s.input_fc,
            *s.extra_input_fc,
        ],
        analysis_ds_path=s.input_an,
        leadtime=leadtime,
        leadtime_unit=LeadtimeUnit(s.leadtime_unit),
        lead_period_offset=s.lead_period_offset,
        train_start=s.train_start,
        train_end=(
            s.train_end if explicit_split else s.val_end
        ),
        val_start=s.val_start if explicit_split else None,
        val_end=s.val_end if explicit_split else None,
        test_start=s.test_start,
        test_end=s.test_end,
        target_mode=s.target_mode,
        clim_period=s.clim_period,
        forecast_vars=forecast_vars,
        analysis_vars=[s.var_an],
        region=s.region,
        dataset_kwargs=dataset_kwargs_from_settings(s),
        temporal_evolution_encoding=s.temporal_evolution_encoding,
        climatology_encoding=s.climatology_encoding,
        climatology_error_encoding=s.climatology_error_encoding,
        seasonal_encoding=(
            s.seasonal_encoding
            and s.channel_representation != "init_period"
        ),
        ensemble_encoding=s.ensemble_encoding,
        spatial_encoding=s.spatial_encoding,
        orography_encoding=s.orography_encoding,
        orography_ds=orography_ds,
        input_realization_avg=s.input_realization_avg,
        interpolate_analysis=interpolate_analysis,
        materialize=materialize,
        separate_training_by_init_period=(
            s.separate_training_by_init_period
        ),
        defer_dataset_creation=defer_dataset_creation,
        compute_climatologies=compute_climatologies,
        materialize_test=materialize_test,
    )


def extract_period_from_ds(
    fc_ds: xr.Dataset,
    an_ds: xr.Dataset,
    start: str,
    end: str,
    leadtime: float,
    leadtime_unit: LeadtimeUnit,
    interpolate_analysis: bool = True,
    materialize: bool = False,
    lead_period_offset: int = 0,
) -> tuple[xr.Dataset, xr.Dataset]:
    time_dim = fc_ds.earthml.guessed_dims.time
    leadtime_dim = fc_ds.earthml.guessed_dims.leadtime

    # Select forecast starts and the requested leadtime
    fc_ds = fc_ds.sel({
        time_dim: slice(start, end),
        leadtime_dim: int(leadtime),
    })

    # Select valid times
    valid_times = compute_valid_times(
        fc_ds[time_dim].values,
        leadtime_value=leadtime + lead_period_offset,
        leadtime_unit=leadtime_unit,
    )

    valid_times = pd.DatetimeIndex(valid_times)
    an_ds_times = pd.DatetimeIndex(pd.to_datetime(an_ds[time_dim].values))

    ok_times = valid_times.isin(an_ds_times)

    fc_ds = fc_ds.isel({time_dim: ok_times})
    valid_times = valid_times[ok_times]

    an_ds = an_ds.sel({time_dim: valid_times})

    # Make an_ds use forecast start time as its sample axis
    an_ds = an_ds.assign_coords({
        time_dim: fc_ds[time_dim].values
    })

    if interpolate_analysis:
        lat_coord = an_ds.earthml.guessed_coords.latitude
        lon_coord = an_ds.earthml.guessed_coords.longitude

        if an_ds[lat_coord].ndim == 2 and an_ds[lon_coord].ndim == 2:
            lat = fc_ds.latitude.values
            lon = fc_ds.longitude.values

            dlat = abs(float(lat[1] - lat[0]))
            dlon = abs(float(lon[1] - lon[0]))

            lat_sign = np.sign(float(lat[-1] - lat[0]))
            lon_sign = np.sign(float(lon[-1] - lon[0]))

            an_ds = an_ds.earthml.regrid_to_rectilinear(
                region=Region(
                    name="forecast_grid",
                    lat=(
                        float(lat[0] - lat_sign * dlat / 2),
                        float(lat[-1] + lat_sign * dlat / 2),
                    ),
                    lon=(
                        float(lon[0] - lon_sign * dlon / 2),
                        float(lon[-1] + lon_sign * dlon / 2),
                    ),
                ),
                resolution=(dlat, dlon),
                vars_to_regrid=list(an_ds.data_vars),
                backend="xesmf",
            )

        else:
            an_ds = an_ds.interp(
                latitude=fc_ds.latitude,
                longitude=fc_ds.longitude,
            )

    if materialize:
        with ProgressBar():
            fc_ds = fc_ds.load()
            an_ds = an_ds.load()

    return fc_ds, an_ds


def make_leadtime_pair(
    fc_ds: xr.Dataset,
    an_ds: xr.Dataset,
    leadtime: float,
    leadtime_unit: LeadtimeUnit,
    start: str,
    end: str,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
    forecast_target_var: str | None = None,
    target_mode: TargetMode = "analysis",
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    temporal_evolution_encoding: tuple[int, ...] = (),
    climatology_encoding: bool = False,
    climatology_error_encoding: bool = False,
    source_times_out: dict[str, np.ndarray] | None = None,
    source_split: str | None = None,
    seasonal_encoding: bool = False,
    spatial_encoding: bool = False,
    orography_encoding: bool = False,
    orography_ds: xr.Dataset | None = None,
    ensemble_encoding: bool = False,
    input_realization_avg: bool = False,
    interpolate_analysis: bool = True,
    materialize: bool = False,
    lead_period_offset: int = 0,
) -> tuple[xr.Dataset, xr.Dataset]:
    if input_realization_avg and ensemble_encoding:
        raise ValueError(
            "input_realization_avg and ensemble_encoding are mutually exclusive. "
            "The former retains only the ensemble mean, while the latter retains "
            "the members and adds ensemble statistics."
        )

    if input_realization_avg and target_mode in {
        "residual_realization",
        "anomaly_residual_realization",
    }:
        raise ValueError(
            f"input_realization_avg=True is incompatible with "
            f"target_mode={target_mode!r}. Use the deterministic target variant."
        )

    def _finish(x: xr.Dataset, y: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset]:
        return temporal_evolution_encoder(x, y, temporal_evolution_encoding)

    def _encode_input(ds: xr.Dataset) -> xr.Dataset:
        ds = set_channel_metadata(
            ds,
            normalize=True,
            temporal_offset=0,
        )

        if input_realization_avg:
            ds = average_input_realizations(ds)
        elif ensemble_encoding:
            ds = ensemble_encoder(ds)

        # Physical predictor: should be normalized
        if orography_encoding:
            if orography_ds is None:
                raise ValueError("orography_ds is required when orography_encoding=True")
            ds = orography_encoder(ds, orography_ds)

        # Climatological predictors: train-period statistics only.
        # An analysis climatology is the expected verifying state; the error
        # climatology is forecast-minus-analysis, matching the existing bias sign.
        if climatology_encoding or climatology_error_encoding:
            if fc_clim is None or an_clim is None:
                raise ValueError("Climatology encoding requires training climatologies")

            time_dim = ds.earthml.guessed_dims.time
            times = ds[time_dim].values
            analysis_clim = select_clim_for_time(an_clim, times, clim_period)
            forecast_clim = select_clim_for_time(fc_clim, times, clim_period)

            # For ensemble inputs, use mean forecast climatology; do not
            # accidentally introduce realization-dependent bias channels.
            realization_dim = forecast_clim.earthml.guessed_dims.realization
            if realization_dim is not None and realization_dim in forecast_clim.dims:
                forecast_clim = forecast_clim.mean(realization_dim, skipna=True)

            fc_name = forecast_target_var
            an_name = analysis_target_var
            extra = {}
            if climatology_encoding:
                extra[f"{an_name}_clim"] = analysis_clim[an_name]
            if climatology_error_encoding:
                extra[f"{fc_name}_error_clim"] = forecast_clim[fc_name] - analysis_clim[an_name]

            # temporal_offset=None prevents the temporal encoder from treating
            # climatology channels as historical forecast fields.
            for name, channel in extra.items():
                channel = channel.rename(name)
                channel.attrs = {
                    **channel.attrs,
                    "channel_normalize": True,
                    "channel_variable": fc_name,
                    "channel_temporal_offset": None,
                }
                extra[name] = channel
            ds = xr.merge([ds, xr.Dataset(extra)], compat="equals", join="exact")

        # Fixed encodings: deliberately left unnormalized
        if seasonal_encoding:
            ds = seasonal_cycle_encoder(
                ds,
                leadtime=leadtime,
                leadtime_unit=leadtime_unit,
            )

        if spatial_encoding:
            ds = spatial_position_encoder(ds)

        return ds

    fc_period_ds, an_period_ds = extract_period_from_ds(
        fc_ds=fc_ds,
        an_ds=an_ds,
        start=start,
        end=end,
        leadtime=leadtime,
        leadtime_unit=leadtime_unit,
        lead_period_offset=lead_period_offset,
        interpolate_analysis=interpolate_analysis,
        materialize=materialize,
    )

    if source_times_out is not None and source_split is not None:
        time_dim = fc_period_ds.earthml.guessed_dims.time
        source_times_out[source_split] = fc_period_ds[time_dim].values.copy()

    if fc_period_ds.sizes.get(fc_ds.earthml.guessed_dims.time, 0) == 0:
        raise ValueError(
            f"No forecast samples found for period {start} -> {end}, "
            f"leadtime={leadtime} {leadtime_unit.value}"
        )

    if an_period_ds.sizes.get(an_ds.earthml.guessed_dims.time, 0) == 0:
        raise ValueError(
            f"No analysis samples found for period {start} -> {end}, "
            f"leadtime={leadtime} {leadtime_unit.value}"
        )

    # Resolve target var
    if forecast_target_var is None:
        if len(fc_period_ds.data_vars) != 1:
            raise ValueError(
                "forecast_target_var is required for multivariable inputs"
            )
        forecast_target_var = next(iter(fc_period_ds.data_vars))

    if len(an_period_ds.data_vars) != 1:
        raise ValueError("Exactly one target variable is required")

    analysis_target_var = next(iter(an_period_ds.data_vars))

    if target_mode == "analysis":
        return _finish(_encode_input(fc_period_ds), an_period_ds)

    if target_mode == "residual":
        fc_base = fc_period_ds[forecast_target_var]

        if "realization" in fc_base.dims:
            fc_base = fc_base.mean("realization")

        target_ds = (
            an_period_ds[analysis_target_var] - fc_base
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_period_ds), target_ds)

    if target_mode == "residual_realization":
        target_ds = (
            an_period_ds[analysis_target_var]
            - fc_period_ds[forecast_target_var]
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_period_ds), target_ds)

    if fc_clim is None or an_clim is None:
        raise ValueError(
            f"Climatologies are required for target_mode={target_mode!r}"
        )

    # Anomaly target modes

    fc_clim_for_period = select_clim_for_time(
        fc_clim,
        fc_period_ds[fc_period_ds.earthml.guessed_dims.time].values,
        clim_period,
    )

    an_clim_for_period = select_clim_for_time(
        an_clim,
        an_period_ds[an_period_ds.earthml.guessed_dims.time].values,
        clim_period,
    )

    fc_clim_for_period = fc_clim_for_period.chunk(
        safe_chunk_spec(fc_clim_for_period, fc_clim)
    )
    an_clim_for_period = an_clim_for_period.chunk(
        safe_chunk_spec(an_clim_for_period, an_clim)
    )

    fc_anom = (fc_period_ds - fc_clim_for_period).unify_chunks()

    if fc_anom.sizes.get(fc_anom.earthml.guessed_dims.time, 0) == 0:
        raise ValueError(
            "Climatology alignment removed every time sample. "
            f"Period={start} -> {end}; "
            f"forecast times={fc_period_ds[fc_anom.earthml.guessed_dims.time].values[:3]}; "
            f"climatology dims={fc_clim.dims}"
        )

    an_anom = (an_period_ds - an_clim_for_period).unify_chunks()

    if target_mode == "anomaly":
        return _finish(_encode_input(fc_anom), an_anom)

    if target_mode == "anomaly_residual":
        fc_anom_base = fc_anom[forecast_target_var]

        if "realization" in fc_anom_base.dims:
            fc_anom_base = fc_anom_base.mean("realization")

        target_anom_ds = (
            an_anom[analysis_target_var] - fc_anom_base
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_anom), target_anom_ds)

    if target_mode == "anomaly_residual_realization":
        target_anom_ds = (
            an_anom[analysis_target_var]
            - fc_anom[forecast_target_var]
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_anom), target_anom_ds)

    raise ValueError(f"Unsupported target_mode={target_mode!r}")


def make_train_test_datasets_for_leadtime(
    forecast_ds_path: str | Path | Sequence[str | Path],
    analysis_ds_path: str | Path,
    leadtime: float,
    leadtime_unit: LeadtimeUnit,
    train_start: str,
    train_end: str,
    val_start: str | None,
    val_end: str | None,
    test_start: str,
    test_end: str,
    target_mode: TargetMode = "analysis",
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    forecast_vars: Sequence[str] | None = None,
    analysis_vars: Sequence[str] | None = None,
    region: dict | None = None,
    dataset_kwargs: dict | None = None,
    temporal_evolution_encoding: tuple[int, ...] = (),
    climatology_encoding: bool = False,
    climatology_error_encoding: bool = False,
    seasonal_encoding: bool = False,
    ensemble_encoding: bool = False,
    spatial_encoding: bool = False,
    orography_encoding: bool = False,
    orography_ds: xr.Dataset | None = None,
    input_realization_avg: bool = False,
    interpolate_analysis: bool = True,
    materialize: bool = False,
    separate_training_by_init_period: ClimPeriod | None = None,
    defer_dataset_creation: bool = False,
    compute_climatologies: bool = False,
    lead_period_offset: int = 0,
    materialize_test: bool = True,
) -> LeadtimeDatasets:
    source_initialization_times: dict[str, np.ndarray] = {}

    dataset_kwargs = dataset_kwargs or {}

    lon = region["lon"] if region is not None else None
    lat = region["lat"] if region is not None else None

    forecast_paths = (
        [forecast_ds_path]
        if isinstance(forecast_ds_path, (str, Path))
        else list(forecast_ds_path)
    )

    if not forecast_paths:
        raise ValueError("forecast_ds_path cannot be empty")

    forecast_datasets = [
        open_zarr(path)
        for path in forecast_paths
    ]

    fc_ds = (
        forecast_datasets[0]
        if len(forecast_datasets) == 1
        else xr.merge(
            forecast_datasets,
            compat="equals",
            join="exact",
        )
    )

    an_ds = open_zarr(analysis_ds_path)

    if forecast_vars is not None:
        fc_ds = fc_ds[list(forecast_vars)]

    if analysis_vars is not None:
        an_ds = an_ds[list(analysis_vars)]

    if forecast_vars is None:
        if len(fc_ds.data_vars) != 1:
            raise ValueError(
                "forecast_vars is required for multivariable forecasts"
            )
        forecast_target_var = next(iter(fc_ds.data_vars))
    else:
        if not forecast_vars:
            raise ValueError("forecast_vars cannot be empty")
        forecast_target_var = forecast_vars[0]

    # Select region
    if lat is not None:
        fc_ds = fc_ds.sel(latitude=slice(*lat))
        an_ds = an_ds.sel(latitude=slice(*lat))
    if lon is not None:
        fc_ds = fc_ds.sel(longitude=slice(*lon))
        an_ds = an_ds.sel(longitude=slice(*lon))

    if (
        compute_climatologies
        or target_mode in {
            "anomaly",
            "anomaly_residual",
            "anomaly_residual_realization",
        }
        or climatology_encoding
        or climatology_error_encoding
    ):
        fc_clim_ds, an_clim_ds = extract_period_from_ds(
            fc_ds=fc_ds,
            an_ds=an_ds,
            start=train_start,
            end=train_end,
            leadtime=leadtime,
            leadtime_unit=leadtime_unit,
            lead_period_offset=lead_period_offset,
            interpolate_analysis=interpolate_analysis,
        )

        fc_time_dim = fc_ds.earthml.guessed_dims.time
        an_time_dim = an_ds.earthml.guessed_dims.time

        fc_clim = calculate_climatology(fc_clim_ds, fc_time_dim, clim_period)
        an_clim = calculate_climatology(an_clim_ds, an_time_dim, clim_period)

    else:
        fc_clim = None
        an_clim = None

    x_train, y_train = make_leadtime_pair(
        fc_ds=fc_ds,
        an_ds=an_ds,
        leadtime=leadtime,
        leadtime_unit=leadtime_unit,
        lead_period_offset=lead_period_offset,
        start=train_start,
        end=train_end,
        fc_clim=fc_clim,
        an_clim=an_clim,
        forecast_target_var=forecast_target_var,
        target_mode=target_mode,
        clim_period=clim_period,
        temporal_evolution_encoding=temporal_evolution_encoding,
        climatology_encoding=climatology_encoding,
        climatology_error_encoding=climatology_error_encoding,
        source_times_out=source_initialization_times,
        source_split="train",
        seasonal_encoding=seasonal_encoding,
        ensemble_encoding=ensemble_encoding,
        spatial_encoding=spatial_encoding,
        orography_encoding=orography_encoding,
        orography_ds=orography_ds,
        input_realization_avg=input_realization_avg,
        interpolate_analysis=interpolate_analysis,
        materialize=materialize,
    )

    x_train, y_train = drop_zero_valid_target_samples(
        x_train,
        y_train,
        label="train",
    )

    val_ds: XarrayDataset | XarrayPair | None = None
    if val_start is not None and val_end is not None:
        x_val, y_val = make_leadtime_pair(
            fc_ds=fc_ds,
            an_ds=an_ds,
            leadtime=leadtime,
            leadtime_unit=leadtime_unit,
            lead_period_offset=lead_period_offset,
            start=val_start,
            end=val_end,
            fc_clim=fc_clim,
            an_clim=an_clim,
            forecast_target_var=forecast_target_var,
            target_mode=target_mode,
            clim_period=clim_period,
            temporal_evolution_encoding=temporal_evolution_encoding,
            climatology_encoding=climatology_encoding,
            climatology_error_encoding=climatology_error_encoding,
            source_times_out=source_initialization_times,
            source_split="val",
            seasonal_encoding=seasonal_encoding,
            ensemble_encoding=ensemble_encoding,
            spatial_encoding=spatial_encoding,
            orography_encoding=orography_encoding,
            orography_ds=orography_ds,
            input_realization_avg=input_realization_avg,
            interpolate_analysis=interpolate_analysis,
            materialize=materialize,
        )

        x_val, y_val = drop_zero_valid_target_samples(
            x_val,
            y_val,
            label="validation",
        )

        if defer_dataset_creation or separate_training_by_init_period is not None:
            val_ds = {
                "x": x_val,
                "y": y_val,
            }
        else:
            val_ds = XarrayDataset(
                x_val,
                y_val,
                **dataset_kwargs,
            )

    x_test, y_test = make_leadtime_pair(
        fc_ds=fc_ds,
        an_ds=an_ds,
        leadtime=leadtime,
        leadtime_unit=leadtime_unit,
        lead_period_offset=lead_period_offset,
        start=test_start,
        end=test_end,
        fc_clim=fc_clim,
        an_clim=an_clim,
        forecast_target_var=forecast_target_var,
        target_mode=target_mode,
        clim_period=clim_period,
        temporal_evolution_encoding=temporal_evolution_encoding,
        climatology_encoding=climatology_encoding,
        climatology_error_encoding=climatology_error_encoding,
        source_times_out=source_initialization_times,
        source_split="test",
        seasonal_encoding=seasonal_encoding,
        ensemble_encoding=ensemble_encoding,
        spatial_encoding=spatial_encoding,
        orography_encoding=orography_encoding,
        orography_ds=orography_ds,
        input_realization_avg=input_realization_avg,
        interpolate_analysis=interpolate_analysis,
        materialize=materialize and materialize_test,
    )

    x_test, y_test = drop_zero_valid_target_samples(
        x_test,
        y_test,
        label="test",
    )

    if defer_dataset_creation or separate_training_by_init_period is not None:
        train_ds = {
            "x": x_train,
            "y": y_train,
        }

        test_ds = {
            "x": x_test,
            "y": y_test,
        }
    else:
        train_ds = XarrayDataset(
            x_train,
            y_train,
            **dataset_kwargs,
        )

        test_ds = XarrayDataset(
            x_test,
            y_test,
            **(
                dataset_kwargs
                | {"metadata_only": not materialize_test}
            ),
        )

    return {
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "x_clim": fc_clim,
        "y_clim": an_clim,
        "source_initialization_times": source_initialization_times,
    }


def drop_zero_valid_target_samples(
    x_ds: xr.Dataset,
    y_ds: xr.Dataset,
    *,
    time_dim: str | None = None,
    label: str = "dataset",
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Remove time samples for which every target value is non-finite.

    A sample is retained when at least one target variable contains at least
    one finite value across all non-time dimensions.
    """
    logger = get_logger()

    if time_dim is None:
        time_dim = y_ds.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(f"{label}: could not determine target time dimension")

    if time_dim not in y_ds.dims:
        raise ValueError(
            f"{label}: time dimension {time_dim!r} is not present in target"
        )

    valid_by_variable: list[xr.DataArray] = []

    for _name, da in y_ds.data_vars.items():
        if time_dim not in da.dims:
            continue

        reduce_dims = tuple(dim for dim in da.dims if dim != time_dim)

        finite = np.isfinite(da)

        if reduce_dims:
            finite = finite.any(dim=reduce_dims)

        valid_by_variable.append(finite)

    if not valid_by_variable:
        raise ValueError(
            f"{label}: no target variables contain time dimension {time_dim!r}"
        )

    valid_sample = valid_by_variable[0]
    for valid in valid_by_variable[1:]:
        valid_sample = valid_sample | valid

    # This is only a one-dimensional boolean vector over time.
    valid_sample = valid_sample.compute()

    keep_indices = np.flatnonzero(valid_sample.values)
    dropped_indices = np.flatnonzero(~valid_sample.values)

    if dropped_indices.size:
        dropped_times = y_ds[time_dim].values[dropped_indices]

        logger.print(
            f"{label}: dropping {dropped_indices.size} "
            f"zero-valid target samples out of "
            f"{y_ds.sizes[time_dim]}",
            level=logging.WARNING,
        )

        for index, timestamp in zip(
            dropped_indices,
            dropped_times,
            strict=False,
        ):
            logger.print(
                f"[yellow]  index={index}, time={timestamp}[/yellow]"
            )

    if keep_indices.size == 0:
        raise ValueError(
            f"{label}: every target sample has zero valid elements"
        )

    x_ds = x_ds.isel({time_dim: keep_indices})
    y_ds = y_ds.isel({time_dim: keep_indices})

    x_ds, y_ds = xr.align(
        x_ds,
        y_ds,
        join="exact",
    )

    return x_ds, y_ds

# ==========================================================
# Target representation transformations
# ==========================================================

def _target_physical_components(
    s: Settings,
    reference: xr.DataArray,
    input_ds: xr.Dataset,
    an_clim: xr.Dataset | None = None,
) -> tuple[xr.DataArray, ...]:
    """
    Return additive components mapping raw NN target space
    to physical forecast space.

    input_ds must be the preprocessed NN input dataset.
    For anomaly modes, its forecast variables are already anomalies.
    """

    components = []

    if s.target_mode in {
        "residual",
        "residual_realization",
        "anomaly_residual",
        "anomaly_residual_realization",
    }:
        fc = input_ds[s.var_fc]

        if s.target_mode in {
            "residual",
            "anomaly_residual",
        } and "realization" in fc.dims:
            fc = fc.mean("realization")

        fc = fc.chunk(
            safe_chunk_spec(fc, input_ds)
        )

        components.append(fc)

    if s.target_mode in {
        "anomaly",
        "anomaly_residual",
        "anomaly_residual_realization",
    }:
        if an_clim is None:
            raise ValueError(
                f"Analysis climatology is required for "
                f"target_mode={s.target_mode!r}"
            )

        time_dim = reference.earthml.guessed_dims.time

        if time_dim is None:
            raise ValueError(
                "Could not determine initialization time dimension"
            )

        an_clim_for_time = select_clim_for_time(
            an_clim,
            reference[time_dim].values,
            s.clim_period,
        )

        an_clim_for_time = an_clim_for_time.chunk(
            safe_chunk_spec(
                an_clim_for_time,
                an_clim,
            )
        )

        components.append(
            an_clim_for_time[s.var_an]
        )

    if s.target_mode not in {
        "analysis",
        "residual",
        "residual_realization",
        "anomaly",
        "anomaly_residual",
        "anomaly_residual_realization",
    }:
        raise ValueError(
            f"Unsupported target_mode={s.target_mode!r}"
        )

    return tuple(components)


def target_to_physical(
    s: Settings,
    target_ds: xr.Dataset,
    input_ds: xr.Dataset,
    an_clim: xr.Dataset | None = None,
) -> xr.Dataset:
    """Convert unnormalized NN target fields to physical fields."""

    result = target_ds[s.var_an]

    components = _target_physical_components(
        s=s,
        reference=result,
        input_ds=input_ds,
        an_clim=an_clim,
    )

    for component in components:
        result, component = xr.align(
            result,
            component,
            join="exact",
        )

        result = result + component

    return result.to_dataset(name=s.var_an)


def physical_to_target(
    s: Settings,
    physical_ds: xr.Dataset,
    input_ds: xr.Dataset,
    an_clim: xr.Dataset | None = None,
) -> xr.Dataset:
    """Convert physical fields to unnormalized NN target space."""

    result = physical_ds[s.var_an]

    components = _target_physical_components(
        s=s,
        reference=result,
        input_ds=input_ds,
        an_clim=an_clim,
    )

    for component in reversed(components):
        result, component = xr.align(
            result,
            component,
            join="exact",
        )

        result = result - component

    return result.to_dataset(name=s.var_an)


def neural_member_suffix(
    member: NeuralMember | None,
) -> str:
    if member is None:
        return ""

    seed, repeat = member

    return f"_seed{seed}_repeat{repeat}"

from typing import Sequence, Literal, TypeVar, cast

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from numcodecs import Blosc

from dask.diagnostics.progress import ProgressBar

from .settings import Settings
from .coords import ensure_time_coord, normalize_lon_range
from .definitions import (
    Leadtime,
    LeadtimeUnit,
    Region,
    TimeRangeSplit,
)


T_Xarray = TypeVar("T_Xarray", xr.DataArray, xr.Dataset)

# ======================================================
# Zarr
# ======================================================

def open_zarr(
    path: str | Path,
    chunks: dict[str, int] | str | None = "auto",
) -> xr.Dataset:
    ds = xr.open_zarr(path, consolidated=False)

    if chunks is None:
        return ds

    if isinstance(chunks, str):
        return ds.chunk(chunks)

    valid_chunks = {
        dim: size
        for dim, size in chunks.items()
        if dim in ds.dims
    }

    return ds.chunk(valid_chunks)

def open_zarr_var(
    path: str | Path,
    var: str,
    chunks: dict[str, int] | str | None = "auto",
) -> xr.DataArray:
    return open_zarr(path, chunks=chunks)[var]


def open_nc(
    path: str | Path,
    engine: Literal["netcdf4", "h5netcdf"] = "netcdf4",
) -> xr.Dataset | None:
    ds = xr.open_dataset(
        path,
        engine=engine,
        chunks={},
        decode_times=False,
    )

    if len(ds.data_vars) == 0:
        return None

    return ds

def open_nc_var(
    path: str | Path,
    var: str,
    engine: Literal["netcdf4", "h5netcdf"] = "netcdf4",
) -> xr.DataArray:
    ds = open_nc(path, engine)

    if ds is None:
        raise ValueError(f"No data variables found in {path}")

    return ds[var]


def safe_chunk_spec(
    ds: xr.Dataset | xr.DataArray,
    reference: xr.Dataset | xr.DataArray | None = None,
    max_bytes: int = 256 * 1024**2,
    default_chunks: dict[str, int] | None = None,
) -> dict[str, int]:
    sizes = ds.sizes

    if default_chunks is None:
        default_chunks = {
            "time": 64,
            "leadtime": 1,
            "latitude": 128,
            "longitude": 128,
        }

    def first_ref_chunk(dim: str) -> int | None:
        if reference is None:
            return None

        if isinstance(reference, xr.DataArray):
            if reference.chunks is None or dim not in reference.dims:
                return None
            axis = reference.get_axis_num(dim)
            return int(reference.chunks[axis][0])

        for var in reference.data_vars.values():
            if var.chunks is None or dim not in var.dims:
                continue
            axis = var.get_axis_num(dim)
            return int(var.chunks[axis][0])

        return None

    spec: dict[str, int] = {}

    for dim, size in sizes.items():
        ref_chunk = first_ref_chunk(dim)

        if ref_chunk is not None:
            chunk = ref_chunk
        else:
            chunk = default_chunks.get(dim, size)

        spec[dim] = min(int(chunk), int(size))

    if isinstance(ds, xr.Dataset):
        itemsize = max(v.dtype.itemsize for v in ds.data_vars.values())
    else:
        itemsize = ds.dtype.itemsize

    def chunk_bytes() -> int:
        n = 1
        for dim in sizes:
            n *= spec[dim]
        return n * itemsize

    while chunk_bytes() > max_bytes:
        dim = max(spec, key=spec.get)

        if spec[dim] <= 1:
            break

        spec[dim] = max(1, spec[dim] // 2)

    return spec

def save_zarr(
    ds: xr.Dataset,
    store: str | Path,
    chunks: dict[str, int] | None = None,
    compressor: object | None = None,
) -> xr.Dataset:
    if chunks is not None:
        ds = ds.chunk(chunks).unify_chunks()

    if compressor is None:
        compressor = Blosc(
            cname="zstd",
            clevel=3,
            shuffle=Blosc.BITSHUFFLE,
        )

    encoding = {
        name: {"compressors": compressor}
        for name in ds.data_vars
    }

    with ProgressBar():
        ds.to_zarr(
            store,
            mode="w",
            consolidated=False,
            zarr_format=2,
            align_chunks=True,
            encoding=encoding,
        )

    return ds

# ======================================================
# Selection and subset
# ======================================================

def select_time_range(
    s: Settings,
    time_range: tuple[str, str] | TimeRangeSplit,
) -> tuple[str, str]:
    """Resolve an experiment split into a start/end time range."""

    if time_range == "train":
        return s.train_start, s.train_end

    elif time_range == "val":
        return s.val_start, s.val_end

    elif time_range == "test":
        return s.test_start, s.test_end

    elif time_range == "train_val":
        return s.train_start, s.val_end

    elif time_range == "full":
        return s.train_start, s.test_end

    elif isinstance(time_range, tuple):
        return time_range

    else:
        raise ValueError(f"Invalid time_range={time_range!r}")

def get_and_subset_datasets(
    s: Settings,
    leadtime_units: LeadtimeUnit,
    lat_range: tuple[float, float] | None = None,
    lon_range: tuple[float, float] | None = None,
    time_range: tuple[str, str] | None = None,
    time_start: str | None = None,
    interpolate: bool = True,
    engine: Literal["netcdf", "zarr"] = "zarr",
    build_analysis: bool = True,
    coord_rename_fc: Sequence[Sequence[str]] | None = None,
    coord_rename_an: Sequence[Sequence[str]] | None = None,
    mlfc_path: str | Path | None = None,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset | None]:
    if engine == "zarr":
        open_engine = open_zarr
        open_engine_var = open_zarr_var
    elif engine == "netcdf":
        open_engine = open_nc
        open_engine_var = open_nc_var
    else:
        raise ValueError(f"Engine {engine} not supported, choose between [netcdf, zarr]")

    fc_da = open_engine_var(s.input_fc, s.var_fc)
    an_da = open_engine_var(s.input_an, s.var_an)

    if coord_rename_fc is not None:
        for rename_seq in coord_rename_fc:
            if len(list(rename_seq)) == 2:
                fc_da = fc_da.earthml.rename_dim_and_coord(rename_seq[0], rename_seq[1])
    if coord_rename_an is not None:
        for rename_seq in coord_rename_an:
            if len(list(rename_seq)) == 2:
                an_da = an_da.earthml.rename_dim_and_coord(rename_seq[0], rename_seq[1])

    time_dim = fc_da.earthml.guessed_dims.time
    leadtime_dim = fc_da.earthml.guessed_dims.leadtime
    lon_dim = fc_da.earthml.guessed_dims.longitude
    lat_dim = fc_da.earthml.guessed_dims.latitude

    if build_analysis:
        an_da = build_analysis_for_forecast_leadtimes(
            fc_all=fc_da,
            an_raw=an_da,
            leadtime_dim=leadtime_dim,
            leadtime_units=leadtime_units,
            lead_period_offset=s.lead_period_offset,
        )
    fc = subset_dataset(
        fc_da.to_dataset(name=s.var_file_fc),
        lat_range=lat_range,
        lon_range=lon_range,
        time_range=time_range,
        time_start=time_start,
    )

    an = subset_dataset(
        an_da.to_dataset(name=s.var_file_an),
        lat_range=lat_range,
        lon_range=lon_range,
        time_range=time_range,
        time_start=time_start,
    )

    # Regrid analysis into forecast
    if interpolate:
        an_lat_coord = an.earthml.guessed_coords.latitude
        an_lon_coord = an.earthml.guessed_coords.longitude

        if (
            an[an_lat_coord].ndim == 2
            and an[an_lon_coord].ndim == 2
        ):
            lat = fc[lat_dim].values
            lon = fc[lon_dim].values

            dlat = abs(float(lat[1] - lat[0]))
            dlon = abs(float(lon[1] - lon[0]))

            lat_sign = np.sign(float(lat[-1] - lat[0]))
            lon_sign = np.sign(float(lon[-1] - lon[0]))

            an = an.earthml.regrid_to_rectilinear(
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
                vars_to_regrid=list(an.data_vars),
                backend="xesmf",
            )

        else:
            an = an.interp(
                {
                    lat_dim: fc[lat_dim],
                    lon_dim: fc[lon_dim],
                }
            )

    if mlfc_path is not None:
        mlfc = open_engine(mlfc_path)

    else:
        ds_list: list[xr.Dataset] = []

        if s.output_mlfc_train.exists():
            ds = open_engine(s.output_mlfc_train)
            if ds is not None:
                ds_list.append(ds)

        if s.output_mlfc_val.exists():
            ds = open_engine(s.output_mlfc_val)
            if ds is not None:
                ds_list.append(ds)

        if s.output_mlfc_test.exists():
            ds = open_engine(s.output_mlfc_test)
            if ds is not None:
                ds_list.append(ds)

        mlfc = None

        if ds_list:
            mlfc = xr.concat(
                ds_list,
                dim=time_dim,
                coords="minimal",
                compat="equals",
                join="exact",
            )

    if mlfc is not None:
        mlfc = subset_dataset(
            mlfc,
            lat_range=lat_range,
            lon_range=lon_range,
            time_range=time_range,
            time_start=time_start,
        )

    # Normalize coords names
    fc = fc.earthml.normalize_dims_and_coords()
    an = an.earthml.normalize_dims_and_coords()
    mlfc = mlfc.earthml.normalize_dims_and_coords() if mlfc is not None else None

    return (fc, an, mlfc)


def subset_dataset(
    ds: xr.Dataset,
    *,
    lat_range: tuple[float, float] | None = None,
    lon_range: tuple[float, float] | None = None,
    time_range: tuple[str, str] | None = None,
    time_start: str | None = None,
    freq: str = "YS",
) -> xr.Dataset:
    time_start = (
        time_range[0]
        if time_start is None and time_range is not None
        else time_start
    )

    if time_start is not None:
        ds = ensure_time_coord(ds, start=time_start, freq=freq)

    selectors = {}

    if lat_range is not None:
        lat_dim = ds.earthml.guessed_dims.latitude

        if lat_dim in ds.coords and ds.sizes[lat_dim] > 0:
            lat_coord = ds[lat_dim]
            ascending = bool(lat_coord[0] < lat_coord[-1])

            selectors[lat_dim] = (
                slice(min(lat_range), max(lat_range))
                if ascending
                else slice(max(lat_range), min(lat_range))
            )

    if lon_range is not None:
        lon_dim = ds.earthml.guessed_dims.longitude

        if lon_dim in ds.coords and ds.sizes[lon_dim] > 0:
            lon_coord = ds[lon_dim]
            (lon0, lon1), wrap = normalize_lon_range(
                lon_range,
                lon_coord,
            )

            if wrap:
                mask = (lon_coord >= lon0) | (lon_coord <= lon1)
            else:
                mask = (lon_coord >= lon0) & (lon_coord <= lon1)

            ds = ds.where(mask, drop=True)

    time_dim = ds.earthml.guessed_dims.time

    if time_range is not None and time_dim in ds.coords:
        time_coord = ds[time_dim]

        if ds.sizes[time_dim] > 0:
            ascending = bool(time_coord[0] < time_coord[-1])

            start, end = time_range

            selectors[time_dim] = (
                slice(min(start, end), max(start, end))
                if ascending
                else slice(max(start, end), min(start, end))
            )

    return ds.sel(selectors)


def valid_times_from_init_times(
    init_times: xr.DataArray | pd.DatetimeIndex,
    lead: int,
    leadtime_units: LeadtimeUnit,
    lead_period_offset: int = -1,
) -> xr.DataArray:
    init_values = init_times.values if isinstance(init_times, xr.DataArray) else init_times

    valid_times = [
        pd.Timestamp(t) + pd.DateOffset(**{leadtime_units.value: lead + lead_period_offset})
        for t in init_values
    ]

    return xr.DataArray(
        valid_times,
        dims="time",
        coords={"time": init_values},
    )

def select_target_for_lead(
    an: xr.DataArray | xr.Dataset,
    lead: int,
    leadtime_units: LeadtimeUnit,
    fc: xr.DataArray | xr.Dataset | None = None,
    start: str | None = None,
    end: str | None = None,
    lead_period_offset: int = -1,
) -> T_Xarray:
    """Select analysis/an targets matching init time + lead."""

    if fc is not None:
        init_times = fc.time
    else:
        if start is None and end is None:
            raise ValueError("Pass either fc or start/end dates.")

        init_times = an.sel(time=slice(start, end)).time

    valid_times = valid_times_from_init_times(
        init_times,
        lead,
        leadtime_units=leadtime_units,
        lead_period_offset=lead_period_offset,
    )

    target_match = an.sel(time=valid_times.values)

    target_match = target_match.assign_coords(time=valid_times.time.values)

    return cast(T_Xarray, target_match)

def select_leadtimes(
    s: Settings,
    wanted_leadtimes: Sequence[int] | None = None,
) -> Sequence[int]:
    """Resolve and validate requested experiment leadtimes."""

    selected_leadtimes = (
        s.leadtimes
        if wanted_leadtimes is None
        else wanted_leadtimes
    )

    missing_leadtimes = (
        set(selected_leadtimes) - set(s.leadtimes)
    )

    if missing_leadtimes:
        raise ValueError(
            f"Requested leadtimes {sorted(missing_leadtimes)} "
            f"are not available. "
            f"Available leadtimes: {list(s.leadtimes)}"
        )

    return selected_leadtimes


def valid_times_from_forecast(
    fc: xr.DataArray | xr.Dataset,
    lead: int,
    leadtime_units: LeadtimeUnit,
    lead_period_offset: int = -1,
) -> xr.DataArray:
    return valid_times_from_init_times(
        init_times=fc.time,
        lead=lead,
        leadtime_units=leadtime_units,
        lead_period_offset=lead_period_offset,
    )

def common_time_range(
    fc: xr.DataArray | xr.Dataset,
    an: xr.DataArray | xr.Dataset,
    max_lead: int,
    leadtime_units: LeadtimeUnit,
    lead_period_offset: int = -1,
) -> T_Xarray:
    """Drop forecast initializations whose verifying an time is unavailable."""
    valid_times = valid_times_from_forecast(
        fc=fc,
        lead=max_lead,
        leadtime_units=leadtime_units,
        lead_period_offset=lead_period_offset,
    )
    available_an_times = set(pd.to_datetime(an.time.values))
    keep = [pd.Timestamp(t.item()) in available_an_times for t in valid_times.values]

    return cast(T_Xarray, fc.isel(time=keep))


def get_valid_spatial_range(
    s: Settings,
) -> tuple[
    tuple[float, float] | None,
    tuple[float, float] | None,
]:
    """Return the latitude and longitude bounds of an experiment."""

    lat_range, lon_range = (
        list(s.region.values())
        if s.region is not None
        else (None, None)
    )

    return lat_range, lon_range

# ======================================================
# Build analysis
# ======================================================

def build_analysis_for_forecast_leadtimes(
    fc_all: xr.DataArray,
    an_raw: xr.DataArray,
    leadtime_dim: str,
    leadtime_units: LeadtimeUnit,
    lead_period_offset: int = -1,
) -> xr.DataArray:
    """
    Build an analysis dataset aligned with each forecast lead time.

    For every lead time in ``fc_all``, this function selects the
    corresponding analysis targets from ``an_raw`` using
    ``select_target_for_lead`` and returns a single DataArray with
    ``leadtime_dim`` as an explicit dimension.

    The resulting array can be used for verification, climatology
    computation, or training workflows that require analysis fields
    aligned with forecast lead times.

    Parameters
    ----------
    fc_all : xr.DataArray
        Forecast dataset containing a lead-time dimension.
    an_raw : xr.DataArray
        Analysis dataset from which target values are selected.
    leadtime_dim : str
        Name of the lead-time dimension.
    lead_period_offset: int
        The monthly offset for forecast leadtime naming convention.

    Returns
    -------
    xr.DataArray
        Analysis targets indexed by lead time, with dimensions
        matching the forecast-valid times for each lead.
    """
    out: list[xr.DataArray] = []

    for lead in fc_all[leadtime_dim].values:
        lead = int(lead)

        fc = fc_all.sel({leadtime_dim: lead})
        fc = common_time_range(
            fc=fc,
            an=an_raw,
            max_lead=lead,
            leadtime_units=leadtime_units,
            lead_period_offset=lead_period_offset,
        )

        an = select_target_for_lead(
            an=an_raw,
            lead=lead,
            fc=fc,
            leadtime_units=leadtime_units,
            lead_period_offset=lead_period_offset,
        )

        if leadtime_dim in an.dims:
            an = an.squeeze(leadtime_dim, drop=True)

        an = an.expand_dims({leadtime_dim: [lead]})
        out.append(an)

    return xr.concat(
        out,
        dim=leadtime_dim,
        coords="minimal",
        compat="override",
        join="inner",
        combine_attrs="override",
    )

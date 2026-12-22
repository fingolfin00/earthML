from collections.abc import Sequence
from typing import Literal, cast

import hashlib

import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from .datasets import (
    T_Xarray,
    get_and_subset_datasets,
    open_zarr_var,
    safe_chunk_spec,
    save_zarr,
    subset_dataset,
)
from .definitions import ClimPeriod, LeadtimeUnit
from .settings import Settings


def stack_hour_clim(
    da: xr.DataArray,
    clim_period: ClimPeriod = ClimPeriod.MONTH,
) -> xr.DataArray:
    if clim_period == ClimPeriod.DAYOFYEAR_HOUR:
        dims = ("dayofyear", "hour")
        new_dim = "dayofyear_hour"
        formatter = lambda d, h: f"{int(d):03d}_{int(h):02d}"
    elif clim_period == ClimPeriod.DAY_HOUR:
        dims = ("day", "hour")
        new_dim = "day_hour"
        formatter = lambda d, h: f"{int(d):02d}_{int(h):02d}"
    elif clim_period == ClimPeriod.MONTH_HOUR:
        dims = ("month", "hour")
        new_dim = "month_hour"
        formatter = lambda m, h: f"{int(m):02d}_{int(h):02d}"
    else:
        return da

    if not set(dims) <= set(da.dims):
        return da

    zero_dims = {d: s for d, s in da.sizes.items() if s == 0}
    if zero_dims:
        raise ValueError(
            f"Cannot stack climatology with empty dimension(s): {zero_dims}. "
            f"Full sizes: {dict(da.sizes)}"
        )

    other_dims = [d for d in da.dims if d not in dims]
    da = da.transpose(*other_dims, *dims)

    # Make the two small climatology dims single chunks before reshape.
    da = da.chunk({dims[0]: -1, dims[1]: -1})

    da = da.stack({new_dim: dims}, create_index=False)

    vals0 = da[dims[0]].values
    vals1 = da[dims[1]].values

    da = da.assign_coords({
        new_dim: [
            formatter(v0, v1)
            for v0, v1 in zip(vals0, vals1, strict=False)
        ]
    })

    return da.drop_vars(dims, errors="ignore")


def clim_group_dims(clim_period: ClimPeriod = ClimPeriod.MONTH) -> tuple[str, ...]:
    if clim_period == "dayofyear_hour":
        return ("dayofyear", "hour")
    if clim_period == "day_hour":
        return ("day", "hour")
    if clim_period == "month_hour":
        return ("month", "hour")
    return (clim_period,)

def groupby_period(
    da: xr.DataArray,
    time_dim: str,
    clim_period: ClimPeriod = ClimPeriod.MONTH,
):
    if clim_period == "dayofyear_hour":
        return da.assign_coords(
            dayofyear_hour=(
                time_dim,
                da[time_dim].dt.dayofyear.astype(str).str.zfill(3).data
                + "_"
                + da[time_dim].dt.hour.astype(str).str.zfill(2).data
            )
        ).groupby("dayofyear_hour")

    if clim_period == "day_hour":
        return da.assign_coords(
            day_hour=(
                time_dim,
                da[time_dim].dt.day.astype(str).str.zfill(2).data
                + "_"
                + da[time_dim].dt.hour.astype(str).str.zfill(2).data
            )
        ).groupby("day_hour")

    if clim_period == "month_hour":
        return da.assign_coords(
            month_hour=(
                time_dim,
                da[time_dim].dt.month.astype(str).str.zfill(2).data
                + "_"
                + da[time_dim].dt.hour.astype(str).str.zfill(2).data
            )
        ).groupby("month_hour")

    return da.groupby(f"{time_dim}.{clim_period}")


def calculate_climatology(
    da: xr.DataArray | xr.Dataset,
    time_dim: str = "time",
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    rolling_window: int | None = None,
    rolling_center: bool = True,
    rolling_min_periods: int = 1,
    check_group_counts: bool = True,
) -> T_Xarray:
    if clim_period in ("dayofyear_hour", "day_hour", "month_hour"):
        if clim_period == "dayofyear_hour":
            group_period = "dayofyear"
        elif clim_period == "day_hour":
            group_period = "day"
        else:
            group_period = "month"

        da = da.assign_coords(
            {
                group_period: getattr(da[time_dim].dt, group_period),
                "hour": da[time_dim].dt.hour,
            }
        )

        if time_dim not in da.dims:
            raise ValueError(
                f"Cannot calculate climatology: "
                f"time dimension {time_dim!r} not found. "
                f"dims={dict(da.sizes)}"
            )

        if da.sizes[time_dim] == 0:
            raise ValueError(
                f"Cannot calculate climatology: "
                f"time dimension {time_dim!r} is empty."
            )

        count_summary = None

        if check_group_counts:
            time_groups = da[time_dim].assign_coords(
                {
                    group_period: getattr(da[time_dim].dt, group_period),
                    "hour": da[time_dim].dt.hour,
                }
            )

            counts = time_groups.groupby([group_period, "hour"]).count()

            count_summary = _group_count_summary(
                counts,
                group_dims=(group_period, "hour"),
            )

        clim = da.groupby([group_period, "hour"]).mean(time_dim)

        if count_summary is not None:
            clim.attrs["climatology_group_counts"] = count_summary

        clim = clim.chunk({group_period: -1})

        if rolling_window is not None:
            if rolling_window > clim.sizes[group_period]:
                raise ValueError(
                    f"rolling_window={rolling_window} is larger than "
                    f"{group_period} size={clim.sizes[group_period]} "
                    f"for clim_period={clim_period}"
                )

            clim = clim.rolling(
                {group_period: rolling_window},
                center=rolling_center,
                min_periods=rolling_min_periods,
            ).mean()

        return cast(T_Xarray, clim)

    count_summary = None

    if check_group_counts:
        counts = da[time_dim].groupby(f"{time_dim}.{clim_period}").count()
        counts = counts.compute() if hasattr(counts.data, "compute") else counts

        count_summary = {
            "sizes": dict(counts.sizes),
            "min_count": int(counts.min()),
            "max_count": int(counts.max()),
        }

    clim = da.groupby(f"{time_dim}.{clim_period}").mean(time_dim)

    if count_summary is not None:
        clim.attrs["climatology_group_counts"] = count_summary

    if rolling_window is not None:
        if rolling_window > clim.sizes[clim_period]:
            raise ValueError(
                f"rolling_window={rolling_window} is larger than "
                f"{clim_period} size={clim.sizes[clim_period]}"
            )

        clim = clim.rolling(
            {clim_period: rolling_window},
            center=rolling_center,
            min_periods=rolling_min_periods,
        ).mean()

    return cast(T_Xarray, clim)


def _select_climatology_times(
    da: T_Xarray,
    times: pd.DatetimeIndex,
    label: str,
) -> T_Xarray:
    time_dim = da.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(
            f"Could not determine {label} time dimension."
        )

    available_times = pd.DatetimeIndex(
        da[time_dim].values
    )

    missing_times = times.difference(available_times)

    if len(missing_times) > 0:
        raise ValueError(
            f"{label} is missing {len(missing_times)} "
            "initialization timestamps required for "
            "the requested climatology. "
            f"First missing timestamp: {missing_times[0]}"
        )

    return da.sel(
        {time_dim: times.values}
    )


def calculate_save_and_subset_climatologies(
    s: Settings,
    leadtime_units: LeadtimeUnit,
    force: bool = False,
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    rolling_window: int | None = None,
    rolling_center: bool = True,
    rolling_min_periods: int = 1,
    lat_range: tuple[float, float] | None = None,
    lon_range: tuple[float, float] | None = None,
    time_range: tuple[str, str] | None = None,
    time_start: str | None = None,
    interpolate: bool = True,
    engine: Literal["netcdf", "zarr"] = "zarr",
    build_analysis: bool = True,
    coord_rename_fc: Sequence[Sequence[str]] | None = None,
    coord_rename_an: Sequence[Sequence[str]] | None = None,
    include_mlfc: bool = True,
    climatology_times: pd.DatetimeIndex | np.ndarray | None = None,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset | None]:
    clim_time_range = time_range or (s.train_start, s.train_end)
    region_label = s.region_name or "global"

    start_label = pd.Timestamp(clim_time_range[0]).strftime("%Y%m%dT%H%M%S")
    end_label = pd.Timestamp(clim_time_range[1]).strftime("%Y%m%dT%H%M%S")

    clim_label = f"{clim_period}_{start_label}_{end_label}"

    # Include explicit initialization coverage in the cache identity
    if climatology_times is not None:

        climatology_times = (
            pd.DatetimeIndex(climatology_times)
            .as_unit("ns")
            .unique()
            .sort_values()
        )

        if climatology_times.empty:
            raise ValueError(
                "Climatology timestamp selection is empty."
            )

        if climatology_times.hasnans:
            raise ValueError(
                "Climatology timestamp selection contains NaT."
            )

        times_hash = hashlib.sha256(
            climatology_times.asi8.astype("<i8").tobytes()
        ).hexdigest()[:16]

        clim_label += (
            f"_nt{len(climatology_times)}"
            f"_th{times_hash}"
        )

    if rolling_window is not None:
        clim_label += (
            f"_rw{rolling_window}"
            f"_rc{int(rolling_center)}"
            f"_rm{rolling_min_periods}"
        )

    # Original forecast climatology
    fc_path = s.input_fc
    fc_clim_path = (
        s.input_clim_dir
        / (
            f"{s.model_fc}_{s.var_fc}_{region_label}_"
            f"{clim_label}_climatology.zarr"
        )
    )

    # Analysis climatology
    an_path = s.input_an
    an_clim_path = (
        s.input_clim_dir
        / (
            f"{s.model_an}_{s.var_an}_{region_label}_"
            f"{clim_label}_climatology.zarr"
        )
    )

    if not fc_path.exists():
        raise FileNotFoundError(f"Couldn't find forecast dataset {fc_path}")
    if not an_path.exists():
        raise FileNotFoundError(f"Couldn't find analysis dataset {an_path}")

    # Corrected forecast climatology
    mlfc_clim_path = (
        s.output_clim_dir
        / f"corrected_{clim_label}_climatology.zarr"
    )

    has_mlfc = include_mlfc and any(
        path.exists()
        for path in (
            s.output_mlfc_train,
            s.output_mlfc_val,
            s.output_mlfc_test,
        )
    )

    s.make_dirs()

    need_base_clim = (
        force
        or not fc_clim_path.exists()
        or not an_clim_path.exists()
    )

    need_mlfc_clim = has_mlfc and (
        force
        or not mlfc_clim_path.exists()
    )

    need_input_data = need_base_clim or need_mlfc_clim

    mlfc = None
    if need_input_data:
        fc, an, mlfc = get_and_subset_datasets(
            s,
            leadtime_units=leadtime_units,
            lat_range=lat_range,
            lon_range=lon_range,
            time_range=clim_time_range,
            time_start=time_start,
            interpolate=interpolate,
            engine=engine,
            build_analysis=build_analysis,
            coord_rename_fc=coord_rename_fc,
            coord_rename_an=coord_rename_an,
        )

        fc = fc[s.var_file_fc]
        an = an[s.var_file_an]

        if climatology_times is not None:

            fc = _select_climatology_times(
                fc,
                climatology_times,
                label="FC",
            )

            an = _select_climatology_times(
                an,
                climatology_times,
                label="AN",
            )

            if has_mlfc and mlfc is not None:
                mlfc = _select_climatology_times(
                    mlfc,
                    climatology_times,
                    label="MLFC",
                )

            print(
                "Selected initialization timestamps for climatology:",
                len(climatology_times),
            )

    mlfc_clim = None
    if has_mlfc:
        if need_mlfc_clim:
            if mlfc is None:
                raise ValueError(
                    "Corrected forecast datasets exist "
                    "but could not be loaded."
                )

            time_dim = mlfc.earthml.guessed_dims.time

            if time_dim is None:
                raise ValueError(
                    "Could not determine MLFC time dimension."
                )

            if mlfc.sizes[time_dim] == 0:
                raise ValueError(
                    "No MLFC samples available for the requested "
                    f"climatology period: {clim_time_range}"
                )

            # Ensure MLFC covers the same initialization times as FC
            fc_time_dim = fc.earthml.guessed_dims.time

            fc_times = pd.DatetimeIndex(
                fc[fc_time_dim].values
            )

            mlfc = _select_climatology_times(
                mlfc,
                fc_times,
                label="MLFC",
            )

            print(
                "Save ML-corrected forecast climatology to:",
                mlfc_clim_path.name,
            )

            with ProgressBar():
                mlfc_clim = calculate_climatology(
                    mlfc[s.var_fc],
                    time_dim=time_dim,
                    clim_period=clim_period,
                    rolling_window=rolling_window,
                    rolling_center=rolling_center,
                    rolling_min_periods=rolling_min_periods,
                ).compute()

            mlfc_clim_ds = mlfc_clim.to_dataset(
                name=s.var_file_fc
            )

            mlfc_clim_ds = save_zarr(
                mlfc_clim_ds,
                mlfc_clim_path,
                safe_chunk_spec(
                    mlfc_clim_ds,
                    mlfc.unify_chunks(),
                ),
            )

            mlfc_clim = mlfc_clim_ds[s.var_file_fc]

        else:
            mlfc_clim = open_zarr_var(
                mlfc_clim_path,
                s.var_file_fc,
            )

    else:
        print("Skipping ML-corrected forecast climatology")

    if need_base_clim:
        print("Save original forecast climatology to:", fc_clim_path.name)

        fc_train = subset_dataset(
            fc,
            time_range=clim_time_range,
        )

        with ProgressBar():
            print("Calculate original forecast climatology")
            fc_clim = calculate_climatology(
                fc_train,
                time_dim=fc_train.earthml.guessed_dims.time,
                clim_period=clim_period,
                rolling_window=rolling_window,
                rolling_center=rolling_center,
                rolling_min_periods=rolling_min_periods,
            ).compute()

        fc_clim_ds = fc_clim.to_dataset(name=s.var_file_fc)
        fc_clim_ds = save_zarr(
            fc_clim_ds,
            fc_clim_path,
            safe_chunk_spec(fc_clim_ds, fc_train.to_dataset(name=s.var_file_fc).unify_chunks()),
        )
        fc_clim = fc_clim_ds[s.var_fc]

        print("Save analysis climatology to:", an_clim_path.name)

        an_train = subset_dataset(
            an,
            time_range=clim_time_range,
        )

        with ProgressBar():
            print("Calculate analysis climatology")
            an_clim = calculate_climatology(
                an_train,
                time_dim=an_train.earthml.guessed_dims.time,
                clim_period=clim_period,
                rolling_window=rolling_window,
                rolling_center=rolling_center,
                rolling_min_periods=rolling_min_periods,
            ).compute()

        an_clim_ds = an_clim.to_dataset(name=s.var_file_an)
        an_clim_ds = save_zarr(
            an_clim_ds,
            an_clim_path,
            safe_chunk_spec(an_clim_ds, an_train.to_dataset(name=s.var_file_an).unify_chunks()),
        )
        an_clim = an_clim_ds[s.var_an]

    else:
        fc_clim = open_zarr_var(fc_clim_path, s.var_file_fc)
        an_clim = open_zarr_var(an_clim_path, s.var_file_an)

    fc_clim = fc_clim.earthml.normalize_dims_and_coords()
    an_clim = an_clim.earthml.normalize_dims_and_coords()
    mlfc_clim = mlfc_clim.earthml.normalize_dims_and_coords() if mlfc_clim is not None else None

    return (
        subset_dataset(
            fc_clim.to_dataset(name=s.var_file_fc),
            lat_range=lat_range,
            lon_range=lon_range,
            time_range=None,
            time_start=time_start,
        ),
        subset_dataset(
            an_clim.to_dataset(name=s.var_file_an),
            lat_range=lat_range,
            lon_range=lon_range,
            time_range=None,
            time_start=time_start,
        ),
        subset_dataset(
            mlfc_clim.to_dataset(name=s.var_file_fc),
            lat_range=lat_range,
            lon_range=lon_range,
            time_range=None,
            time_start=time_start,
        ) if mlfc_clim is not None else None,
    )


def select_clim_for_time(
    clim: xr.Dataset,
    times,
    clim_period: ClimPeriod,
    time_dim: str = "time",
) -> xr.Dataset:
    times = pd.DatetimeIndex(times)

    if clim_period == "month":
        return clim.sel(
            month=xr.DataArray(
                times.month,
                dims=time_dim,
                coords={time_dim: times},
            )
        )

    if clim_period == "dayofyear":
        return clim.sel(
            dayofyear=xr.DataArray(
                times.dayofyear,
                dims=time_dim,
                coords={time_dim: times},
            )
        )

    if clim_period == "day":
        return clim.sel(
            day=xr.DataArray(
                times.day,
                dims=time_dim,
                coords={time_dim: times},
            )
        )

    if clim_period == "hour":
        return clim.sel(
            hour=xr.DataArray(
                times.hour,
                dims=time_dim,
                coords={time_dim: times},
            )
        )

    if clim_period in {"dayofyear_hour", "day_hour", "month_hour"}:
        if clim_period == "dayofyear_hour":
            group_period = "dayofyear"
            group_values = times.dayofyear
        elif clim_period == "day_hour":
            group_period = "day"
            group_values = times.day
        else:
            group_period = "month"
            group_values = times.month

        return clim.sel(
            {
                group_period: xr.DataArray(
                    group_values,
                    dims=time_dim,
                    coords={time_dim: times},
                ),
                "hour": xr.DataArray(
                    times.hour,
                    dims=time_dim,
                    coords={time_dim: times},
                ),
            }
        )

    raise ValueError(f"Unsupported clim_period={clim_period!r}")


def _group_count_summary(counts: xr.DataArray, group_dims: tuple[str, ...]) -> dict:
    counts_1d = counts.isel(
        {dim: 0 for dim in counts.dims if dim not in group_dims}
    ).compute()

    max_count = int(counts_1d.max())
    min_count = int(counts_1d.min())

    summary = {
        "min_count": min_count,
        "max_count": max_count,
        "sizes": dict(counts_1d.sizes),
    }

    bad = counts_1d.where(counts_1d != max_count, drop=True)

    if bad.size:
        bad_groups = []

        for count_value in np.unique(bad.values[np.isfinite(bad.values)]):
            subset = bad.where(bad == count_value, drop=True)

            bad_groups.append(
                {
                    "count": int(count_value),
                    **{
                        dim: subset[dim].values.tolist()
                        for dim in group_dims
                        if dim in subset.coords
                    },
                }
            )

        summary["low_count_groups"] = bad_groups

    return summary

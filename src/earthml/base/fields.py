from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from .climatology import (
    calculate_save_and_subset_climatologies,
    groupby_period,
    select_clim_for_time,
    stack_hour_clim,
)
from .datasets import (
    get_and_subset_datasets,
    get_valid_spatial_range,
    select_leadtimes,
    select_time_range,
)
from .definitions import (
    ClimPeriod,
    FieldName,
    LeadtimeUnit,
    TimeRangeSplit,
)
from .settings import Settings


@dataclass
class Fields:
    input: xr.DataArray
    target: xr.DataArray
    corrected: xr.DataArray | None = None
    baseline: xr.DataArray | None = None

    # -------------------------------------------------------------
    # Derived fields
    # -------------------------------------------------------------

    @property
    def reference_baseline(self) -> xr.DataArray:
        return (
            self.baseline
            if self.baseline is not None
            else self.input
        )

    @property
    def input_error(self) -> xr.DataArray:
        return self.reference_baseline - self.target

    @property
    def corrected_error(self) -> xr.DataArray | None:
        if self.corrected is None:
            return None

        return self.corrected - self.target

    @property
    def ideal_correction(self) -> xr.DataArray:
        return self.target - self.reference_baseline

    @property
    def correction(self) -> xr.DataArray | None:
        if self.corrected is None:
            return None

        return self.corrected - self.reference_baseline

    @property
    def input_squared_error(self) -> xr.DataArray:
        return self.input_error ** 2

    @property
    def corrected_squared_error(self) -> xr.DataArray | None:
        error = self.corrected_error
        return None if error is None else error ** 2

    @property
    def squared_error_improvement(self) -> xr.DataArray | None:
        error = self.corrected_squared_error

        return (
            None
            if error is None
            else error - self.input_squared_error
        )

    # -------------------------------------------------------------
    # Aggregation
    # -------------------------------------------------------------

    @staticmethod
    def mean_absolute_correction(
        samples: Sequence["Fields"],
        sign: Literal["all", "positive", "negative"] = "all",
    ) -> xr.DataArray | None:
        corrections = [
            correction
            for fields in samples
            if (correction := fields.correction) is not None
        ]

        if not corrections:
            return None

        stacked = xr.concat(
            corrections,
            dim="sample",
            join="exact",
        )

        if sign == "positive":
            stacked = stacked.clip(min=0)

        elif sign == "negative":
            stacked = stacked.clip(max=0)

        elif sign != "all":
            raise ValueError(f"Unsupported sign={sign!r}")

        return np.abs(stacked).mean(
            "sample",
            skipna=True,
        )

    @staticmethod
    def mean_absolute_positive_correction(
        samples: Sequence["Fields"],
    ) -> xr.DataArray | None:
        return Fields.mean_absolute_correction(
            samples,
            sign="positive",
        )

    @staticmethod
    def mean_absolute_negative_correction(
        samples: Sequence["Fields"],
    ) -> xr.DataArray | None:
        return Fields.mean_absolute_correction(
            samples,
            sign="negative",
        )

    # -------------------------------------------------------------
    # Methods
    # -------------------------------------------------------------

    def get(self, name: FieldName) -> xr.DataArray | None:
        if name == "baseline":
            return self.reference_baseline

        return getattr(self, name)

    def sel(self, **indexers) -> "Fields":
        return Fields(
            input=self.input.sel(**indexers),
            target=self.target.sel(**indexers),
            corrected=(
                self.corrected.sel(**indexers)
                if self.corrected is not None
                else None
            ),
            baseline=(
                self.baseline.sel(**indexers)
                if self.baseline is not None
                else None
            ),
        )

    def isel(self, **indexers) -> "Fields":
        return Fields(
            input=self.input.isel(indexers),
            target=self.target.isel(indexers),
            corrected=(
                self.corrected.isel(indexers)
                if self.corrected is not None
                else None
            ),
            baseline=(
                self.baseline.isel(indexers)
                if self.baseline is not None
                else None
            ),
        )

    def squeeze(self) -> "Fields":
        return Fields(
            input=self.input.squeeze(drop=True),
            target=self.target.squeeze(drop=True),
            corrected=(
                self.corrected.squeeze(drop=True)
                if self.corrected is not None
                else None
            ),
            baseline=(
                self.baseline.squeeze(drop=True)
                if self.baseline is not None
                else None
            ),
        )

# ======================================================
# Physical fields
# ======================================================

def get_physical_fields(
    s: Settings,
    time_range: tuple[str, str] | TimeRangeSplit,
    wanted_leadtimes: Sequence[int] | None = None,
    wanted_times: Sequence[str] | None = None,
    inference_period: TimeRangeSplit | tuple[str, str] | None = None,
    interpolate: bool = True,
    build_analysis: bool = True,
) -> Fields:
    """Load physical forecast, analysis and corrected forecast fields."""

    valid_time_range = select_time_range(s, time_range)

    valid_lat_range, valid_lon_range = get_valid_spatial_range(s)

    # ------------------------------------------------------
    # Select correct MLFC path
    # ------------------------------------------------------

    mlfc_path = None

    if inference_period is not None:
        inference_period = select_time_range(
            s,
            inference_period,
        )

        requested_start, requested_end = map(
            pd.Timestamp,
            valid_time_range,
        )

        inference_start, inference_end = map(
            pd.Timestamp,
            inference_period,
        )

        if not (
            inference_start <= requested_start
            and requested_end <= inference_end
        ):
            raise ValueError(
                "Requested time range is not covered by the "
                "inference period:\n"
                f"  Requested: {valid_time_range}\n"
                f"  Inference: {inference_period}"
            )

        inference_start_str, inference_end_str = inference_period

        mlfc_path = (
            s.exp_dir
            / "inference"
            / f"{inference_start_str}_{inference_end_str}"
            / "test_corrected.zarr"
        )

        if not mlfc_path.exists():
            raise FileNotFoundError(
                f"Inference results not found: {mlfc_path}"
            )

    # ------------------------------------------------------
    # Obtain fields
    # ------------------------------------------------------

    fc, an, mlfc = get_and_subset_datasets(
        s,
        leadtime_units=LeadtimeUnit(s.leadtime_unit),
        lat_range=valid_lat_range,
        lon_range=valid_lon_range,
        time_range=valid_time_range,
        interpolate=interpolate,
        build_analysis=build_analysis,
        mlfc_path=mlfc_path,
    )

    if mlfc is not None:
        mlfc = mlfc.assign_coords(
            leadtime=s.leadtimes
        )

    fields = Fields(
        input=fc[s.var_fc],
        target=an[s.var_an],
        corrected=(
            mlfc[s.var_fc]
            if mlfc is not None
            else None
        ),
    )

    # ------------------------------------------------------
    # Leadtime selection
    # ------------------------------------------------------

    leadtime_dim = fields.input.earthml.guessed_dims.leadtime

    if leadtime_dim is None:
        raise ValueError(
            "Could not determine forecast leadtime dimension."
        )

    selected_leadtimes = select_leadtimes(
        s,
        wanted_leadtimes=wanted_leadtimes,
    )

    fields = fields.sel(
        **{leadtime_dim: selected_leadtimes}
    )

    # ------------------------------------------------------
    # Initialization time selection
    # ------------------------------------------------------

    time_dim = fields.input.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(
            "Could not determine forecast time dimension."
        )

    if wanted_times is not None:
        requested_times = pd.to_datetime(wanted_times)

        available_times = pd.DatetimeIndex(
            fields.input[time_dim].values
        )

        missing_times = requested_times[
            ~requested_times.isin(available_times)
        ]

        if len(missing_times) > 0:
            print(
                "WARNING: requested initialization times not available: "
                f"{list(missing_times)}"
            )

        selected_times = requested_times[
            requested_times.isin(available_times)
        ]

        fields = fields.sel(
            **{time_dim: selected_times}
        )

    return fields


def get_physical_climatological_baseline(
    s: Settings,
    fields: Fields,
    clim_time_range: tuple[str, str] | TimeRangeSplit = "train",
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    clim_rolling_window: int | None = None,
    interpolate: bool = True,
    recalculate_climatology: bool = False,
    build_analysis: bool = True,
    climatology_times: pd.DatetimeIndex | None = None,
) -> xr.DataArray:
    """Conventional climatological bias correction in physical space"""

    valid_clim_time_range = select_time_range(
        s,
        clim_time_range,
    )

    valid_lat_range, valid_lon_range = get_valid_spatial_range(s)

    fc_clim, an_clim, _ = (
        calculate_save_and_subset_climatologies(
            s,
            leadtime_units=LeadtimeUnit(s.leadtime_unit),
            force=recalculate_climatology,
            clim_period=clim_period,
            rolling_window=clim_rolling_window,
            rolling_center=True,
            rolling_min_periods=1,
            lat_range=valid_lat_range,
            lon_range=valid_lon_range,
            time_range=valid_clim_time_range,
            interpolate=interpolate,
            build_analysis=build_analysis,
            include_mlfc=False,
            climatology_times=climatology_times,
        )
    )

    fc = fields.input

    time_dim = fc.earthml.guessed_dims.time
    leadtime_dim = fc.earthml.guessed_dims.leadtime

    if time_dim is None or leadtime_dim is None:
        raise ValueError(
            "Cannot identify time or leadtime dimension"
        )

    leadtimes = fc[leadtime_dim].values
    times = fc[time_dim].values

    fc_clim = fc_clim.sel({
        leadtime_dim: leadtimes,
    })

    an_clim = an_clim.sel({
        leadtime_dim: leadtimes,
    })

    fc_clim_da = select_clim_for_time(
        fc_clim,
        times,
        clim_period,
        time_dim=time_dim,
    )[s.var_file_fc]

    an_clim_da = select_clim_for_time(
        an_clim,
        times,
        clim_period,
        time_dim=time_dim,
    )[s.var_file_an]

    fc, fc_clim_da, an_clim_da = xr.align(
        fc,
        fc_clim_da,
        an_clim_da,
        join="exact",
    )

    baseline = (
        fc - fc_clim_da + an_clim_da
    )

    baseline.attrs = {
        **fc.attrs,
        "long_name": "Climatologically corrected forecast",
    }

    return baseline


def get_physical_anomaly_fields(
    s: Settings,
    fields: Fields,
    clim_time_range: tuple[str, str] | TimeRangeSplit,
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    clim_rolling_window: int | None = None,
    interpolate: bool = True,
    recalculate_climatology: bool = True,
    build_analysis: bool = True,
    climatology_times: pd.DatetimeIndex | None = None,
) -> Fields:
    """Calculate physical anomalies relative to model-specific climatologies"""

    valid_clim_time_range = select_time_range(
        s,
        clim_time_range,
    )

    valid_lat_range, valid_lon_range = get_valid_spatial_range(s)

    fc_da = fields.input
    an_da = fields.target
    mlfc_da = fields.corrected

    # ------------------------------------------------------
    # Climatologies
    # ------------------------------------------------------

    fc_clim, an_clim, mlfc_clim = (
        calculate_save_and_subset_climatologies(
            s,
            leadtime_units=LeadtimeUnit(s.leadtime_unit),
            force=recalculate_climatology,
            clim_period=clim_period,
            rolling_window=clim_rolling_window,
            rolling_center=True,
            rolling_min_periods=1,
            lat_range=valid_lat_range,
            lon_range=valid_lon_range,
            time_range=valid_clim_time_range,
            time_start=None,
            interpolate=interpolate,
            engine="zarr",
            build_analysis=build_analysis,
            coord_rename_fc=None,
            coord_rename_an=None,
            climatology_times=climatology_times,
        )
    )

    clim_fields = Fields(
        input=fc_clim[s.var_fc],
        target=an_clim[s.var_an],
        corrected=(
            mlfc_clim[s.var_fc]
            if mlfc_clim is not None
            else None
        ),
    )

    # ------------------------------------------------------
    # Leadtime selection
    # ------------------------------------------------------

    leadtime_dim = fields.input.earthml.guessed_dims.leadtime
    time_dim = fields.input.earthml.guessed_dims.time

    if leadtime_dim is None:
        raise ValueError(
            "Could not determine forecast leadtime dimension."
        )

    if time_dim is None:
        raise ValueError(
            "Could not determine forecast time dimension."
        )

    selected_leadtimes = fields.input[leadtime_dim].values

    clim_fields = clim_fields.sel(
        **{leadtime_dim: selected_leadtimes}
    )

    # ------------------------------------------------------
    # Stack climatologies
    # ------------------------------------------------------

    fc_clim_da = stack_hour_clim(
        clim_fields.input,
        clim_period,
    )

    an_clim_da = stack_hour_clim(
        clim_fields.target,
        clim_period,
    )

    mlfc_clim_da = (
        stack_hour_clim(
            clim_fields.corrected,
            clim_period,
        )
        if clim_fields.corrected is not None
        else None
    )

    # ------------------------------------------------------
    # Calculate anomalies
    # ------------------------------------------------------

    fc_anom_da = (
        groupby_period(
            fc_da,
            time_dim,
            clim_period,
        )
        - fc_clim_da
    )

    an_anom_da = (
        groupby_period(
            an_da,
            time_dim,
            clim_period,
        )
        - an_clim_da
    )

    mlfc_anom_da = (
        groupby_period(
            mlfc_da,
            time_dim,
            clim_period,
        )
        - mlfc_clim_da
        if mlfc_da is not None and mlfc_clim_da is not None
        else None
    )

    return Fields(
        input=fc_anom_da,
        target=an_anom_da,
        corrected=mlfc_anom_da,
    )

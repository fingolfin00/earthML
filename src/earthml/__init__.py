from importlib.metadata import version as _version
import importlib

# Static import for autocomplete
from .accessors import earthml as _earthml_accessor

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .base import (
        DataSelection,
        TimeRange,
        Leadtime,
        LeadtimeUnit,
        Region,
        ClimPeriod,
        TargetMode,
        Settings,

        open_zarr,
        open_zarr_var,
        open_nc,
        open_nc_var,
        save_zarr,
        safe_chunk_spec,

        get_experiment_configs,
        get_and_subset_datasets,

        aggregate_leadtime_ds,
        aggregate_leadtime_da,
        aggregate_leadtime_da_dayweighted,

        ensure_time_coord,

        FieldName,
        AggFieldName,
        TimeRangeSplit,

        Fields,
        get_physical_fields,
        get_physical_anomaly_fields,

        clim_group_dims,
        select_time_range,
        get_valid_spatial_range,
        select_leadtimes,
    )

    from .misc import (
        Dask,
        Table,
    )

    from .plots import (
        PiBRdY,
        WRdY,
        SeqBYRd,
        SeqBPi,
        SeqPiBRdY,
        SeqWRdY,
    )

    from .metrics import (
        get_metrics,
        calculate_climatology,
        calculate_save_and_subset_climatologies,
        select_clim_for_time,
    )

    from .neural import (
        build_loss,
        build_net,
        diagnostics,
        RichEarlyStopping,
        LearningRateChangePrinter,
        XarrayDataset,
        XarraySubset,
        Normalize,
        MonthlyNormalize,
        SplitDataModule,
        SingleMonthBatchSampler,
        save_normalized_fields,
        get_normalized_dataset,
        get_normalized_fields,
    )

    from .logging import (
        EarthMLLogger,
        add_file_handler,
        configure_logging,
        get_logger,
        log_renderable,
        remove_file_handler,
    )

__version__ = _version("earthml")

__all__ = [
    "__version__",
    # types
    "DataSelection",
    "TimeRange",
    "Leadtime",
    "LeadtimeUnit",
    "Region",
    "Settings",
    "ClimPeriod",
    "TargetMode",
    "FieldName",
    "AggFieldName",
    "TimeRangeSplit",
    # misc
    "Dask",
    "Table",
    # colormaps
    "PiBRdY",
    "WRdY",
    "SeqBYRd",
    "SeqPiBRdY",
    "SeqBPi",
    "SeqWRdY",
    # neural
    "build_loss",
    "build_net",
    "diagnostics",
    "RichEarlyStopping",
    "LearningRateChangePrinter",
    "XarrayDataset",
    "XarraySubset",
    "Normalize",
    "MonthlyNormalize",
    "SplitDataModule",
    "SingleMonthBatchSampler",
    # metrics
    "get_metrics",
    # utils
    "get_and_subset_datasets",
    "get_experiment_configs",
    "open_zarr",
    "open_zarr_var",
    "open_nc",
    "open_nc_var",
    "save_zarr",
    "safe_chunk_spec",
    "ensure_time_coord",
    "select_time_range",
    "get_valid_spatial_range",
    "select_leadtimes",
    "clim_group_dims",
    # aggregation
    "aggregate_leadtime_ds",
    "aggregate_leadtime_da",
    "aggregate_leadtime_da_dayweighted",
    # climatology
    "calculate_climatology",
    "calculate_save_and_subset_climatologies",
    "select_clim_for_time",
    "stack_hour_clim",
    "groupby_period",
    # logging
    "EarthMLLogger",
    "add_file_handler",
    "configure_logging",
    "get_logger",
    "log_renderable",
    "remove_file_handler",
    # fields
    "Fields",
    "get_physical_fields",
    "get_physical_anomaly_fields",
    "save_normalized_fields",
    "get_normalized_dataset",
    "get_normalized_fields",
]

# Lazy dynamical imports
_EXPORTS = {
    "DataSelection": (".base", "DataSelection"),
    "TimeRange": (".base", "TimeRange"),
    "Leadtime": (".base", "Leadtime"),
    "LeadtimeUnit": (".base", "LeadtimeUnit"),
    "Region": (".base", "Region"),
    "ClimPeriod": (".base", "ClimPeriod"),
    "TargetMode": (".base", "TargetMode"),
    "Settings": (".base", "Settings"),
    "FieldName": (".base", "FieldName"),
    "AggFieldName": (".base", "AggFieldName"),
    "TimeRangeSplit": (".base", "TimeRangeSplit"),

    "open_zarr": (".base", "open_zarr"),
    "open_zarr_var": (".base", "open_zarr_var"),
    "open_nc": (".base", "open_nc"),
    "open_nc_var": (".base", "open_nc_var"),
    "save_zarr": (".base", "save_zarr"),
    "safe_chunk_spec": (".base", "safe_chunk_spec"),

    "get_and_subset_datasets": (".base", "get_and_subset_datasets"),
    "get_experiment_configs": (".base", "get_experiment_configs"),

    "aggregate_leadtime_ds": (".base", "aggregate_leadtime_ds"),
    "aggregate_leadtime_da": (".base", "aggregate_leadtime_da"),
    "aggregate_leadtime_da_dayweighted": (".base", "aggregate_leadtime_da_dayweighted"),

    "ensure_time_coord": (".base", "ensure_time_coord"),

    "Dask": (".misc", "Dask"),
    "Table": (".misc", "Table"),

    "PiBRdY": (".plots", "PiBRdY"),
    "WRdY": (".plots", "WRdY"),
    "SeqPiBRdY": (".plots", "SeqPiBRdY"),
    "SeqBYRd": (".plots", "SeqBYRd"),
    "SeqBPi": (".plots", "SeqBPi"),
    "SeqWRdY": (".plots", "SeqWRdY"),

    "build_loss": (".neural", "build_loss"),
    "build_net": (".neural", "build_net"),
    "diagnostics": (".neural", "diagnostics"),
    "RichEarlyStopping": (".neural", "RichEarlyStopping"),
    "LearningRateChangePrinter": (".neural", "LearningRateChangePrinter"),
    "XarrayDataset": (".neural", "XarrayDataset"),
    "XarraySubset": (".neural", "XarraySubset"),
    "Normalize": (".neural", "Normalize"),
    "MonthlyNormalize": (".neural", "MonthlyNormalize"),
    "SplitDataModule": (".neural", "SplitDataModule"),
    "SingleMonthBatchSampler": (".neural", "SingleMonthBatchSampler"),

    "get_metrics": (".metrics", "get_metrics"),

    "calculate_climatology": (".base", "calculate_climatology"),
    "calculate_save_and_subset_climatologies": (".base", "calculate_save_and_subset_climatologies"),
    "select_clim_for_time": (".base", "select_clim_for_time"),
    "stack_hour_clim": (".base", "stack_hour_clim"),
    "groupby_period": (".base", "groupby_period"),
    "clim_group_dims": (".base", "clim_group_dims"),

    "EarthMLLogger": (".logging", "EarthMLLogger"),
    "add_file_handler": (".logging", "add_file_handler"),
    "configure_logging": (".logging", "configure_logging"),
    "get_logger": (".logging", "get_logger"),
    "log_renderable": (".logging", "log_renderable"),
    "remove_file_handler": (".logging", "remove_file_handler"),

    "Fields": (".base", "Fields"),
    "get_physical_fields": (".base", "get_physical_fields"),
    "get_physical_anomaly_fields": (".base", "get_physical_anomaly_fields"),
    "save_normalized_fields": (".neural", "save_normalized_fields"),
    "get_normalized_dataset": (".neural", "get_normalized_dataset"),
    "get_normalized_fields": (".neural", "get_normalized_fields"),

    "select_time_range": (".base", "select_time_range"),
    "get_valid_spatial_range": (".base", "get_valid_spatial_range"),
    "select_leadtimes": (".base", "select_leadtimes"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

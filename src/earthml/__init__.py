from importlib.metadata import version as _version
import importlib

from typing import TYPE_CHECKING

# Register xarray accessor
from .accessors import earthml as _earthml_accessor


if TYPE_CHECKING:
    from .base import (
        # Definitions and settings
        DataSelection,
        TimeRange,
        Leadtime,
        LeadtimeUnit,
        Region,
        ClimPeriod,
        TargetMode,
        SplitStrategy,
        NormalizationMode,
        FieldName,
        AggFieldName,
        TimeRangeSplit,
        Settings,

        # Dataset I/O
        open_zarr,
        open_zarr_var,
        open_nc,
        open_nc_var,
        save_zarr,
        safe_chunk_spec,

        # Dataset selection
        get_experiment_configs,
        get_and_subset_datasets,
        select_time_range,
        get_valid_spatial_range,
        select_leadtimes,
        ensure_time_coord,

        # Aggregation
        aggregate_leadtime_ds,
        aggregate_leadtime_da,
        aggregate_leadtime_da_dayweighted,

        # Climatology
        calculate_climatology,
        calculate_save_and_subset_climatologies,
        select_clim_for_time,
        clim_group_dims,
        stack_hour_clim,
        groupby_period,

        # Fields
        Fields,
        get_physical_fields,
        get_physical_climatological_baseline,
        get_physical_anomaly_fields,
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
    )

    from .neural import (
        # Model construction
        build_loss,
        build_net,

        # Diagnostics
        diagnostics,

        # Callbacks and modules
        RichEarlyStopping,
        LearningRateChangePrinter,
        SplitDataModule,
        SingleMonthBatchSampler,

        # Datasets
        XarrayDataset,
        XarraySubset,

        # Normalization
        Normalize,
        MonthlyNormalize,
        resolve_target_sample_kwargs,

        # Preprocessing types
        XarrayPair,
        LeadtimeDatasets,
        NeuralMember,

        # Preprocessing utilities
        dataset_kwargs_from_settings,
        compute_leadtimes,
        compute_valid_times,
        infer_initialization_frequency_from_times,
        infer_initialization_frequency,
        neural_member_suffix,

        # Encoders
        set_channel_metadata,
        temporal_evolution_encoder,
        spatial_position_encoder,
        orography_encoder,
        seasonal_cycle_encoder,
        average_input_realizations,
        ensemble_encoder,

        # Dataset construction
        extract_period_from_ds,
        make_leadtime_pair,
        make_init_month_dataset,
        select_region,
        select_region_pair,
        make_region_dataset,
        make_regional_boxes,
        drop_zero_valid_target_samples,
        make_train_test_datasets_for_leadtime,
        make_leadtime_datasets,
        target_to_physical,
        physical_to_target,

        # Reconstruction
        reconstruct_normalized_fields,
        reconstruct_normalized_dataset,

        # Normalized fields
        build_normalized_dataset,
        load_or_fit_normalizers,
        save_normalized_fields,
        get_normalized_baseline,
        get_normalized_zero_correction_baseline,
        get_normalized_dataset,
        get_normalized_fields,
        convert_to_xarray,
        convert_to_tensor,
    )

    from .logging import (
        EarthMLLogger,
        add_file_handler,
        configure_logging,
        get_logger,
        log_renderable,
        remove_file_handler,
        get_execution_id,
        link_job_log,
        logging_scope,
    )

    from .profiling import (
        ProfilingMode,
        TrainingProfiler,
    )


__version__ = _version("earthml")


__all__ = [
    "__version__",

    # Definitions and settings
    "DataSelection",
    "TimeRange",
    "Leadtime",
    "LeadtimeUnit",
    "Region",
    "ClimPeriod",
    "TargetMode",
    "SplitStrategy",
    "NormalizationMode",
    "FieldName",
    "AggFieldName",
    "TimeRangeSplit",
    "Settings",

    # Dataset I/O
    "open_zarr",
    "open_zarr_var",
    "open_nc",
    "open_nc_var",
    "save_zarr",
    "safe_chunk_spec",

    # Dataset selection
    "get_experiment_configs",
    "get_and_subset_datasets",
    "select_time_range",
    "get_valid_spatial_range",
    "select_leadtimes",
    "ensure_time_coord",

    # Aggregation
    "aggregate_leadtime_ds",
    "aggregate_leadtime_da",
    "aggregate_leadtime_da_dayweighted",

    # Climatology
    "calculate_climatology",
    "calculate_save_and_subset_climatologies",
    "select_clim_for_time",
    "clim_group_dims",
    "stack_hour_clim",
    "groupby_period",

    # Physical fields
    "Fields",
    "get_physical_fields",
    "get_physical_climatological_baseline",
    "get_physical_anomaly_fields",

    # Misc
    "Dask",
    "Table",

    # Colormaps
    "PiBRdY",
    "WRdY",
    "SeqBYRd",
    "SeqBPi",
    "SeqPiBRdY",
    "SeqWRdY",

    # Metrics
    "get_metrics",

    # Model construction
    "build_loss",
    "build_net",

    # Diagnostics
    "diagnostics",

    # Callbacks and modules
    "RichEarlyStopping",
    "LearningRateChangePrinter",
    "SplitDataModule",
    "SingleMonthBatchSampler",

    # Datasets
    "XarrayDataset",
    "XarraySubset",

    # Normalization
    "Normalize",
    "MonthlyNormalize",
    "resolve_target_sample_kwargs",

    # Preprocessing types
    "XarrayPair",
    "LeadtimeDatasets",
    "NeuralMember",

    # Preprocessing utilities
    "dataset_kwargs_from_settings",
    "compute_leadtimes",
    "compute_valid_times",
    "infer_initialization_frequency_from_times",
    "infer_initialization_frequency",
    "neural_member_suffix",

    # Encoders
    "set_channel_metadata",
    "temporal_evolution_encoder",
    "spatial_position_encoder",
    "orography_encoder",
    "seasonal_cycle_encoder",
    "average_input_realizations",
    "ensemble_encoder",

    # Dataset construction
    "extract_period_from_ds",
    "make_leadtime_pair",
    "make_init_month_dataset",
    "select_region",
    "select_region_pair",
    "make_region_dataset",
    "make_regional_boxes",
    "drop_zero_valid_target_samples",
    "make_train_test_datasets_for_leadtime",
    "make_leadtime_datasets",
    "target_to_physical",
    "physical_to_target",

    # Reconstruction
    "reconstruct_normalized_fields",
    "reconstruct_normalized_dataset",

    # Normalized fields
    "build_normalized_dataset",
    "load_or_fit_normalizers",
    "save_normalized_fields",
    "get_normalized_baseline",
    "get_normalized_zero_correction_baseline",
    "get_normalized_dataset",
    "get_normalized_fields",
    "convert_to_xarray",
    "convert_to_tensor",

    # Logging
    "EarthMLLogger",
    "add_file_handler",
    "configure_logging",
    "get_logger",
    "log_renderable",
    "remove_file_handler",
    "get_execution_id",
    "link_job_log",
    "logging_scope",

    # Profiling
    "ProfilingMode",
    "TrainingProfiler",
]


# Lazy dynamic imports
_EXPORTS = {
    # Definitions and settings
    "DataSelection": (".base", "DataSelection"),
    "TimeRange": (".base", "TimeRange"),
    "Leadtime": (".base", "Leadtime"),
    "LeadtimeUnit": (".base", "LeadtimeUnit"),
    "Region": (".base", "Region"),
    "ClimPeriod": (".base", "ClimPeriod"),
    "TargetMode": (".base", "TargetMode"),
    "SplitStrategy": (".base", "SplitStrategy"),
    "NormalizationMode": (".base", "NormalizationMode"),
    "FieldName": (".base", "FieldName"),
    "AggFieldName": (".base", "AggFieldName"),
    "TimeRangeSplit": (".base", "TimeRangeSplit"),
    "Settings": (".base", "Settings"),

    # Dataset I/O
    "open_zarr": (".base", "open_zarr"),
    "open_zarr_var": (".base", "open_zarr_var"),
    "open_nc": (".base", "open_nc"),
    "open_nc_var": (".base", "open_nc_var"),
    "save_zarr": (".base", "save_zarr"),
    "safe_chunk_spec": (".base", "safe_chunk_spec"),

    # Dataset selection
    "get_experiment_configs": (".base", "get_experiment_configs"),
    "get_and_subset_datasets": (".base", "get_and_subset_datasets"),
    "select_time_range": (".base", "select_time_range"),
    "get_valid_spatial_range": (".base", "get_valid_spatial_range"),
    "select_leadtimes": (".base", "select_leadtimes"),
    "ensure_time_coord": (".base", "ensure_time_coord"),

    # Aggregation
    "aggregate_leadtime_ds": (".base", "aggregate_leadtime_ds"),
    "aggregate_leadtime_da": (".base", "aggregate_leadtime_da"),
    "aggregate_leadtime_da_dayweighted": (".base", "aggregate_leadtime_da_dayweighted"),

    # Climatology
    "calculate_climatology": (".base", "calculate_climatology"),
    "calculate_save_and_subset_climatologies": (".base", "calculate_save_and_subset_climatologies"),
    "select_clim_for_time": (".base", "select_clim_for_time"),
    "clim_group_dims": (".base", "clim_group_dims"),
    "stack_hour_clim": (".base", "stack_hour_clim"),
    "groupby_period": (".base", "groupby_period"),

    # Physical fields
    "Fields": (".base", "Fields"),
    "get_physical_fields": (".base", "get_physical_fields"),
    "get_physical_climatological_baseline": (".base", "get_physical_climatological_baseline"),
    "get_physical_anomaly_fields": (".base", "get_physical_anomaly_fields"),

    # Misc
    "Dask": (".misc", "Dask"),
    "Table": (".misc", "Table"),

    # Colormaps
    "PiBRdY": (".plots", "PiBRdY"),
    "WRdY": (".plots", "WRdY"),
    "SeqBYRd": (".plots", "SeqBYRd"),
    "SeqBPi": (".plots", "SeqBPi"),
    "SeqPiBRdY": (".plots", "SeqPiBRdY"),
    "SeqWRdY": (".plots", "SeqWRdY"),

    # Metrics
    "get_metrics": (".metrics", "get_metrics"),

    # Model construction
    "build_loss": (".neural", "build_loss"),
    "build_net": (".neural", "build_net"),

    # Diagnostics
    "diagnostics": (".neural", "diagnostics"),

    # Callbacks and modules
    "RichEarlyStopping": (".neural", "RichEarlyStopping"),
    "LearningRateChangePrinter": (".neural", "LearningRateChangePrinter"),
    "SplitDataModule": (".neural", "SplitDataModule"),
    "SingleMonthBatchSampler": (".neural", "SingleMonthBatchSampler"),

    # Datasets
    "XarrayDataset": (".neural", "XarrayDataset"),
    "XarraySubset": (".neural", "XarraySubset"),

    # Normalization
    "Normalize": (".neural", "Normalize"),
    "MonthlyNormalize": (".neural", "MonthlyNormalize"),
    "resolve_target_sample_kwargs": (".neural", "resolve_target_sample_kwargs"),

    # Preprocessing types
    "XarrayPair": (".neural", "XarrayPair"),
    "LeadtimeDatasets": (".neural", "LeadtimeDatasets"),
    "NeuralMember": (".neural", "NeuralMember"),

    # Preprocessing utilities
    "dataset_kwargs_from_settings": (".neural", "dataset_kwargs_from_settings"),
    "compute_leadtimes": (".neural", "compute_leadtimes"),
    "compute_valid_times": (".neural", "compute_valid_times"),
    "infer_initialization_frequency_from_times": (".neural", "infer_initialization_frequency_from_times"),
    "infer_initialization_frequency": (".neural", "infer_initialization_frequency"),
    "neural_member_suffix": (".neural", "neural_member_suffix"),

    # Encoders
    "set_channel_metadata": (".neural", "set_channel_metadata"),
    "temporal_evolution_encoder": (".neural", "temporal_evolution_encoder"),
    "spatial_position_encoder": (".neural", "spatial_position_encoder"),
    "orography_encoder": (".neural", "orography_encoder"),
    "seasonal_cycle_encoder": (".neural", "seasonal_cycle_encoder"),
    "average_input_realizations": (".neural", "average_input_realizations"),
    "ensemble_encoder": (".neural", "ensemble_encoder"),

    # Dataset construction
    "extract_period_from_ds": (".neural", "extract_period_from_ds"),
    "make_leadtime_pair": (".neural", "make_leadtime_pair"),
    "make_init_month_dataset": (".neural", "make_init_month_dataset"),
    "select_region": (".neural", "select_region"),
    "select_region_pair": (".neural", "select_region_pair"),
    "make_region_dataset": (".neural", "make_region_dataset"),
    "make_regional_boxes": (".neural", "make_regional_boxes"),
    "drop_zero_valid_target_samples": (".neural", "drop_zero_valid_target_samples"),
    "make_train_test_datasets_for_leadtime": (".neural", "make_train_test_datasets_for_leadtime"),
    "make_leadtime_datasets": (".neural", "make_leadtime_datasets"),
    "target_to_physical": (".neural", "target_to_physical"),
    "physical_to_target": (".neural", "physical_to_target"),

    # Dataset reconstruction
    "reconstruct_normalized_fields": (".neural", "reconstruct_normalized_fields"),
    "reconstruct_normalized_dataset": (".neural", "reconstruct_normalized_dataset"),

    # Normalized fields
    "build_normalized_dataset": (".neural", "build_normalized_dataset"),
    "load_or_fit_normalizers": (".neural", "load_or_fit_normalizers"),
    "save_normalized_fields": (".neural", "save_normalized_fields"),
    "get_normalized_baseline": (".neural", "get_normalized_baseline"),
    "get_normalized_zero_correction_baseline": (".neural", "get_normalized_zero_correction_baseline"),
    "get_normalized_dataset": (".neural", "get_normalized_dataset"),
    "get_normalized_fields": (".neural", "get_normalized_fields"),
    "convert_to_xarray": (".neural", "convert_to_xarray"),
    "convert_to_tensor": (".neural", "convert_to_tensor"),

    # Logging
    "EarthMLLogger": (".logging", "EarthMLLogger"),
    "add_file_handler": (".logging", "add_file_handler"),
    "configure_logging": (".logging", "configure_logging"),
    "get_logger": (".logging", "get_logger"),
    "log_renderable": (".logging", "log_renderable"),
    "remove_file_handler": (".logging", "remove_file_handler"),
    "get_execution_id": (".logging", "get_execution_id"),
    "link_job_log": (".logging", "link_job_log"),
    "logging_scope": (".logging", "logging_scope"),

    # Profiling
    "ProfilingMode": (".profiling", "ProfilingMode"),
    "TrainingProfiler": (".profiling", "TrainingProfiler"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr)
        globals()[name] = value
        return value

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

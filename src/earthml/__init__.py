import importlib
from importlib.metadata import version as _version
from typing import TYPE_CHECKING

# Register xarray accessor
from .accessors import earthml as _earthml_accessor

# ==========================================================
# Static typing imports
# ==========================================================

if TYPE_CHECKING:
    from .accessors import kelvin_to_celsius
    from .base import (
        AggFieldName,
        ClimPeriod,
        # Definitions and settings
        DataSelection,
        FieldName,
        # Fields
        Fields,
        Leadtime,
        LeadtimeUnit,
        NormalizationMode,
        Region,
        Settings,
        SplitStrategy,
        TargetMode,
        TimeRange,
        TimeRangeSplit,
        ValidationMonitor,
        ValidationMonitorSpace,
        aggregate_leadtime_da,
        aggregate_leadtime_da_dayweighted,
        # Aggregation
        aggregate_leadtime_ds,
        # Climatology
        calculate_climatology,
        calculate_save_and_subset_climatologies,
        clim_group_dims,
        ensure_time_coord,
        get_and_subset_datasets,
        # Dataset selection
        get_experiment_configs,
        get_physical_anomaly_fields,
        get_physical_climatological_baseline,
        get_physical_fields,
        get_valid_spatial_range,
        groupby_period,
        open_nc,
        open_nc_var,
        # Dataset I/O
        open_zarr,
        open_zarr_var,
        safe_chunk_spec,
        save_zarr,
        select_clim_for_time,
        select_leadtimes,
        select_time_range,
        stack_hour_clim,
    )
    from .experiments import (
        LOG_EXTERNAL_LOGGERS,
        ExecutionSettings,
        ExperimentArtifacts,
        ExperimentConfig,
        ExperimentSpec,
        ExperimentTask,
        ExperimentTaskGroup,
        InferenceSettings,
        ParallelDimension,
        RuntimeSettings,
        TaskKey,
        TaskSelection,
        combine_predictions,
        consolidate_predictions,
        consolidate_setting,
        consolidation_marker,
        experiment_members,
        experiment_specs,
        experiment_stores,
        experiment_task_groups,
        experiment_tasks,
        finalize_ablation_settings,
        format_ablation_value,
        generate_ablation_settings,
        infer_standard_setting,
        inference_marker,
        load_normalizers,
        make_net_kwargs,
        print_month_sampler_diagnostics,
        print_normalization_diagnostics,
        print_training_recap,
        replace_setting,
        resolve_accelerator_and_device,
        run_experiments,
        select_task_group,
        standard_inference_complete,
        test_predictions,
        train,
        training_is_complete,
        training_marker,
    )
    from .logging import (
        EarthMLLogger,
        LoggingMode,
        ResolvedLoggingMode,
        add_file_handler,
        configure_logging,
        get_execution_id,
        get_logger,
        get_logging_mode,
        interactive_logging,
        log_renderable,
        logging_scope,
        remove_file_handler,
        resolve_logging_mode,
    )
    from .metrics import (
        get_metrics,
    )
    from .misc import (
        Dask,
        Table,
    )
    from .neural import (
        EpochLoggingCallback,
        LeadtimeDatasets,
        LearningRateChangePrinter,
        MonthlyNormalize,
        NeuralMember,
        # Normalization
        Normalize,
        # Callbacks and modules
        RichEarlyStopping,
        SingleMonthBatchSampler,
        SplitDataModule,
        # Datasets
        XarrayDataset,
        # Preprocessing types
        XarrayPair,
        XarraySubset,
        average_input_realizations,
        # Model construction
        build_loss,
        build_net,
        # Normalized fields
        build_normalized_dataset,
        compute_leadtimes,
        compute_valid_times,
        convert_to_tensor,
        convert_to_xarray,
        # Preprocessing utilities
        dataset_kwargs_from_settings,
        # Diagnostics
        diagnostics,
        drop_zero_valid_target_samples,
        ensemble_encoder,
        # Dataset construction
        extract_period_from_ds,
        get_normalized_baseline,
        get_normalized_dataset,
        get_normalized_fields,
        get_normalized_zero_correction_baseline,
        infer_initialization_frequency,
        infer_initialization_frequency_from_times,
        load_or_fit_normalizers,
        make_init_month_dataset,
        make_leadtime_datasets,
        make_leadtime_pair,
        make_region_dataset,
        make_regional_boxes,
        make_train_test_datasets_for_leadtime,
        neural_member_suffix,
        orography_encoder,
        physical_to_target,
        reconstruct_normalized_dataset,
        # Reconstruction
        reconstruct_normalized_fields,
        resolve_target_sample_kwargs,
        save_normalized_fields,
        seasonal_cycle_encoder,
        select_region,
        select_region_pair,
        # Encoders
        set_channel_metadata,
        spatial_position_encoder,
        target_to_physical,
        temporal_evolution_encoder,
    )
    from .plots import (
        PiBRdY,
        SeqBPi,
        SeqBYRd,
        SeqPiBRdY,
        SeqWRdY,
        WRdY,
    )
    from .profiling import (
        ProfilingMode,
        TrainingProfiler,
    )

# ==========================================================
# Package metadata
# ==========================================================

__version__ = _version("earthml")

# ==========================================================
# Lazy exports
# ==========================================================

_EXPORTS: dict[str, tuple[str, str]] = {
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
    "ValidationMonitor": (".base", "ValidationMonitor"),
    "ValidationMonitorSpace": (".base", "ValidationMonitorSpace"),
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
    "kelvin_to_celsius": (".accessors", "kelvin_to_celsius"),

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
    "EpochLoggingCallback": (".neural", "EpochLoggingCallback"),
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
    "LoggingMode": (".logging", "LoggingMode"),
    "ResolvedLoggingMode": (".logging", "ResolvedLoggingMode"),
    "add_file_handler": (".logging", "add_file_handler"),
    "configure_logging": (".logging", "configure_logging"),
    "get_logger": (".logging", "get_logger"),
    "log_renderable": (".logging", "log_renderable"),
    "remove_file_handler": (".logging", "remove_file_handler"),
    "get_execution_id": (".logging", "get_execution_id"),
    "logging_scope": (".logging", "logging_scope"),
    "resolve_logging_mode": (".logging", "resolve_logging_mode"),
    "get_logging_mode": (".logging", "get_logging_mode"),
    "interactive_logging": (".logging", "interactive_logging"),

    # Profiling
    "ProfilingMode": (".profiling", "ProfilingMode"),
    "TrainingProfiler": (".profiling", "TrainingProfiler"),

    # Experiments
    "RuntimeSettings": (".experiments", "RuntimeSettings"),
    "ExecutionSettings": (".experiments", "ExecutionSettings"),
    "InferenceSettings": (".experiments", "InferenceSettings"),
    "resolve_accelerator_and_device": (".experiments", "resolve_accelerator_and_device"),
    "replace_setting": (".experiments", "replace_setting"),
    "format_ablation_value": (".experiments", "format_ablation_value"),
    "generate_ablation_settings": (".experiments", "generate_ablation_settings"),
    "finalize_ablation_settings": (".experiments", "finalize_ablation_settings"),
    "ExperimentConfig": (".experiments", "ExperimentConfig"),
    "ExperimentSpec": (".experiments", "ExperimentSpec"),
    "ExperimentTask": (".experiments", "ExperimentTask"),
    "experiment_specs": (".experiments", "experiment_specs"),
    "experiment_members": (".experiments", "experiment_members"),
    "experiment_tasks": (".experiments", "experiment_tasks"),
    "ParallelDimension": (".experiments", "ParallelDimension"),
    "TaskKey": (".experiments", "TaskKey"),
    "TaskSelection": (".experiments", "TaskSelection"),
    "ExperimentTaskGroup": (".experiments", "ExperimentTaskGroup"),
    "experiment_task_groups": (".experiments", "experiment_task_groups"),
    "select_task_group": (".experiments", "select_task_group"),
    "ExperimentArtifacts": (".experiments", "ExperimentArtifacts"),
    "training_marker": (".experiments", "training_marker"),
    "inference_marker": (".experiments", "inference_marker"),
    "consolidation_marker": (".experiments", "consolidation_marker"),
    "training_is_complete": (".experiments", "training_is_complete"),
    "experiment_stores": (".experiments", "experiment_stores"),
    "run_experiments": (".experiments", "run_experiments"),
    "LOG_EXTERNAL_LOGGERS": (".experiments", "LOG_EXTERNAL_LOGGERS"),
    "make_net_kwargs": (".experiments", "make_net_kwargs"),
    "train": (".experiments", "train"),
    "infer_standard_setting": (".experiments", "infer_standard_setting"),
    "test_predictions": (".experiments", "test_predictions"),
    "load_normalizers": (".experiments", "load_normalizers"),
    "standard_inference_complete": (".experiments", "standard_inference_complete"),
    "consolidate_setting": (".experiments", "consolidate_setting"),
    "combine_predictions": (".experiments", "combine_predictions"),
    "consolidate_predictions": (".experiments", "consolidate_predictions"),

    # Summary
    "print_month_sampler_diagnostics": (".experiments", "print_month_sampler_diagnostics"),
    "print_normalization_diagnostics": (".experiments", "print_normalization_diagnostics"),
    "print_training_recap": (".experiments", "print_training_recap"),
}

# ==========================================================
# Public API
# ==========================================================

__all__ = sorted(["__version__", *_EXPORTS])

# ==========================================================
# Lazy attribute resolution
# ==========================================================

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

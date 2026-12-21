import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from earthml.base import Settings, atomic_write_text
from earthml.logging import get_logger, get_logging_mode, log_renderable
from earthml.misc import Table
from earthml.neural import (
    NeuralMember,
    Normalize,
    SplitDataModule,
    XarrayDataset,
    XarraySubset,
    infer_initialization_frequency_from_times,
)

from .execution import ExecutionSettings

# ===================
# Class
# ===================

@dataclass(frozen=True)
class TrainingRecap:
    """Full metadata and the subset of fields displayed in batch mode"""
    full: dict
    batch_keys: tuple[str, ...]

# ===================
# Helpers
# ===================

def _recap_json_default(obj):
    """Convert non-standard training metadata to JSON-compatible values"""

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, Enum):
        return obj.value

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()

    if isinstance(obj, (torch.dtype, torch.device)):
        return str(obj)

    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)

    if callable(obj):
        module = getattr(obj, "__module__", "")
        name = getattr(obj, "__qualname__", type(obj).__qualname__)

        return f"{module}.{name}" if module else name

    raise TypeError(
        f"Unsupported recap value: {type(obj).__name__}"
    )

def _dataset_shape(
    dataset: XarrayDataset | XarraySubset | None,
    field: str,
) -> tuple[int, ...] | None:

    if dataset is None:
        return None

    if isinstance(dataset, XarraySubset):
        source = dataset.dataset
        return (
            len(dataset),
            *getattr(source, field).shape[1:],
        )

    return tuple(getattr(dataset, field).shape)

# ===================
# Recap table
# ===================

def save_training_recap(
    recap: TrainingRecap,
    path: Path,
) -> None:
    """Persist the complete training metadata"""

    path.parent.mkdir(parents=True, exist_ok=True)

    atomic_write_text(
        path,
        json.dumps(
            recap.full,
            default=_recap_json_default,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
    )


def training_recap(
    *,
    s: Settings,
    datamodule: SplitDataModule,
    test_dataset: XarrayDataset,
    net_kwargs: dict,
    exp_ratio: tuple[int, int],
    region_name: str,
    accelerator: str,
    device: torch.device,
    leadtime: float | str,
    execution: ExecutionSettings,
    normalize_input: Normalize,
    exp_name: str | None = None,
    weights_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    source_initialization_times: Mapping[str, Sequence] | None = None,
    member: NeuralMember | None = None,
) -> TrainingRecap:
    """Generate training metadata according to the logging mode"""
    train_dataset = datamodule.train_dataset
    val_dataset = datamodule.val_dataset

    source_train_dataset = datamodule.source_dataset
    source_val_dataset = datamodule.explicit_val_dataset

    train_idx = datamodule.train_indices
    val_idx = datamodule.val_indices

    n_train_batches = len(datamodule.train_dataloader())
    optimizer_steps_per_epoch = int(
        np.ceil(n_train_batches / s.accumulate_grad_batches)
    )

    normalization_name = type(normalize_input).__name__

    # ----------------------------------------------------------
    # Initialization-time diagnostics
    # ----------------------------------------------------------

    def get_initialization_times(
        dataset: XarrayDataset | None,
    ) -> pd.DatetimeIndex:
        if dataset is None:
            return pd.DatetimeIndex([])

        time_dim = dataset.input_ds.earthml.guessed_dims.time

        return pd.DatetimeIndex(
            dataset.input_ds[time_dim].values
        ).sort_values().unique()

    def get_initialization_summary(
        dataset: XarrayDataset | None,
        original_times: Sequence | None,
    ) -> dict:
        if dataset is None:
            return {}

        retained = get_initialization_times(dataset)

        summary = {
            "retained": len(retained),
            "first": str(retained[0]) if len(retained) else None,
            "last": str(retained[-1]) if len(retained) else None,
            "frequency": None,
            "source_count": None,
            "source_missing_count": None,
            "source_missing_times": None,
            "excluded_count": None,
            "excluded_times": None,
        }

        if original_times is None:
            return summary

        original = pd.DatetimeIndex(
            original_times
        ).sort_values().unique()

        if original.empty:
            return summary

        # Infer from pre-encoding timestamps, not retained samples
        frequency = infer_initialization_frequency_from_times(original)

        # Original timestamps that were dropped by temporal encoding
        # and/or subsequent preprocessing.
        excluded = original.difference(retained)

        summary.update({
            "frequency": str(frequency) if frequency is not None else None,
            "source_count": len(original),
            "excluded_count": len(excluded),
            "excluded_times": tuple(str(t) for t in excluded),
        })

        if frequency is not None:
            expected = pd.date_range(
                start=original[0],
                end=original[-1],
                freq=frequency,
            )

            source_missing = expected.difference(original)

            summary.update({
                "source_missing_count": len(source_missing),
                "source_missing_times": tuple(
                    str(t) for t in source_missing
                ),
            })

        return summary

    # Full source datasets
    original = source_initialization_times or {}

    train_init = get_initialization_summary(
        source_train_dataset,
        original.get("train"),
    )

    val_init = get_initialization_summary(
        source_val_dataset,
        original.get("val"),
    )

    test_init = get_initialization_summary(
        test_dataset,
        original.get("test"),
    )

    # ----------------------------------------------------------
    # Training recap
    # ----------------------------------------------------------

    flat_recap: dict = {}
    batch_keys: list[str] = []

    def add_section(
        section: str,
        *,
        batch: Mapping | None = None,
        detail: Mapping | None = None,
    ) -> None:
        for fields, visible in ((batch, True), (detail, False)):
            if fields is None:
                continue
            for key, value in fields.items():
                full_key = f"{section}.{key}"
                if full_key in flat_recap:
                    raise ValueError(f"Duplicate recap key: {full_key}")
                flat_recap[full_key] = value
                if visible:
                    batch_keys.append(full_key)

    add_section(
        "experiment",
        batch={
            "name": exp_name or s.output_name,
            "leadtime": f"{leadtime} {s.leadtime_unit.value}",
            "seed": member[0] if member is not None else s.seed,
            "neural_member": (
                f"{s.neural_members.index(member) + 1} / {len(s.neural_members)}"
                if member is not None
                else None
            ),
            "separate_training_by_init_period": s.separate_training_by_init_period,
        },
        detail={
            "number": f"{exp_ratio[0]} / {exp_ratio[1]}",
            "neural_repeat": member[1] if member is not None else None,
            "neural_ensemble_size": (
                len(s.neural_members) if s.neural_ensemble else None
            ),
        },
    )

    add_section(
        "run",
        detail={
            "dry_run": execution.dry_run,
            "force_retrain": execution.force_retrain,
        },
    )

    add_section(
        "preprocessing",
        detail={
            "interpolate_analysis": s.interpolate_analysis,
        },
    )

    add_section(
        "source",
        batch={
            "forecast": f"{s.model_fc}/{s.var_fc}",
            "analysis": f"{s.model_an}/{s.var_an}",
        },
    )

    add_section(
        "domain",
        batch={
            "requested_region": f"{s.region_name} {s.region}",
            "regional_size": (
                f"{region_name}: "
                f"lat={s.regional_training_lat_size} "
                f"x lon={s.regional_training_lon_size}"
                if s.regional_training else None
            ),
            "grid_shape": _dataset_shape(train_dataset, "x")[-2:],
        },
        detail={
            "regional_training": s.regional_training,
        },
    )

    add_section(
        "period",
        batch={
            "train": (
                f"{s.train_start} → {s.train_end} "
                f"({source_train_dataset.n_init_times} retained initializations)"
            ),
            "val": (
                f"{s.val_start} → {s.val_end} "
                f"({source_val_dataset.n_init_times} retained initializations)"
                if source_val_dataset is not None else None
            ),
            "test": (
                f"{s.test_start} → {s.test_end} "
                f"({test_dataset.n_init_times} retained initializations)"
            ),
        },
    )

    for partition, summary in (
        ("train", train_init),
        ("val", val_init),
        ("test", test_init),
    ):
        add_section(
            "period",
            batch={
                f"{partition}_source_missing_count": summary.get("source_missing_count"),
                f"{partition}_excluded_count": summary.get("excluded_count"),
            },
            detail={
                f"{partition}_frequency": summary.get("frequency"),
                f"{partition}_source_initializations": summary.get("source_count"),
                f"{partition}_retained_initializations": summary.get("retained"),
                f"{partition}_source_missing_times": summary.get("source_missing_times"),
                f"{partition}_excluded_times": summary.get("excluded_times"),
                f"{partition}_first_initialization": summary.get("first"),
                f"{partition}_last_initialization": summary.get("last"),
            },
        )

    add_section(
        "dataset",
        batch={
            "train_x": _dataset_shape(train_dataset, "x"),
            "train_y": _dataset_shape(train_dataset, "y"),
            "val_x": _dataset_shape(val_dataset, "x"),
            "val_y": _dataset_shape(val_dataset, "y"),
            "test_x": _dataset_shape(test_dataset, "x"),
            "test_y": _dataset_shape(test_dataset, "y"),
        },
        detail={
            "train_available_samples": len(source_train_dataset),
            "val_available_samples": (
                len(source_val_dataset)
                if source_val_dataset is not None else None
            ),
            "test_available_samples": len(test_dataset),
            "samples_per_init": train_dataset.samples_per_init,
        },
    )

    add_section(
        "target",
        batch={
            "mode": s.target_mode,
        },
        detail={
            "clim_period": s.clim_period,
            "lead_period_offset": s.lead_period_offset,
            "torch_mask": s.torch_mask,
            "fill_nan_value": s.fill_nan_value,
        },
    )

    add_section(
        "ensemble",
        detail={
            "input_realization_avg": s.input_realization_avg,
            "target_realization_avg": s.target_realization_avg,
            "output_realizations": s.output_realizations,
        },
    )

    add_section(
        "split",
        batch={
            "strategy": s.split_strategy,
            "train_samples": len(train_dataset),
            "val_samples": (
                len(val_dataset) if val_dataset is not None else None
            ),
        },
        detail={
            "train_fraction": (
                s.train_fraction
                if s.split_strategy != "explicit" else None
            ),
            "train_initializations_requested": s.train_subsamples,
            "val_initializations_requested": s.val_subsamples,
            "train_sample_idx_span": (
                f"{train_idx[0]} → {train_idx[-1]}"
                if train_idx is not None and len(train_idx) > 0
                else None
            ),
            "val_sample_idx_span": (
                f"{val_idx[0]} → {val_idx[-1]}"
                if val_idx is not None and len(val_idx) > 0
                else None
            ),
            "shuffle_train_batch": datamodule.shuffle_train,
            "group_batches_by_month": datamodule.group_batches_by_month,
            "drop_last_train": datamodule.drop_last_train,
        },
    )

    add_section(
        "model",
        batch={
            "network": s.net_name,
            "loss": s.loss_name,
            "input_channels": tuple(
                (
                    channel.name,
                    channel.variable,
                    channel.temporal_offset,
                    channel.normalize,
                )
                for channel in train_dataset.tensor_input_channels
            ),
            "target_channels": tuple(
                channel.name
                for channel in train_dataset.target_channels
            ),
        },
        detail={
            "net_kwargs": net_kwargs,
            "loss_kwargs": s.loss_kwargs,
            "channel_representation": s.channel_representation,
            "init_period_dim": (
                s.init_period_dim
                if s.channel_representation == "init_period" else None
            ),
            "norm_layer": s.training_norm,
            "target_to_input_indices": (
                train_dataset.target_to_input_channel_indices()
            ),
        },
    )

    add_section(
        "training",
        batch={
            "normalization_input_mean": s.normalization_input_mean,
            "normalization_input_std": s.normalization_input_std,
            "normalization_target_mean": s.normalization_target_mean,
            "normalization_target_std": s.normalization_target_std,
            "learning_rate": s.init_learning_rate,
            "batch_size": s.batch_size,
            "effective_batch_size": (
                s.batch_size * s.accumulate_grad_batches
            ),
            "train_batches_per_epoch": n_train_batches,
            "max_epochs": s.max_epochs,
            "patience": s.early_stopping_patience,
            "precision": s.trainer_precision,
            "accelerator": f"{accelerator} ({device})",
        },
        detail={
            "torch_workers": execution.torch_workers,
            "normalization": (
                f"{normalization_name}(x), {normalization_name}(y)"
            ),
            "normalization_fit_initializations": train_dataset.n_init_times,
            "normalization_fit_samples": len(train_dataset),
            "normalize_input_channels": tuple(
                train_dataset.tensor_input_channels[i].name
                for i in normalize_input.included_channels
            ),
            "sample_target_mean": s.sample_target_mean,
            "sample_target_std": s.sample_target_std,
            "climatology_encoding": s.climatology_encoding,
            "climatology_error_encoding": s.climatology_error_encoding,
            "temporal_evolution_encoding": s.temporal_evolution_encoding,
            "seasonal_encoding": (
                s.seasonal_encoding
                and s.channel_representation != "init_period"
            ),
            "ensemble_encoding": s.ensemble_encoding,
            "spatial_encoding": s.spatial_encoding,
            "orography_encoding": s.orography_encoding,
            "weight_decay": s.weight_decay,
            "accumulate_grad_batches": s.accumulate_grad_batches,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        },
    )

    add_section(
        "paths",
        detail={
            "weights_dir": weights_dir,
            "checkpoints_dir": checkpoints_dir,
        },
    )

    return TrainingRecap(flat_recap, tuple(batch_keys))


def print_training_recap(
    recap: TrainingRecap,
) -> None:
    """Render training metadata according to the logging mode"""

    logger = get_logger()
    mode = get_logging_mode()

    if mode == "batch":
        displayed_recap = {
            key: recap.full[key]
            for key in recap.batch_keys
            if recap.full[key] is not None
        }

    elif mode == "interactive":
        displayed_recap = {
            key: value
            for key, value in recap.full.items()
            if not key.endswith(
                (
                    "_source_missing_times",
                    "_excluded_times",
                )
            )
        }

    else:
        displayed_recap = recap.full

    table = Table(
        displayed_recap,
        title="Training recap",
        twocols=True,
    ).table

    log_renderable(
        table,
        logger=logger,
    )

# ===================
# Debug
# ===================

def print_normalization_diagnostics(
    dataset: XarrayDataset | XarraySubset,
    sample_index: int = 0,
) -> None:
    """Compare raw and normalized values for a dataset sample"""

    logger = get_logger()

    # Resolve the original dataset and sample index
    if isinstance(dataset, XarraySubset):
        source = dataset.dataset
        source_index = dataset.indices[sample_index]
    else:
        source = dataset
        source_index = sample_index

    # Raw sample, before applying transformations
    x_raw = source.x[source_index].clone()
    y_raw = source.y[source_index].clone()

    # Transformed sample
    x, y, mask, month = dataset[sample_index]

    logger.info(
        "Sample %d | month=%s | valid=%.2f%%",
        sample_index,
        month,
        100 * mask.float().mean().item(),
    )

    logger.info(
        "Input: %s | Target: %s",
        tuple(x.shape),
        tuple(y.shape),
    )

    recap = {}

    for label, raw, transformed, channels in (
        ("input", x_raw, x, dataset.tensor_input_channels),
        ("target", y_raw, y, dataset.target_channels),
    ):
        for i, channel in enumerate(channels):
            a = raw[i]
            b = transformed[i]

            recap[f"{label}.{i}.{channel.name}"] = {
                "normalize": channel.normalize,
                "raw_mean": f"{a.mean().item():.4f}",
                "raw_std": f"{a.std().item():.4f}",
                "norm_mean": f"{b.mean().item():.4f}",
                "norm_std": f"{b.std().item():.4f}",
                "mean_abs_delta": f"{(b - a).abs().mean().item():.4f}",
            }

    log_renderable(
        Table(
            recap,
            title="Normalization diagnostics",
        ).table,
        logger=logger,
    )


def print_month_sampler_diagnostics(
    datamodule: SplitDataModule,
    max_batches: int = 20,
) -> None:
    """Inspect the temporal composition of training batches"""

    logger = get_logger()
    dataset = datamodule.train_dataset

    time_dim = dataset.input_ds.earthml.guessed_dims.time
    times_base = dataset.input_ds[time_dim].values

    realization_dim = dataset.input_ds.earthml.guessed_dims.realization

    if (
        realization_dim is not None
        and realization_dim in dataset.input_ds.dims
        and dataset.channel_representation in {"variable", "init_period"}
    ):
        n_realizations = dataset.input_ds.sizes[realization_dim]
        sample_times = np.repeat(times_base, n_realizations)
    else:
        sample_times = times_base

    if len(sample_times) != len(dataset):
        raise RuntimeError(
            f"Cannot align sample times: "
            f"{len(sample_times)=}, {len(dataset)=}"
        )

    recap = {}

    with torch.random.fork_rng(devices=[]):
        loader = datamodule.train_dataloader()

        for batch_index, batch_indices in enumerate(
            islice(loader.batch_sampler, max_batches)
        ):
            batch_indices = torch.as_tensor(
                batch_indices,
                dtype=torch.long,
            )

            months = dataset.months[batch_indices]
            times = sample_times[batch_indices.cpu().numpy()]

            years = pd.DatetimeIndex(times).year
            unique_years = np.unique(years)

            recap[f"Batch {batch_index + 1}"] = {
                "months": torch.unique(months).tolist(),
                "size": len(batch_indices),
                "n_years": len(unique_years),
                "years": unique_years.tolist(),
            }

    log_renderable(
        Table(
            recap,
            title="Month sampler diagnostics",
        ).table,
        logger=logger,
    )

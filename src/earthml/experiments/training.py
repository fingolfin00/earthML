from collections.abc import Mapping, Sequence
from pathlib import Path
from functools import partial
from dataclasses import asdict

import gc

import numpy as np
import pandas as pd
import xarray as xr

import torch
import lightning as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    RichProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger

from ..base import Settings, atomic_write_text
from ..misc import Table
from ..neural import (
    XarrayDataset,
    Normalize,
    SplitDataModule,
    LearningRateChangePrinter,
    EpochLoggingCallback,
    RichEarlyStopping,
    build_net,
    NeuralMember,
    infer_initialization_frequency_from_times,
)
from ..logging import (
    logging_scope,
    get_logger,
    log_renderable,
    get_logging_mode,
    interactive_logging,
)
from ..profiling import TrainingProfiler

from .execution import (
    ExecutionSettings,
    configure_runtime,
)
from .runner import run_experiments
from .orchestration import (
    TaskSelection,
    experiment_specs,
    experiment_members,
    validate_task_selection,
)
from .concurrency import configuration_scope
from .artifacts import (
    ExperimentArtifacts,
    consolidation_marker,
    training_is_complete,
)
from .utils import (
    LOG_EXTERNAL_LOGGERS,
    make_net_kwargs,
)


def train(
    s: Settings,
    *,
    execution: ExecutionSettings = ExecutionSettings(),
    task_keys: TaskSelection | None = None,
) -> None:
    logger = get_logger()
    if task_keys is not None:
        validate_task_selection(list(experiment_specs(s)), experiment_members(s), task_keys)

    if execution.dry_run:
        logger.info("Dry run: %s; execution=%s", s.exp_dir, asdict(execution))
        if task_keys is not None:
            logger.info("Selected tasks: %s", sorted(task_keys, key=repr))
        differences = s.check_existing_config()

        if differences:
            raise RuntimeError(f"Experiment configuration has changed: {differences}")

        return

    configure_runtime(execution)

    with logging_scope(
        logger,
        s.exp_dir / "logs",
        name="experiment",
        external_loggers=LOG_EXTERNAL_LOGGERS,
    ):
        logger.print("=" * 80)
        logger.print(
            f"Starting training for "
            f"variable={s.var_fc}, "
            f"region={s.region_name}"
        )
        logger.print(
            f"Experiment: {s.output_name}"
        )
        logger.print(
            f"Lead times: {s.leadtimes} {s.leadtime_unit.value}"
        )
        logger.print(
            f"Training subsamples: {s.train_subsamples}"
        )
        logger.print("=" * 80)

        logger.info("Execution settings: %s", asdict(execution))

        with configuration_scope(s, initialize=True):
            run_experiments(
                s,
                task_keys=task_keys,
                is_complete=lambda name, member: (
                    not execution.force_retrain and training_is_complete(s, name, member)
                ),
                process=partial(
                    _core_train,
                    execution=execution,
                ),
            )


def _core_train(
    s: Settings,
    exp_name: str,
    region_name: str,
    exp_ratio: tuple[int, int],
    train_dataset: XarrayDataset,
    val_dataset: XarrayDataset | None,
    test_dataset: XarrayDataset,
    x_clim: xr.Dataset | None,
    y_clim: xr.Dataset | None,
    source_initialization_times: Mapping[str, Sequence],
    execution: ExecutionSettings,
    device: torch.device,
    accelerator: str,
    leadtime: int | float | str,
    member: NeuralMember | None = None,
):
    logger = get_logger()
    artifacts = ExperimentArtifacts(s, exp_name, member)
    suffix = artifacts.suffix

    with logging_scope(
        logger,
        artifacts.logs,
        name=f"run{suffix}",
        external_loggers=LOG_EXTERNAL_LOGGERS,
    ):
        # ----------------------------------------------------------
        # Startup
        # ----------------------------------------------------------

        # Neural ensemble setup
        member_seed = (
            member[0]
            if member is not None
            else s.seed
        )
        L.seed_everything(member_seed, workers=True)

        # Create exp dirs
        weights_dir = artifacts.weights_dir
        checkpoints_dir = artifacts.checkpoints_dir

        for directory in (
            weights_dir,
            checkpoints_dir,
        ):
            directory.mkdir(exist_ok=True, parents=True)

        # Raise early for SpatialDegradationMSELoss special target requirement
        if (
            s.loss_name == "SpatialDegradationMSELoss"
            and s.target_mode not in {
                "residual",
                "residual_realization",
                "anomaly_residual",
                "anomaly_residual_realization",
            }
        ):
            raise ValueError(
                "SpatialDegradationMSELoss requires a residual target mode."
            )

        # Tensorboard
        tb_logger = TensorBoardLogger(
            save_dir=s.exp_dir / "tensorboard",
            name=f"{exp_name}{suffix}",
            version="",
            default_hp_metric=False,
            # log_graph=True,
        )

        tb_logger.log_hyperparams(
            {
                "leadtime": leadtime,
                "network": s.net_name,
                "loss": s.loss_name,
                "learning_rate": s.init_learning_rate,
                "weight_decay": s.weight_decay,
                "batch_size": s.batch_size,
                "effective_batch_size": (
                    s.batch_size * s.accumulate_grad_batches
                ),
                "normalization": s.normalization,
                "normalization_input_mean": s.normalization_input_mean,
                "normalization_input_std": s.normalization_input_std,
                "normalization_target_mean": s.normalization_target_mean,
                "normalization_target_std": s.normalization_target_std,
                "sample_target_mean": s.sample_target_mean,
                "sample_target_std": s.sample_target_std,
                "temporal_evolution_encoding": str(s.temporal_evolution_encoding),
                "seasonal_encoding": s.seasonal_encoding,
                "target_mode": s.target_mode,
                "neural_seed": member_seed,
                "neural_repeat": member[1] if member is not None else 0,
            }
        )

        # Initialize
        train_trainer = None
        model = None
        train_datamodule = None
        success = False

        try:
            logger.print("=" * 80)
            logger.print(
                f"Starting experiment {exp_name} "
                f"({exp_ratio[0]} / {exp_ratio[1]})"
            )

            if member is not None:
                member_index = s.neural_members.index(member) + 1

                logger.print(
                    f"Neural member {member_index}/{len(s.neural_members)} "
                    f"(seed={member[0]}, repeat={member[1]})"
                )

            logger.print("Lead time:", leadtime)

            # Set weight file names
            weights_file = artifacts.weights
            last_checkpoint = artifacts.last_checkpoint

            training_complete_file = artifacts.training_marker

            # Mark downstream predictions stale before changing weights/normalizers.
            training_complete_file.unlink(missing_ok=True)
            artifacts.inference_marker.unlink(missing_ok=True)
            consolidation_marker(s).unlink(missing_ok=True)

            if execution.force_retrain:
                logger.print(f"[yellow]Force retrain enabled for leadtime {leadtime}.[/yellow]")
                # Remove the resume checkpoint first
                last_checkpoint.unlink(missing_ok=True)

            resume_checkpoint = (
                str(last_checkpoint)
                if last_checkpoint.exists()
                else None
            )
            if resume_checkpoint is None:
                weights_file.unlink(missing_ok=True)
            else:
                logger.print(f"[yellow]Resuming training from {resume_checkpoint}[/yellow]")

            # Calculate latitudes for loss, net and metrics
            lat_dim = train_dataset.target_ds.earthml.guessed_dims.latitude
            latitudes = torch.as_tensor(
                train_dataset.target_ds[lat_dim].values,
                dtype=torch.float32,
            )

            # ----------------------------------------------------------
            # Loss
            # ----------------------------------------------------------

            # Grid-dependent loss configuration
            net_kwargs = make_net_kwargs(s, train_dataset, region_name, latitudes)

            # Init model
            model = build_net(
                name=s.net_name,
                **net_kwargs,
            ).to(device)

            # Memory format optimization
            model.channels_last = execution.channels_last and device.type == "cuda"

            if model.channels_last:
                model = model.to(memory_format=torch.channels_last)

            logger.info("Channels-last: %s", model.channels_last)

            # ----------------------------------------------------------
            # Datamodule init
            # ----------------------------------------------------------

            # Create train datamodule including train and validation dataset split logic
            train_datamodule = SplitDataModule(
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                train_fraction=s.train_fraction,
                batch_size=s.batch_size,
                seed=member_seed,
                num_workers=execution.torch_workers,
                split_strategy=s.split_strategy,
                shuffle_train=s.shuffle_train_batch,
                pin_memory=None, # True if CUDA available
                persistent_workers=None, # True if num_workers > 0
                drop_last_train=False,
                group_batches_by_month=False,
                # group_batches_by_month=(s.normalization == "monthly"),
                train_subsamples=s.train_subsamples,
                val_subsamples=s.val_subsamples,
            )

            # Triger setup(stage="fit") in SplitDataModule to get indices (normally L.Trainer calls it internally later)
            train_datamodule.setup("fit")

            # ----------------------------------------------------------
            # Normalization
            # ----------------------------------------------------------

            if s.normalization != "full":
                raise NotImplementedError(
                    "Monthly normalization has not yet been migrated."
                )

            if resume_checkpoint is not None:
                # A checkpoint must keep the fitted statistics it was trained with. Missing or corrupt statistics are not a fresh fit
                for path in (artifacts.normalize_input, artifacts.normalize_target):
                    if not path.is_file():
                        raise FileNotFoundError(
                            f"Cannot resume training: missing fitted normalizer {path}. "
                            "Use force_retrain=True to start a fresh training run."
                        )
                normalize_input = Normalize.load(artifacts.normalize_input)
                normalize_target = Normalize.load(artifacts.normalize_target)
            else:
                normalize_input = Normalize(
                    mean=s.normalization_input_mean,
                    std=s.normalization_input_std,
                ).fit(
                    train_datamodule.train_dataset,
                    dim="x",
                    filepath=artifacts.normalize_input,
                )
                normalize_target = Normalize(
                    mean=s.normalization_target_mean,
                    std=s.normalization_target_std,
                ).fit(
                    train_datamodule.train_dataset,
                    dim="y",
                    filepath=artifacts.normalize_target,
                )

            # Source of dynamic target normalization statistics
            train_dataset.sample_target_mean = s.sample_target_mean
            train_dataset.sample_target_std = s.sample_target_std

            if val_dataset is not None:
                val_dataset.sample_target_mean = s.sample_target_mean
                val_dataset.sample_target_std = s.sample_target_std

            # Attach transformations
            train_datamodule.train_dataset.transform_x = normalize_input
            train_datamodule.train_dataset.transform_y = normalize_target

            if train_datamodule.val_dataset is not None:
                train_datamodule.val_dataset.transform_x = normalize_input
                train_datamodule.val_dataset.transform_y = normalize_target

            # ----------------------------------------------------------
            # Debug info
            # ----------------------------------------------------------

            # DEBUG dataset sample
            # dataset = train_datamodule.train_dataset

            # # Raw sample (before normalization)
            # x_raw = dataset.x[0].clone()
            # y_raw = dataset.y[0].clone()

            # # Transformed sample (after normalization)
            # x, y, mask, month = dataset[0]

            # print(f"\nSample 0 | month={month} | valid={mask.float().mean():.2%}")
            # print(f"Input: {tuple(x.shape)} | Target: {tuple(y.shape)}")

            # for label, raw, transformed, channels in (
            #     ("INPUT", x_raw, x, dataset.tensor_input_channels),
            #     ("TARGET", y_raw, y, dataset.target_channels),
            # ):
            #     print(f"\n{label}")
            #     for i, channel in enumerate(channels):
            #         a = raw[i]
            #         b = transformed[i]
            #         print(
            #             f"{i:2d} {channel.name:35s} "
            #             f"normalize={str(channel.normalize):5s} "
            #             f"raw={a.mean():8.3f} ± {a.std():7.3f} "
            #             f"norm={b.mean():8.3f} ± {b.std():7.3f} "
            #             f"Δ={(b - a).abs().mean():8.3f}"
            #         )

            # Get indices for print info
            train_idx = train_datamodule.train_indices
            val_idx = train_datamodule.val_indices

            if execution.debug_month_sampler:
                loader = train_datamodule.train_dataloader()
                dataset = train_datamodule.train_dataset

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

                for batch_index, batch_indices in enumerate(loader.batch_sampler):
                    batch_indices = torch.as_tensor(
                        batch_indices,
                        dtype=torch.long,
                    )

                    months = dataset.months[batch_indices]

                    times = sample_times[
                        batch_indices.cpu().numpy()
                    ]

                    years = pd.DatetimeIndex(times).year

                    logger.print(
                        batch_index,
                        "month:",
                        torch.unique(months).tolist(),
                        "size:",
                        len(batch_indices),
                        "unique years:",
                        len(np.unique(years)),
                        "years:",
                        np.unique(years).tolist(),
                    )

                    if batch_index >= 20:
                        break

            # ----------------------------------------------------------
            # Print recap
            # ----------------------------------------------------------

            print_training_recap(
                s=s,
                datamodule=train_datamodule,
                test_dataset=test_dataset,
                net_kwargs=net_kwargs,
                exp_ratio=exp_ratio,
                region_name=region_name,
                accelerator=accelerator,
                device=device,
                leadtime=leadtime,
                execution=execution,
                normalization_name=type(normalize_input).__name__,
                normalize_input=normalize_input,
                dry_run=execution.dry_run,
                force_retrain=execution.force_retrain,
                exp_name=exp_name,
                weights_dir=weights_dir,
                checkpoints_dir=checkpoints_dir,
                source_initialization_times=source_initialization_times,
                member=member,
            )

            # ----------------------------------------------------------
            # Profiling
            # ----------------------------------------------------------

            training_profiler = TrainingProfiler(
                mode=execution.profiling_mode,
                directory=artifacts.profiling_dir,
                suffix=suffix,
            )

            # ----------------------------------------------------------
            # Train
            # ----------------------------------------------------------

            train_trainer = L.Trainer(
                max_epochs=s.max_epochs,
                accelerator=accelerator,
                devices=1,
                precision=s.trainer_precision,

                # gradient_clip_val=1.0,  # Recommended starting value (e.g., 0.5, 1.0, 5.0)
                # gradient_clip_algorithm="norm",  # "norm" for clipping by norm, "value" for clipping by value

                log_every_n_steps=execution.log_every_n_steps,
                logger=tb_logger,
                enable_progress_bar=interactive_logging(),
                enable_model_summary=get_logging_mode() != "batch",

                accumulate_grad_batches=s.accumulate_grad_batches,
                # callbacks=[],
                # enable_checkpointing=False,
                callbacks=[
                    *init_callbacks(
                        weights_folder_path=weights_dir,
                        ckpt_folder_path=checkpoints_dir,
                        patience=s.early_stopping_patience,
                        suffix=suffix,
                    ),
                    training_profiler,
                ],
                deterministic=execution.deterministic,
                benchmark=execution.cudnn_benchmark and not execution.deterministic,
                # num_sanity_val_steps=0,
            )

            train_trainer.fit(
                model,
                datamodule=train_datamodule,
                ckpt_path=resume_checkpoint,
            )

            early_stopping = train_trainer.early_stopping_callback
            if early_stopping is not None:
                logger.info(
                    "Training finished | epochs=%d | best_val=%.6f | early_stopped=%s",
                    train_trainer.current_epoch,
                    float(early_stopping.best_score),
                    early_stopping.stopped_epoch > 0,
                )

            for path in artifacts.training_artifacts:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing training artifact: {path}")

            atomic_write_text(training_complete_file, "")

            logger.print(f"[green]Training completed successfully: {exp_name}{suffix}[/green]")
            success = True

        finally:
            for trainer in (train_trainer,):
                if trainer is not None:
                    try:
                        trainer.strategy.teardown()
                    except Exception:
                        logger.exception("Trainer teardown failed")

            train_trainer = None
            train_datamodule = None
            model = None

            try:
                tb_logger.finalize("success" if success else "failed")
            except Exception:
                logger.exception("TensorBoard finalization failed")

            gc.collect()

            if accelerator == "gpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            elif accelerator == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()


def init_callbacks(
    ckpt_folder_path: str | Path,
    weights_folder_path: str | Path,
    patience: int,
    suffix: str = "",
):
    # Initialize trainer callbacks
    callbacks = []

    # Early stopping
    callbacks.append(
        RichEarlyStopping(
            monitor="val_loss",
            patience=patience,
            verbose=get_logging_mode() != "batch",
            mode="min",
        )
    )

    # Checkpointing every N epochs
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_folder_path,
        every_n_epochs=1,
        save_last=True,
        save_top_k=1,
        filename=f"checkpoint{suffix}",
        enable_version_counter=False,
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = f"last{suffix}"
    callbacks.append(checkpoint_callback)

    # Model best weights, MUST be the last ModelCheckpoint. Can append from here since ModelCheckpoint will always be the last callbacks
    callbacks.append(
        ModelCheckpoint(
            dirpath=weights_folder_path,
            monitor="val_loss",
            save_top_k=1,
            mode="min",
            filename=f"weights{suffix}",
            enable_version_counter=False,
        )
    )

    if interactive_logging():
        callbacks.append(LearningRateChangePrinter())
        callbacks.append(RichProgressBar())
    else:
        callbacks.append(EpochLoggingCallback())

    return callbacks


def print_training_recap(
    *,
    s: Settings,
    datamodule: SplitDataModule,
    test_dataset: XarrayDataset,
    net_kwargs: dict,
    exp_ratio: tuple[int, int],
    region_name: str,
    accelerator: str,
    device: torch.device,
    leadtime: int | float | str,
    execution: ExecutionSettings,
    normalization_name: str,
    normalize_input: Normalize,
    dry_run: bool,
    force_retrain: bool,
    exp_name: str | None = None,
    weights_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    source_initialization_times: Mapping[str, Sequence] | None = None,
    member: NeuralMember | None = None,
) -> None:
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

    logger = get_logger()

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

    flat_recap = {
        "experiment.number": f"{exp_ratio[0]} / {exp_ratio[1]}",
        "experiment.name": exp_name or s.output_name,
        "experiment.leadtime": f"{leadtime} {s.leadtime_unit.value}",
        "experiment.seed": member[0] if member is not None else s.seed,
        "experiment.neural_repeat": member[1] if member is not None else None,
        "experiment.neural_member": (
            f"{s.neural_members.index(member) + 1} / {len(s.neural_members)}"
            if member is not None
            else None
        ),
        "experiment.neural_ensemble_size": (
            len(s.neural_members) if s.neural_ensemble else None
        ),
        "experiment.separate_training_by_init_period": s.separate_training_by_init_period,

        "run.dry_run": dry_run,
        "run.force_retrain": force_retrain,

        "preprocessing.interpolate_analysis": s.interpolate_analysis,

        "source.forecast": f"{s.model_fc}/{s.var_fc}",
        "source.analysis": f"{s.model_an}/{s.var_an}",

        "domain.reqested_region": f"{s.region_name} {s.region}",
        "domain.regional_training": s.regional_training,
        "domain.regional_size": (
            f"{region_name}: "
            f"lat={s.regional_training_lat_size} "
            f"x lon={s.regional_training_lon_size}"
            if s.regional_training else None
        ),
        "domain.grid_shape": tuple(train_dataset.x.shape[-2:]),

        "period.train": (
            f"{s.train_start} → {s.train_end} "
            f"({source_train_dataset.n_init_times} retained initializations)"
        ),
        "period.val": (
            f"{s.val_start} → {s.val_end} "
            f"({source_val_dataset.n_init_times} retained initializations)"
            if source_val_dataset is not None else None
        ),
        "period.test": (
            f"{s.test_start} → {s.test_end} "
            f"({test_dataset.n_init_times} retained initializations)"
        ),

        "period.train_frequency": train_init.get("frequency"),
        "period.train_source_initializations": train_init.get("source_count"),
        "period.train_retained_initializations": train_init.get("retained"),
        "period.train_source_missing_count": train_init.get("source_missing_count"),
        "period.train_source_missing_times": train_init.get("source_missing_times"),
        "period.train_excluded_count": train_init.get("excluded_count"),
        "period.train_excluded_times": train_init.get("excluded_times"),
        "period.train_first_initialization": train_init.get("first"),
        "period.train_last_initialization": train_init.get("last"),

        "period.val_frequency": val_init.get("frequency"),
        "period.val_source_initializations": val_init.get("source_count"),
        "period.val_retained_initializations": val_init.get("retained"),
        "period.val_source_missing_count": val_init.get("source_missing_count"),
        "period.val_source_missing_times": val_init.get("source_missing_times"),
        "period.val_excluded_count": val_init.get("excluded_count"),
        "period.val_excluded_times": val_init.get("excluded_times"),
        "period.val_first_initialization": val_init.get("first"),
        "period.val_last_initialization": val_init.get("last"),

        "period.test_frequency": test_init.get("frequency"),
        "period.test_source_initializations": test_init.get("source_count"),
        "period.test_retained_initializations": test_init.get("retained"),
        "period.test_source_missing_count": test_init.get("source_missing_count"),
        "period.test_source_missing_times": test_init.get("source_missing_times"),
        "period.test_excluded_count": test_init.get("excluded_count"),
        "period.test_excluded_times": test_init.get("excluded_times"),
        "period.test_first_initialization": test_init.get("first"),
        "period.test_last_initialization": test_init.get("last"),

        "dataset.train_available_samples": len(source_train_dataset),
        "dataset.val_available_samples": (
            len(source_val_dataset)
            if source_val_dataset is not None else None
        ),
        "dataset.test_available_samples": len(test_dataset),
        "dataset.samples_per_init": train_dataset.samples_per_init,
        "dataset.train_x": tuple(train_dataset.x.shape),
        "dataset.train_y": tuple(train_dataset.y.shape),
        "dataset.val_x": (
            tuple(val_dataset.x.shape)
            if val_dataset is not None else None
        ),
        "dataset.val_y": (
            tuple(val_dataset.y.shape)
            if val_dataset is not None else None
        ),
        "dataset.test_x": tuple(test_dataset.x.shape),
        "dataset.test_y": tuple(test_dataset.y.shape),

        "target.mode": s.target_mode,
        "target.clim_period": s.clim_period,
        "target.lead_period_offset": s.lead_period_offset,
        "target.torch_mask": s.torch_mask,
        "target.fill_nan_value": s.fill_nan_value,

        "ensemble.input_realization_avg": s.input_realization_avg,
        "ensemble.target_realization_avg": s.target_realization_avg,
        "ensemble.output_realizations": s.output_realizations,

        "split.strategy": s.split_strategy,
        "split.train_fraction": (
            s.train_fraction
            if s.split_strategy != "explicit" else None
        ),
        "split.train_initializations_requested": s.train_subsamples,
        "split.val_initializations_requested": s.val_subsamples,
        "split.train_samples": len(train_dataset),
        "split.val_samples": (
            len(val_dataset) if val_dataset is not None else None
        ),
        "split.train_sample_idx_span": (
            f"{train_idx[0]} → {train_idx[-1]}"
            if train_idx is not None and len(train_idx) > 0
            else None
        ),
        "split.val_sample_idx_span": (
            f"{val_idx[0]} → {val_idx[-1]}"
            if val_idx is not None and len(val_idx) > 0
            else None
        ),
        "split.shuffle_train_batch": datamodule.shuffle_train,
        "split.group_batches_by_month": datamodule.group_batches_by_month,
        "split.drop_last_train": datamodule.drop_last_train,

        "model.network": s.net_name,
        "model.net_kwargs": net_kwargs,
        "model.loss": s.loss_name,
        "model.loss_kwargs": s.loss_kwargs,
        "model.channel_representation": s.channel_representation,
        "model.init_period_dim": (
            s.init_period_dim
            if s.channel_representation == "init_period" else None
        ),
        "model.norm_layer": s.training_norm,
        "model.input_channels": tuple(
            (
                channel.name,
                channel.variable,
                channel.temporal_offset,
                channel.normalize,
            )
            for channel in train_dataset.tensor_input_channels
        ),
        "model.target_channels": tuple(
            channel.name
            for channel in train_dataset.target_channels
        ),
        "model.target_to_input_indices": (
            train_dataset.target_to_input_channel_indices()
        ),

        "training.torch_workers": execution.torch_workers,
        "training.normalization": (
            f"{normalization_name}(x), {normalization_name}(y)"
        ),
        "training.normalization_input_mean": s.normalization_input_mean,
        "training.normalization_input_std": s.normalization_input_std,
        "training.normalization_target_mean": s.normalization_target_mean,
        "training.normalization_target_std": s.normalization_target_std,
        "training.normalization_fit_initializations": train_dataset.n_init_times,
        "training.normalization_fit_samples": len(train_dataset),
        "training.normalize_input_channels": tuple(
            train_dataset.tensor_input_channels[i].name
            for i in normalize_input.included_channels
        ),

        "training.sample_target_mean": s.sample_target_mean,
        "training.sample_target_std": s.sample_target_std,
        "training.climatology_encoding": s.climatology_encoding,
        "training.climatology_error_encoding": s.climatology_error_encoding,
        "training.temporal_evolution_encoding": s.temporal_evolution_encoding,
        "training.seasonal_encoding": (
            s.seasonal_encoding
            and s.channel_representation != "init_period"
        ),
        "training.ensemble_encoding": s.ensemble_encoding,
        "training.spatial_encoding": s.spatial_encoding,
        "training.orography_encoding": s.orography_encoding,

        "training.learning_rate": s.init_learning_rate,
        "training.weight_decay": s.weight_decay,
        "training.batch_size": s.batch_size,
        "training.accumulate_grad_batches": s.accumulate_grad_batches,
        "training.effective_batch_size": (
            s.batch_size * s.accumulate_grad_batches
        ),
        "training.train_batches_per_epoch": n_train_batches,
        "training.optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "training.max_epochs": s.max_epochs,
        "training.patience": s.early_stopping_patience,
        "training.precision": s.trainer_precision,
        "training.accelerator": f"{accelerator} ({device})",

        "paths.weights_dir": weights_dir,
        "paths.checkpoints_dir": checkpoints_dir,
    }

    table = Table(
        flat_recap,
        title="Training recap",
        twocols=True,
    ).table

    log_renderable(
        table,
        logger=logger,
    )

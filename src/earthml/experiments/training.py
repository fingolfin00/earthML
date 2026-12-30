import gc
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Literal

import lightning as L
import torch
import xarray as xr
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    RichProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger

from ..base import (
    BASELINE_METRICS,
    Settings,
    atomic_write_text,
)
from ..logging import (
    diagnostic_enabled,
    get_logger,
    get_logging_mode,
    interactive_logging,
    logging_scope,
)
from ..neural import (
    BaselineDataset,
    EpochLoggingCallback,
    LearningRateChangePrinter,
    NeuralMember,
    Normalize,
    RichEarlyStopping,
    SplitDataModule,
    XarrayDataset,
    build_net,
)
from ..profiling import TrainingProfiler
from .artifacts import (
    ExperimentArtifacts,
    consolidation_marker,
    training_is_complete,
)
from .concurrency import configuration_scope
from .execution import (
    ExecutionSettings,
    configure_runtime,
)
from .orchestration import (
    TaskSelection,
    experiment_members,
    experiment_specs,
    validate_task_selection,
)
from .runner import run_experiments
from .summary import (
    print_month_sampler_diagnostics,
    print_normalization_diagnostics,
    print_training_recap,
    save_training_recap,
    training_recap,
)
from .utils import (
    LOG_EXTERNAL_LOGGERS,
    make_net_kwargs,
)

# =============================
# Training
# =============================

def train(
    s: Settings,
    *,
    execution: ExecutionSettings | None = None,
    task_keys: TaskSelection | None = None,
) -> None:
    if execution is None:
        execution = ExecutionSettings()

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
        logger.info(
            "Training configuration: %s | selected_tasks=%s",
            s.output_name,
            len(task_keys) if task_keys is not None else "all",
        )

        logger.debug(
            "Execution settings: %s",
            asdict(execution),
        )

        with configuration_scope(s, initialize=True):
            run_experiments(
                s,
                task_keys=task_keys,
                is_complete=lambda name, member: (
                    not execution.force_retrain
                    and training_is_complete(s, name, member)
                ),
                process=partial(
                    _core_train,
                    execution=execution,
                ),
                materialize_test=False,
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
    leadtime: float | str,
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

        # Validate implicit zero baseline
        if s.loss_name == "SpatialDegradationMSELoss":

            if s.target_mode not in {
                "residual",
                "residual_realization",
                "anomaly_residual",
                "anomaly_residual_realization",
            }:
                raise ValueError("SpatialDegradationMSELoss requires a residual target mode")

            if s.normalization_target_mean != 0:
                raise ValueError("SpatialDegradationMSELoss requires normalization_target_mean=0 when using an implicit zero baseline")

        # Initialize
        train_trainer = None
        model = None
        train_datamodule = None
        tb_logger = None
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

            # Mark downstream predictions stale before changing weights/normalizers
            training_complete_file.unlink(missing_ok=True)
            artifacts.inference_marker.unlink(missing_ok=True)
            consolidation_marker(s).unlink(missing_ok=True)

            if execution.force_retrain:
                logger.print(f"[yellow]Force retrain enabled for leadtime {leadtime}[/yellow]")
                last_checkpoint.unlink(missing_ok=True)

            resume_checkpoint = (
                str(last_checkpoint)
                if last_checkpoint.exists()
                else None
            )

            if resume_checkpoint is None:
                weights_file.unlink(missing_ok=True)

                # Remove stale TensorBoard history before starting
                # a new training run.
                if artifacts.tensorboard_dir.exists():
                    logger.info(
                        "Removing previous TensorBoard history: %s",
                        artifacts.tensorboard_dir,
                    )

                    shutil.rmtree(artifacts.tensorboard_dir)

            else:
                logger.print(f"[yellow]Resuming training from {resume_checkpoint}[/yellow]")

            # ----------------------------------------------------------
            # TensorBoard
            # ----------------------------------------------------------

            tb_logger = TensorBoardLogger(
                save_dir=artifacts.tensorboard_dir.parent,
                name=artifacts.tensorboard_dir.name,
                version="",
                default_hp_metric=False,
            )

            tb_logger.log_hyperparams(
                {
                    "leadtime": leadtime,
                    "network": s.net_name,
                    "loss": s.loss_name,
                    "learning_rate": s.init_learning_rate,
                    "weight_decay": s.weight_decay,
                    "batch_size": s.batch_size,
                    "effective_batch_size": s.batch_size * s.accumulate_grad_batches,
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
                    "validation_monitor": s.validation_monitor,
                    "validation_monitor_space": s.validation_monitor_space,
                }
            )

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

            # Validation monitoring
            model.validation_monitor_key = s.validation_monitor_key
            model.validation_monitor_mode = s.validation_monitor_mode

            logger.info(
                "Validation monitor: %s (%s)",
                s.validation_monitor_key,
                s.validation_monitor_mode,
            )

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
                group_batches_by_month=s.group_batches_by_month,
                group_batches_members_per_init=s.group_batches_members_per_init,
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
                # A checkpoint must keep the fitted statistics it was trained with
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

            # Metric selection is independent of checkpoint monitoring
            lon_dim = train_dataset.target_ds.earthml.guessed_dims.longitude
            longitudes = torch.as_tensor(
                train_dataset.target_ds[lon_dim].values,
            )

            model.configure_metrics(
                metrics_train=s.metrics_train,
                metrics_validation=s.metrics_validation,
                metrics_test=s.metrics_test,
                longitudes=longitudes,
            )

            validation_dataset = train_datamodule.val_dataset

            if s.metrics_validation_physical:
                model.configure_physical_validation(
                    normalize_target,
                    metrics=s.metrics_validation_physical,
                    members_per_init=s.group_batches_members_per_init,
                )

                if (
                    model.val_physical_metrics is not None
                    or model.val_physical_ensemble_metrics is not None
                ):
                    validation_dataset.return_target_stats = (
                        normalize_target.uses_sample_stats
                    )

            needs_baseline = BASELINE_METRICS.intersection(
                (*s.metrics_validation, *s.metrics_validation_physical)
            )

            if model.supervised and needs_baseline:
                train_datamodule.validation_baseline_dataset = BaselineDataset(
                    dataset=validation_dataset,
                    s=s,
                    normalize_target=normalize_target,
                    fc_clim=x_clim,
                    an_clim=y_clim,
                )

                model.configure_baseline_metrics(
                    stage="validation",
                    spatial_shape=validation_dataset.y_shape[1:],
                    normalize_target=normalize_target,
                    metrics=s.metrics_validation,
                    physical_metrics=s.metrics_validation_physical,
                )

            # ----------------------------------------------------------
            # Training diagnostics
            # ----------------------------------------------------------

            if diagnostic_enabled("normalization"):
                print_normalization_diagnostics(
                    train_datamodule.train_dataset,
                )

            if diagnostic_enabled("month_sampler"):
                print_month_sampler_diagnostics(
                    train_datamodule,
                )

            # ----------------------------------------------------------
            # Training recap
            # ----------------------------------------------------------

            recap = training_recap(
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
                normalize_input=normalize_input,
                exp_name=exp_name,
                weights_dir=weights_dir,
                checkpoints_dir=checkpoints_dir,
                source_initialization_times=source_initialization_times,
                member=member,
            )

            save_training_recap(
                recap,
                artifacts.training_recap,
            )

            print_training_recap(recap)

            logger.info(
                "Full training recap: %s",
                artifacts.training_recap,
            )

            del recap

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
                        monitor=s.validation_monitor_key,
                        mode=s.validation_monitor_mode,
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
                    "Training finished | epochs=%d | best_%s=%.6f | early_stopped=%s",
                    train_trainer.current_epoch,
                    s.validation_monitor_key,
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

            if tb_logger is not None:
                try:
                    tb_logger.finalize("success" if success else "failed")

                except Exception:
                    logger.exception("TensorBoard finalization failed")

            gc.collect()

            if accelerator == "gpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            elif accelerator == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

# =============================
# Lightning callbacks
# =============================

def init_callbacks(
    ckpt_folder_path: str | Path,
    weights_folder_path: str | Path,
    patience: int,
    suffix: str = "",
    monitor: str = "val_loss",
    mode: Literal["min", "max"] = "min",
):
    # Initialize trainer callbacks
    callbacks = []

    # Early stopping
    callbacks.append(
        RichEarlyStopping(
            monitor=monitor,
            patience=patience,
            verbose=get_logging_mode() != "batch",
            mode=mode,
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
            monitor=monitor,
            save_top_k=1,
            mode=mode,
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

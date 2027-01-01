import gc
import json
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import lightning as L
import torch
import xarray as xr
from torch.utils.data import DataLoader

from ..base import (
    BASELINE_METRICS,
    Settings,
    atomic_write_text,
    safe_chunk_spec,
    save_zarr,
)
from ..logging import (
    get_logger,
    interactive_logging,
    log_renderable,
    logging_scope,
)
from ..misc import Table
from ..neural import (
    BaselineDataset,
    MonthlyNormalize,
    NeuralMember,
    Normalize,
    XarrayDataset,
    build_net,
    convert_to_xarray,
    diagnostics,
    get_normalized_baseline,
    get_normalized_zero_correction_baseline,
    neural_member_suffix,
    resolve_target_sample_kwargs,
    save_normalized_fields,
    target_to_physical,
)
from .artifacts import (
    ExperimentArtifacts,
    consolidation_marker,
    experiment_stores,
    inference_marker,
    normalized_prediction_store,
    training_is_complete,
)
from .concurrency import configuration_scope
from .consolidation import (
    consolidate_predictions,
    prediction_records,
)
from .execution import (
    InferenceSettings,
    configure_runtime,
)
from .orchestration import (
    TaskSelection,
    experiment_members,
    experiment_specs,
    validate_task_selection,
)
from .runner import run_experiments
from .utils import (
    LOG_EXTERNAL_LOGGERS,
    make_net_kwargs,
)


def test_predictions(
    test_trainer: L.Trainer,
    s: Settings,
    model,
    dataset: XarrayDataset,
    normalize_input: Normalize | MonthlyNormalize,
    normalize_target: Normalize | MonthlyNormalize,
    dataloader: DataLoader,
    preds_store: Path,
    latitudes: torch.Tensor,
    fc_clim: xr.Dataset | None = None,
    an_clim: xr.Dataset | None = None,
    log_monthly: bool = False,
    save_normalized: bool = False,
):
    logger = get_logger()

    started_at = perf_counter()

    logger.info(
        "Generating predictions | store=%s | samples=%d",
        preds_store.name,
        len(dataset),
    )

    if (
        normalize_target.mean_spec == "sample"
        and dataset.sample_target_mean != "input"
    ):
        raise ValueError("Inference requires input-derived target sample mean")

    if (
        normalize_target.std_spec == "sample"
        and dataset.sample_target_std != "input"
    ):
        raise ValueError("Inference requires input-derived target sample std")

    test_trainer.test(
        model,
        dataloaders=dataloader,
    )

    preds_norm = model.test_preds.detach().float().cpu()
    targets_norm = model.test_targets.detach().float().cpu()
    masks = model.test_masks.detach().cpu()
    test_months = model.test_months.detach().cpu()

    del model.test_preds
    del model.test_targets
    del model.test_masks
    del model.test_months

    if torch.mps.is_available():
        torch.mps.empty_cache()

    if preds_norm.shape != targets_norm.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: "
            f"{preds_norm.shape} != {targets_norm.shape}"
        )

    # Calculate target kwargs for sample normalization mode passed to normalized_target
    target_sample_kwargs = resolve_target_sample_kwargs(
        dataset=dataset,
        normalize_input=normalize_input,
        normalize_target=normalize_target,
    )

    # ----------------------------------------------------------
    # Diagnostics
    # ----------------------------------------------------------

    baseline_norm: torch.Tensor | None = None

    # Use one baseline definition for both diagnostics and saved tensors
    # Preserve the previous behavior of skipping anomaly baselines in diagnostics when normalized saving is disabled
    if save_normalized or s.target_mode in {
        "analysis",
        "residual",
        "residual_realization",
    }:
        baseline_norm = get_normalized_baseline(
            s=s,
            dataset=dataset,
            normalize_target=normalize_target,
            target_sample_kwargs=target_sample_kwargs,
            months=test_months,
            fc_clim=fc_clim,
            an_clim=an_clim,
        )

    if (
        baseline_norm is not None
        and baseline_norm.shape != targets_norm.shape
    ):
        raise ValueError(
            "Diagnostic baseline shape mismatch: "
            f"{baseline_norm.shape} != {targets_norm.shape}"
        )

    diagnostic_table = diagnostics(
        preds=preds_norm,
        target=targets_norm,
        mask=masks,
        latitudes=latitudes,
        baseline=baseline_norm,
    )

    # ----------------------------------------------------------
    # No ML correction baseline
    # ----------------------------------------------------------

    zero_correction_norm = get_normalized_zero_correction_baseline(
        s=s,
        dataset=dataset,
        normalize_target=normalize_target,
        target_sample_kwargs=target_sample_kwargs,
        months=test_months,
    )

    if zero_correction_norm.shape != targets_norm.shape:
        raise ValueError("Zero-correction baseline shape mismatch")

    zero_diagnostics = diagnostics(
        preds=preds_norm,
        target=targets_norm,
        mask=masks,
        latitudes=latitudes,
        baseline=zero_correction_norm,
    )

    zero_table = Table(
        zero_diagnostics,
        title="Normalized diagnostics - ML contribution",
        params_name="Metric",
        nested_rows=True,
    ).table

    log_renderable(
        zero_table,
        logger=logger,
    )

    diag_table_to_print = Table(
        diagnostic_table,
        title="Normalized tensor diagnostics",
        params_name="Metric",
        nested_rows=True,
    ).table

    log_renderable(
        diag_table_to_print,
        logger=logger,
    )

    if log_monthly:
        for month in torch.unique(test_months).sort().values:
            selected = test_months == month

            month_diagnostics = diagnostics(
                preds=preds_norm[selected],
                target=targets_norm[selected],
                mask=masks[selected],
                latitudes=latitudes,
                baseline=(
                    baseline_norm[selected]
                    if baseline_norm is not None
                    else None
                ),
            )

            monthly_diag_table_to_print = Table(
                month_diagnostics,
                title=f"Normalized diagnostics - month {int(month):02d}",
                params_name="Metric",
                nested_rows=True,
            ).table

            log_renderable(
                monthly_diag_table_to_print,
                logger=logger,
            )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save normalized datasets
    if save_normalized:
        normalized_store = normalized_prediction_store(preds_store)

        input_batches = []
        target_batches = []

        for batch in dataloader:
            input_batches.append(
                batch[0].detach().float().cpu()
            )
            target_batches.append(
                batch[1].detach().float().cpu()
            )

        inputs_norm = torch.cat(input_batches, dim=0)
        targets_check = torch.cat(target_batches, dim=0)

        torch.testing.assert_close(
            targets_check,
            targets_norm,
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        )

        if baseline_norm is None:
            raise RuntimeError("Normalized baseline was not computed")

        climatological_norm = get_normalized_baseline(
            s=s,
            dataset=dataset,
            normalize_target=normalize_target,
            target_sample_kwargs=target_sample_kwargs,
            months=test_months,
            fc_clim=fc_clim,
            an_clim=an_clim,
            climatological=True,
        )

        save_normalized_fields(
            dataset=dataset,
            inputs=inputs_norm,
            targets=targets_norm,
            predictions=preds_norm,
            baseline=baseline_norm,
            filepath=normalized_store,
            baseline_zero_correction=zero_correction_norm,
            baseline_climatological=climatological_norm,
        )

        del inputs_norm, targets_check
        del input_batches, target_batches

    preds = normalize_target.inverse_tensor(
        preds_norm,
        **target_sample_kwargs,
    )

    preds_ds = convert_to_xarray(
        preds,
        dataset,
        [s.var_an],
    )

    preds_ds = preds_ds.chunk(
        safe_chunk_spec(preds_ds, dataset.input_ds)
    ).unify_chunks()

    # Reconstruct
    preds_ds = target_to_physical(
        s=s,
        target_ds=preds_ds,
        input_ds=dataset.input_ds,
        an_clim=an_clim,
    )

    save_zarr(
        preds_ds,
        preds_store,
        safe_chunk_spec(preds_ds, dataset.input_ds),
        )

    del preds_norm, preds, preds_ds
    if hasattr(model, "test_preds"):
        del model.test_preds

    logger.info(
        "Predictions saved | store=%s | normalized=%s | elapsed=%.1fs",
        preds_store.name,
        save_normalized,
        perf_counter() - started_at,
    )


def load_normalizers(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None,
) -> tuple[Normalize, Normalize]:
    """Load exactly the fitted training statistics; never refit in inference"""
    artifacts = ExperimentArtifacts(s, exp_name, member)
    return (
        Normalize.load(artifacts.normalize_input),
        Normalize.load(artifacts.normalize_target),
    )


def standard_checkpoint(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None,
    options: InferenceSettings,
) -> Path:
    return ExperimentArtifacts(s, exp_name, member).checkpoint(options.weights)


def _standard_signature(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None,
    options: InferenceSettings,
) -> str:
    artifacts = ExperimentArtifacts(s, exp_name, member)
    paths = (
        artifacts.training_marker,
        artifacts.checkpoint(options.weights),
        artifacts.normalize_input,
        artifacts.normalize_target,
    )

    return "\n".join(
        [
            # f"config={s.config_hash}",
            f"weights={options.weights}",
            f"interpolate_analysis={s.interpolate_analysis}",
            f"normalized={options.save_normalized_fields}",
            # f"deterministic={options.deterministic}",
            # f"cudnn_benchmark={options.cudnn_benchmark}",
            # f"channels_last={options.channels_last}"
        ]
        + [f"{path.name}:{path.stat().st_mtime_ns}:{path.stat().st_size}" for path in paths]
    ) + "\n"


def standard_inference_complete(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None,
    options: InferenceSettings,
) -> bool:
    marker = inference_marker(s, exp_name, member)
    if not marker.is_file() or not training_is_complete(s, exp_name, member):
        return False
    try:
        if marker.read_text() != _standard_signature(s, exp_name, member, options):
            return False
    except FileNotFoundError:
        return False

    train_store, val_store, test_store = experiment_stores(s, exp_name, member)
    stores = [train_store, test_store]

    if s.split_strategy == "explicit":
        stores.append(val_store)
    if options.save_normalized_fields:
        stores += [normalized_prediction_store(path) for path in stores]
    else:
        # Detect obsolete stores
        for path in (train_store, val_store, test_store):
            normalized = normalized_prediction_store(path)
            if normalized.exists() or normalized.is_symlink():
                return False

    return all(path.is_dir() for path in stores)


def _consolidation_manifest(
    s: Settings,
    options: InferenceSettings,
) -> dict:
    """Describe the current configuration and its expected consolidated outputs"""
    tasks = {}

    for spec in experiment_specs(s):
        for member in experiment_members(s):
            marker = inference_marker(s, spec.name, member)
            signature = _standard_signature(s, spec.name, member, options)

            if (
                not training_is_complete(s, spec.name, member)
                or marker.read_text() != signature
            ):
                raise ValueError(f"Invalid inference signature: {marker}")

            tasks[marker.relative_to(s.exp_dir).as_posix()] = signature

    suffixes = ["corrected"]
    if options.save_normalized_fields:
        suffixes.append("normalized")

    outputs = [
        f"{partition}_{suffix}.zarr"
        for partition, records in prediction_records(s).items()
        if records
        for suffix in suffixes
    ]

    if not tasks or not outputs:
        raise ValueError("No tasks or outputs to consolidate")

    return {
        "version": 1,
        # "config_hash": s.config_hash,
        "tasks": tasks,
        "outputs": sorted(outputs),
    }


def consolidation_is_complete(
    s: Settings,
    options: InferenceSettings,
) -> bool:
    """Check consolidated outputs without requiring intermediate stores.

    Caller must hold a configuration lease. A shared lease allows other
    task writers, so this is a snapshot, not a guarantee of future validity.
    """
    marker = consolidation_marker(s)

    try:
        saved = marker.read_text()
        expected = _consolidation_manifest(s, options)

        return (
            json.loads(saved) == expected
            and all(
                (s.output_dir / name).is_dir()
                for name in expected["outputs"]
            )
            and marker.read_text() == saved
        )
    except (FileNotFoundError, ValueError):
        return False


def _remove_prediction_store(path: Path) -> None:
    """
    Remove a known generated prediction store without following symlinks.

    Caller must hold the task lock for per-task stores or the exclusive
    configuration lease for combined stores.
    """
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def iter_intermediate_prediction_stores(
    s: Settings,
) -> Iterator[Path]:
    """Yield all intermediate prediction stores for a configuration."""

    for spec in experiment_specs(s):
        for member in experiment_members(s):
            artifacts = ExperimentArtifacts(
                s,
                spec.name,
                member,
            )

            yield from artifacts.intermediate_prediction_stores

def intermediate_predictions_exist(s: Settings) -> bool:
    """Check whether intermediate prediction cleanup is required."""

    return any(
        path.exists() or path.is_symlink()
        for path in iter_intermediate_prediction_stores(s)
    )


def _remove_intermediate_predictions(
    s: Settings,
) -> None:
    logger = get_logger()
    removed = 0

    for store in iter_intermediate_prediction_stores(s):
        if store.exists() or store.is_symlink():
            _remove_prediction_store(store)
            removed += 1

    logger.info(
        "Removed %d intermediate prediction stores",
        removed,
    )


def _core_inference(
    *,
    options: InferenceSettings,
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
    device: torch.device,
    accelerator: str,
    leadtime: float,
    member: NeuralMember | None,
) -> None:
    logger = get_logger()
    artifacts = ExperimentArtifacts(s, exp_name, member)
    suffix = artifacts.suffix
    marker = artifacts.inference_marker

    with logging_scope(
        logger,
        artifacts.logs,
        name=f"inference_run{suffix}",
        external_loggers=LOG_EXTERNAL_LOGGERS,
    ):
        logger.print(f"Inference {exp_ratio[0]}/{exp_ratio[1]}: {exp_name}{suffix}")

        # The runner holds the task lock. Revalidate after acquiring it
        if not artifacts.training_is_complete():
            raise RuntimeError(f"Training is incomplete: {exp_name}{suffix}")
        if not artifacts.checkpoint(options.weights).is_file():
            raise FileNotFoundError(artifacts.checkpoint(options.weights))

        # Never leave an old success marker behind on a failed overwrite
        marker.unlink(missing_ok=True)
        consolidation_marker(s).unlink(missing_ok=True)

        if not options.save_normalized_fields:
            for path in artifacts.prediction_stores:
                _remove_prediction_store(normalized_prediction_store(path))

        signature = _standard_signature(s, exp_name, member, options)
        checkpoint = standard_checkpoint(s, exp_name, member, options)

        normalize_input, normalize_target = load_normalizers(s, exp_name, member)

        lat_dim = train_dataset.target_ds.earthml.guessed_dims.latitude
        latitudes = torch.as_tensor(train_dataset.target_ds[lat_dim].values, dtype=torch.float32)

        net_kwargs = make_net_kwargs(s, train_dataset, region_name, latitudes)

        member_seed = member[0] if member is not None else s.seed
        L.seed_everything(member_seed, workers=True)

        model = None
        trainer = None
        try:
            template_model = build_net(name=s.net_name, **net_kwargs)

            model = type(template_model).load_from_checkpoint(
                checkpoint,
                strict=False,
                **net_kwargs,
            ).to(device)

            del template_model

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

            model.channels_last = options.channels_last and device.type == "cuda"
            if model.channels_last:
                model = model.to(memory_format=torch.channels_last)

            logger.print(f"Testing with {options.weights} weights: {checkpoint}")

            trainer = L.Trainer(
                accelerator=accelerator,
                devices=1,
                precision=s.trainer_precision,
                deterministic=options.deterministic,
                benchmark=(
                    options.cudnn_benchmark
                    and not options.deterministic
                ),
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=interactive_logging(),
            )

            train_store, val_store, test_store = experiment_stores(
                s,
                exp_name,
                member,
            )

            # Match the original training script: full held-out, validation and training periods
            for dataset, store in (
                (test_dataset, test_store),
                (val_dataset, val_store),
                (train_dataset, train_store),
            ):
                if dataset is None:
                    continue

                dataset.transform_x = normalize_input
                dataset.transform_y = normalize_target

                dataset.sample_target_mean = "input"
                dataset.sample_target_std = "input"

                evaluation_dataset = dataset

                if model.supervised and BASELINE_METRICS.intersection(s.metrics_test):
                    evaluation_dataset = BaselineDataset(
                        dataset=dataset,
                        s=s,
                        normalize_target=normalize_target,
                        fc_clim=x_clim,
                        an_clim=y_clim,
                    )

                    model.configure_baseline_metrics(
                        stage="test",
                        spatial_shape=dataset.y_shape[1:],
                        metrics=s.metrics_test,
                    )

                if (
                    s.loss_name in {
                        "EmpiricalCRPSLoss",
                        "GeoMaskedEnsembleMeanMSELoss",
                    }
                    and s.channel_representation != "realization"
                ):
                    members_per_init = s.group_batches_members_per_init

                    if (
                        members_per_init is None
                        or dataset.samples_per_init
                        % members_per_init != 0
                    ):
                        raise ValueError("Test ensemble size is incompatible with CRPS batch grouping")

                dataloader = DataLoader(
                    evaluation_dataset,
                    batch_size=s.batch_size,
                    num_workers=options.torch_workers,
                    shuffle=False,
                    pin_memory=(accelerator == "gpu"),
                    persistent_workers=False,
                )

                test_predictions(
                    test_trainer=trainer,
                    s=s,
                    model=model,
                    dataset=dataset,
                    normalize_input=normalize_input,
                    normalize_target=normalize_target,
                    dataloader=dataloader,
                    preds_store=store,
                    latitudes=latitudes,
                    fc_clim=x_clim,
                    an_clim=y_clim,
                    log_monthly=options.log_monthly,
                    save_normalized=options.save_normalized_fields,
                )

                del dataloader, evaluation_dataset

            if signature != _standard_signature(s, exp_name, member, options):
                raise RuntimeError("Training artifacts changed during inference")

            atomic_write_text(marker, signature)
            if not standard_inference_complete(s, exp_name, member, options):
                marker.unlink(missing_ok=True)
                raise RuntimeError(f"Incomplete prediction outputs: {exp_name}{suffix}")

            logger.print(f"[green]Inference completed: {exp_name}{suffix}[/green]")

        finally:
            if trainer is not None:
                trainer.strategy.teardown()

            trainer = model = None
            gc.collect()

            if accelerator == "gpu":
                torch.cuda.empty_cache()
            elif accelerator == "mps":
                torch.mps.empty_cache()


def infer_standard_setting(
    s: Settings,
    *,
    options: InferenceSettings | None = None,
    consolidate: bool = True,
    task_keys: TaskSelection | None = None,
) -> None:
    if options is None:
        options = InferenceSettings()

    if task_keys is not None and consolidate:
        raise ValueError("Selected-task inference requires consolidate=False")

    specs = list(experiment_specs(s))
    members = experiment_members(s)
    validate_task_selection(specs, members, task_keys)
    configure_runtime(options)
    logger = get_logger()

    with logging_scope(
        logger,
        s.exp_dir / "logs",
        name="inference",
        external_loggers=LOG_EXTERNAL_LOGGERS,
    ):
        logger.info(
            "Inference configuration: %s | selected_tasks=%s",
            s.output_name,
            len(task_keys) if task_keys is not None else "all",
        )

        logger.debug(
            "Inference settings: %s",
            asdict(options),
        )

        with configuration_scope(s):
            def is_complete(name: str, member: NeuralMember | None) -> bool:
                if not training_is_complete(s, name, member):
                    raise RuntimeError(f"Training is incomplete: {s.exp_dir / name}{neural_member_suffix(member)}")

                checkpoint = standard_checkpoint(s, name, member, options)
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)

                return (
                    not options.force_inference
                    and standard_inference_complete(s, name, member, options)
                )

            if (
                not options.force_inference
                and consolidation_is_complete(s, options)
            ):
                logger.info("Consolidated predictions already complete: %s", s.output_name)
            else:
                run_experiments(
                    s,
                    task_keys=task_keys,
                    is_complete=is_complete,
                    process=partial(_core_inference, options=options),
                    compute_climatologies=options.save_normalized_fields,
                )
        if consolidate:
            consolidate_setting(s, options=options)


def consolidate_setting(
    s: Settings,
    *,
    options: InferenceSettings | None = None,
) -> None:
    """Validate complete inference outputs and consolidate a configuration"""

    if options is None:
        options = InferenceSettings()

    logger = get_logger()

    with logging_scope(
        logger,
        s.exp_dir / "logs",
        name="consolidation",
        external_loggers=LOG_EXTERNAL_LOGGERS,
    ), configuration_scope(s, exclusive=True):
        if consolidation_is_complete(s, options):
            logger.info(
                "Consolidated predictions already complete: %s",
                s.output_name,
            )

            if options.remove_intermediate_predictions:
                _remove_intermediate_predictions(s)

            return

        consolidation_marker(s).unlink(missing_ok=True)

        for spec in experiment_specs(s):
            for member in experiment_members(s):
                if not standard_inference_complete(
                    s, spec.name, member, options
                ):
                    raise RuntimeError(
                        f"Inference incomplete: "
                        f"{spec.name}{neural_member_suffix(member)}"
                    )

        # Only consolidation may modify combined stores
        if not options.save_normalized_fields:
            for partition in ("train", "val", "test"):
                _remove_prediction_store(
                    s.output_dir / f"{partition}_normalized.zarr",
                )

        for partition, records in prediction_records(s).items():
            if not records:
                continue

            consolidate_predictions(
                s=s,
                data_type=partition,
                pred_records=records,
            )

            if options.save_normalized_fields:
                normalized = [
                    (
                        lt, period, region, member,
                        normalized_prediction_store(path),
                    )
                    for lt, period, region, member, path in records
                ]

                consolidate_predictions(
                    s=s,
                    data_type=partition,
                    pred_records=normalized,
                    output_suffix="normalized",
                )

        manifest = _consolidation_manifest(s, options)
        for name in manifest["outputs"]:
            if not (s.output_dir / name).is_dir():
                raise RuntimeError(f"Missing consolidated output: {name}")

        atomic_write_text(
            consolidation_marker(s),
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )

        logger.print(f"[green]Consolidation completed: {s.output_name}[/green]")

        # Remove intermediate stores only after successful consolidation
        if options.remove_intermediate_predictions:
            _remove_intermediate_predictions(s)

from collections.abc import Callable
from itertools import groupby

import gc
import torch
import xarray as xr

from ..base import Settings
from ..neural import (
    XarrayDataset,
    XarrayPair,
    LeadtimeDatasets,
    NeuralMember,
    dataset_kwargs_from_settings,
    make_leadtime_datasets,
    make_init_month_dataset,
    select_region,
    select_region_pair,
    drop_zero_valid_target_samples,
)
from ..logging import get_logger
from .execution import resolve_accelerator_and_device
from .artifacts import ExperimentArtifacts
from .orchestration import (
    TaskSelection,
    experiment_specs,
    experiment_members,
    validate_task_selection,
)


def run_experiments(
    s: Settings,
    *,
    is_complete: Callable[[str, NeuralMember | None], bool],
    process: Callable[..., None],
    compute_climatologies: bool = False,
    task_keys: TaskSelection | None = None,
) -> None:
    """Prepare datasets once per leadtime and dispatch pending subexperiments.

    Training and inference supply their own completion checks and processing.
    task_keys=None runs all tasks; otherwise only the selected names/members
    are considered, without altering Settings or loading unselected leadtimes.
    Caller must hold a shared configuration lease. Each callback runs under
    the exclusive lock for that model. Both the initial completion check
    and the recheck before processing hold the individual task lock.
    is_complete must not acquire the task lock itself.
    """
    logger = get_logger()
    accelerator, device = resolve_accelerator_and_device()
    if accelerator == "gpu":
        torch.set_float32_matmul_precision("high")

    dataset_kwargs = dataset_kwargs_from_settings(s)
    neural_members = experiment_members(s)
    specs = list(experiment_specs(s))
    validate_task_selection(specs, neural_members, task_keys)
    total_exps = len(specs)

    for lt, group in groupby(enumerate(specs, start=1), key=lambda item: item[1].leadtime):
        pending_experiments = []
        for exp_number, spec in group:
            selected_members = tuple(
                member for member in neural_members
                if task_keys is None or (spec.name, member) in task_keys
            )
            if not selected_members:
                continue
            # Completed task must be checked under its lock
            # Release before preparing data, then recheck pending tasks
            pending_members = []
            for member in selected_members:
                artifacts = ExperimentArtifacts(s, spec.name, member)
                with artifacts.lock():
                    if not is_complete(spec.name, member):
                        pending_members.append(member)

            members = tuple(pending_members)
            if members:
                pending_experiments.append((exp_number, spec, members))
            else:
                logger.print(
                    f"[green]Skipping experiment {exp_number}/{total_exps}: "
                    f"{spec.name} is already complete.[/green]"
                )

        if not pending_experiments:
            continue

        defer_dataset_creation = (
            s.regional_training
            or s.separate_training_by_init_period is not None
        )

        dataset_d: LeadtimeDatasets | None = None

        regional_views: dict[str, tuple[
            XarrayPair, XarrayPair | None, XarrayPair,
            xr.Dataset | None, xr.Dataset | None,
        ]] = {}

        orography_ds = None
        train_dataset = val_dataset = test_dataset = None

        try:
            orography_ds = (
                xr.open_zarr(s.orography_path)
                if s.orography_encoding and s.orography_path is not None
                else None
            )

            dataset_d = make_leadtime_datasets(
                s=s,
                leadtime=lt,
                interpolate_analysis=s.interpolate_analysis,
                materialize=False,
                orography_ds=orography_ds,
                defer_dataset_creation=defer_dataset_creation,
                compute_climatologies=compute_climatologies,
            )

            for exp_number, spec, members in pending_experiments:
                exp_name = spec.name
                regional_name, regional_location = spec.region_name, spec.region
                init_period = spec.init_period

                if defer_dataset_creation:
                    train_pair = dataset_d["train"]
                    val_pair = dataset_d["val"]
                    test_pair = dataset_d["test"]

                    if isinstance(train_pair, XarrayDataset):
                        raise TypeError("Expected raw train xarray pair")
                    if isinstance(test_pair, XarrayDataset):
                        raise TypeError("Expected raw test xarray pair")
                    if (
                        val_pair is not None
                        and isinstance(val_pair, XarrayDataset)
                    ):
                        raise TypeError("Expected raw validation xarray pair")

                    # Select/filter each region only once per leadtime. The
                    # resulting datasets remain lazy views backed by the common
                    # leadtime datasets. Region-specific valid-sample filtering
                    # preserves the behavior of the previous region-first path.
                    if regional_name not in regional_views:
                        regional_train_pair = select_region_pair(
                            train_pair,
                            regional_location,
                        )
                        regional_test_pair = select_region_pair(
                            test_pair,
                            regional_location,
                        )
                        regional_val_pair = (
                            select_region_pair(val_pair, regional_location)
                            if val_pair is not None
                            else None
                        )

                        train_x, train_y = drop_zero_valid_target_samples(
                            regional_train_pair["x"],
                            regional_train_pair["y"],
                            label=f"train ({regional_name})",
                        )
                        test_x, test_y = drop_zero_valid_target_samples(
                            regional_test_pair["x"],
                            regional_test_pair["y"],
                            label=f"test ({regional_name})",
                        )

                        regional_train_pair = {"x": train_x, "y": train_y}
                        regional_test_pair = {"x": test_x, "y": test_y}

                        if regional_val_pair is not None:
                            val_x, val_y = drop_zero_valid_target_samples(
                                regional_val_pair["x"],
                                regional_val_pair["y"],
                                label=f"validation ({regional_name})",
                            )
                            regional_val_pair = {"x": val_x, "y": val_y}

                        regional_x_clim = (
                            select_region(
                                dataset_d["x_clim"],
                                regional_location,
                            )
                            if dataset_d["x_clim"] is not None
                            else None
                        )
                        regional_y_clim = (
                            select_region(
                                dataset_d["y_clim"],
                                regional_location,
                            )
                            if dataset_d["y_clim"] is not None
                            else None
                        )

                        regional_views[regional_name] = (
                            regional_train_pair,
                            regional_val_pair,
                            regional_test_pair,
                            regional_x_clim,
                            regional_y_clim,
                        )
                    else:
                        (
                            regional_train_pair,
                            regional_val_pair,
                            regional_test_pair,
                            regional_x_clim,
                            regional_y_clim,
                        ) = regional_views[regional_name]

                    if init_period is None:
                        train_dataset = XarrayDataset(
                            regional_train_pair["x"],
                            regional_train_pair["y"],
                            **dataset_kwargs,
                        )
                        test_dataset = XarrayDataset(
                            regional_test_pair["x"],
                            regional_test_pair["y"],
                            **dataset_kwargs,
                        )
                        val_dataset = (
                            XarrayDataset(
                                regional_val_pair["x"],
                                regional_val_pair["y"],
                                **dataset_kwargs,
                            )
                            if regional_val_pair is not None
                            else None
                        )
                    else:
                        month = int(init_period)
                        logger.print(
                            f"Generating datasets for initialization month {month}"
                        )

                        train_dataset = make_init_month_dataset(
                            regional_train_pair["x"],
                            regional_train_pair["y"],
                            month,
                            dataset_kwargs=dataset_kwargs,
                        )
                        test_dataset = make_init_month_dataset(
                            regional_test_pair["x"],
                            regional_test_pair["y"],
                            month,
                            dataset_kwargs=dataset_kwargs,
                        )

                        val_dataset = None
                        if regional_val_pair is not None:
                            val_dataset = make_init_month_dataset(
                                regional_val_pair["x"],
                                regional_val_pair["y"],
                                month,
                                dataset_kwargs=dataset_kwargs,
                            )

                    x_clim = regional_x_clim
                    y_clim = regional_y_clim
                else:
                    train_dataset = dataset_d["train"]
                    val_dataset = dataset_d["val"]
                    test_dataset = dataset_d["test"]

                    if not isinstance(train_dataset, XarrayDataset):
                        raise TypeError("Expected a full training XarrayDataset")
                    if not isinstance(test_dataset, XarrayDataset):
                        raise TypeError("Expected a full test XarrayDataset")
                    if (
                        val_dataset is not None
                        and not isinstance(val_dataset, XarrayDataset)
                    ):
                        raise TypeError(
                            "Expected a full validation XarrayDataset"
                        )

                    x_clim = dataset_d["x_clim"]
                    y_clim = dataset_d["y_clim"]

                try:
                    for member in members:
                        artifacts = ExperimentArtifacts(s, exp_name, member)
                        logger.debug("Acquiring task lock: %s", artifacts.lock_path)
                        with artifacts.lock():
                            logger.debug("Acquired task lock: %s", artifacts.lock_path)
                            # A different process may have completed this task
                            # while we were preparing the leadtime datasets.
                            if is_complete(exp_name, member):
                                logger.print(
                                    f"[green]Skipping {exp_name}{artifacts.suffix}: "
                                    "completed by another execution.[/green]"
                                )
                                continue
                            try:
                                process(
                                    s=s,
                                    exp_name=exp_name,
                                    region_name=regional_name,
                                    exp_ratio=(exp_number, total_exps),
                                    train_dataset=train_dataset,
                                    val_dataset=val_dataset,
                                    test_dataset=test_dataset,
                                    x_clim=x_clim,
                                    y_clim=y_clim,
                                    source_initialization_times=dataset_d["source_initialization_times"],
                                    device=device,
                                    accelerator=accelerator,
                                    leadtime=lt,
                                    member=member,
                                )
                            finally:
                                # Reusing a dataset across members must not carry
                                # over the preceding model's transformations.
                                for dataset in (train_dataset, val_dataset, test_dataset):
                                    if dataset is not None:
                                        dataset.transform_x = None
                                        dataset.transform_y = None
                                        dataset.sample_target_mean = s.sample_target_mean
                                        dataset.sample_target_std = s.sample_target_std
                finally:
                    for dataset in (train_dataset, val_dataset, test_dataset):
                        if dataset is not None:
                            dataset.transform_x = None
                            dataset.transform_y = None
                            dataset.sample_target_mean = s.sample_target_mean
                            dataset.sample_target_std = s.sample_target_std

                    train_dataset = val_dataset = test_dataset = None
                    if defer_dataset_creation:
                        del x_clim, y_clim
                        gc.collect()

        finally:
            regional_views.clear()

            if dataset_d is not None:
                for key in ("train", "val", "test"):
                    dataset = dataset_d[key]
                    if dataset is None:
                        continue

                    datasets = (
                        (dataset.input_ds, dataset.target_ds)
                        if isinstance(dataset, XarrayDataset)
                        else (dataset["x"], dataset["y"])
                    )

                    for ds in datasets:
                        try:
                            ds.close()
                        except Exception:
                            pass

                for clim_ds in (dataset_d["x_clim"], dataset_d["y_clim"]):
                    if clim_ds is not None:
                        try:
                            clim_ds.close()
                        except Exception:
                            pass

                del dataset_d

            if orography_ds is not None:
                try:
                    orography_ds.close()
                except Exception:
                    pass

            gc.collect()

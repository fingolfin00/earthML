from pathlib import Path
from typing import Literal

import gc

import numpy as np
import xarray as xr

from ..base import (
    Settings,
    open_zarr,
    safe_chunk_spec,
    save_zarr,
)
from ..neural import NeuralMember
from ..logging import get_logger

from .orchestration import experiment_specs, experiment_members
from .artifacts import experiment_stores


PredictionRecord = tuple[int | float, int | None, str, NeuralMember | None, Path]


def prediction_records(
    s: Settings,
) -> dict[str, list[PredictionRecord]]:
    records = {"train": [], "val": [], "test": []}

    for spec in experiment_specs(s):
        for member in experiment_members(s):
            for partition, path in zip(
                records, experiment_stores(s, spec.name, member), strict=True,
            ):
                if partition == "val" and s.split_strategy != "explicit":
                    continue

                records[partition].append(
                    (spec.leadtime, spec.init_period, spec.region_name, member, path)
                )

    return records


def add_or_set_leadtime(
    ds: xr.Dataset,
    lt: int | float,
) -> xr.Dataset:
    # If leadtime already exists as a dimension, select/squeeze it
    if "leadtime" in ds.dims:
        if ds.sizes["leadtime"] == 1:
            ds = ds.isel(leadtime=0, drop=True)
        else:
            raise ValueError(f"Expected one leadtime in saved prediction, got {ds.sizes['leadtime']}")

    # If leadtime exists only as a scalar coordinate or variable, remove it
    if "leadtime" in ds.coords:
        ds = ds.drop_vars("leadtime")
    elif "leadtime" in ds.data_vars:
        ds = ds.drop_vars("leadtime")

    return ds.expand_dims(leadtime=[lt])


def consolidate_predictions(
    s: Settings,
    data_type: Literal["train", "val", "test"],
    pred_records: list[PredictionRecord],
    output_suffix: str = "corrected",
) -> None:
    """Combine one partition; caller must hold the exclusive configuration lease"""
    if not pred_records:
        return

    logger = get_logger()

    records_by_leadtime: dict[
        int | float,
        list[tuple[int | None, str, NeuralMember | None, Path]],
    ] = {}

    for leadtime, init_period, regional_name, member, path in pred_records:
        records_by_leadtime.setdefault(
            leadtime,
            [],
        ).append(
            (init_period, regional_name, member, path)
        )

    leadtime_datasets: list[xr.Dataset] = []
    for leadtime in sorted(records_by_leadtime):
        records_for_leadtime = records_by_leadtime[leadtime]

        records_by_init_period: dict[
            int | None,
            list[tuple[str, NeuralMember | None, Path]],
        ] = {}

        for init_period, regional_name, member, path in records_for_leadtime:
            records_by_init_period.setdefault(
                init_period,
                [],
            ).append(
                (regional_name, member, path)
            )

        init_period_datasets: list[xr.Dataset] = []

        for init_period in sorted(
            records_by_init_period,
            key=lambda value: (
                int(value) if value is not None else 0
            ),
        ):
            regional_records = records_by_init_period[init_period]

            regional_datasets: list[xr.Dataset] = []
            records_by_region: dict[
                str,
                list[tuple[NeuralMember | None, Path]],
            ] = {}

            for regional_name, member, path in regional_records:
                records_by_region.setdefault(
                    regional_name,
                    [],
                ).append((member, path))

            for regional_name in sorted(records_by_region):

                member_records = records_by_region[regional_name]

                member_datasets = []
                member_seeds = []
                member_repeats = []

                for member, path in sorted(
                    member_records,
                    key=lambda item: (
                        item[0] if item[0] is not None else (-1, -1)
                    ),
                ):
                    if not path.exists():
                        raise FileNotFoundError(
                            f"Missing {data_type} prediction store for "
                            f"leadtime={leadtime}, "
                            f"init_period={init_period}, "
                            f"region={regional_name}, "
                            f"member={member}: {path}"
                        )

                    member_datasets.append(open_zarr(path))

                    if member is not None:
                        member_seeds.append(member[0])
                        member_repeats.append(member[1])

                if s.neural_ensemble:
                    combined_members = xr.concat(
                        member_datasets,
                        dim=xr.IndexVariable(
                            "neural_member",
                            np.arange(len(member_datasets)),
                        ),
                        coords="minimal",
                        compat="equals",
                        join="exact",
                    )

                    combined_members = combined_members.assign_coords(
                        neural_seed=(
                            "neural_member",
                            member_seeds,
                        ),
                        neural_repeat=(
                            "neural_member",
                            member_repeats,
                        ),
                    )

                else:
                    if len(member_datasets) != 1:
                        raise ValueError(
                            "Expected exactly one prediction dataset "
                            "when neural ensemble mode is disabled."
                        )

                    combined_members = member_datasets[0]

                regional_datasets.append(combined_members)

            if len(regional_datasets) == 1:
                combined_regions = regional_datasets[0]
            else:
                combined_regions = xr.combine_by_coords(
                    regional_datasets,
                    combine_attrs="override",
                    data_vars="all",
                    coords="minimal",
                    compat="override",
                    join="exact",
                )

                for dim in ("latitude", "longitude"):
                    if dim in combined_regions.coords:
                        _, unique_indices = np.unique(
                            combined_regions[dim].values,
                            return_index=True,
                        )

                        if len(unique_indices) != combined_regions.sizes[dim]:
                            combined_regions = combined_regions.isel(
                                {
                                    dim: np.sort(unique_indices),
                                }
                            )

            init_period_datasets.append(combined_regions)

        if len(init_period_datasets) == 1:
            combined_periods = init_period_datasets[0]
        else:
            combined_periods = xr.concat(
                init_period_datasets,
                dim="time",
                coords="minimal",
                compat="override",
                join="exact",
            )

            combined_periods = combined_periods.sortby("time")

            time_values = combined_periods["time"].values

            if np.unique(time_values).size != time_values.size:
                _, duplicate_counts = np.unique(
                    time_values,
                    return_counts=True,
                )

                raise ValueError(
                    f"Duplicate initialization times while combining "
                    f"{data_type} predictions for "
                    f"leadtime={leadtime}. "
                    f"Maximum duplicate count="
                    f"{duplicate_counts.max()}"
                )

        combined_periods = add_or_set_leadtime(
            combined_periods,
            leadtime,
        )

        leadtime_datasets.append(combined_periods)

    combined_preds = xr.concat(
        leadtime_datasets,
        dim="leadtime",
        coords="minimal",
        compat="override",
        join="outer",
    )

    combined_preds = combined_preds.sortby("leadtime")

    combined_preds = combined_preds.chunk(
        safe_chunk_spec(combined_preds)
    )

    combined_preds["leadtime"].attrs.update(
        {
            "long_name": "forecast lead time",
            "units": s.leadtime_unit.value,
        }
    )

    combined_preds["time"].attrs.update(
        {
            "long_name": "forecast initialization time",
            "standard_name": "forecast_reference_time",
        }
    )

    output_store = (
        s.output_dir / f"{data_type}_{output_suffix}.zarr"
    )

    save_zarr(
        combined_preds,
        output_store,
        chunks={"leadtime": 1},
    )

    logger.print(
        f"[green]Final combined {data_type} predictions: "
        f"{dict(combined_preds.sizes)}[/green]"
    )

    for ds in leadtime_datasets:
        try:
            ds.close()
        except Exception:
            pass

    del leadtime_datasets, combined_preds
    gc.collect()


def combine_predictions(
    prediction_paths: list[tuple[int | float, Path]],
    output_path: Path,
) -> None:
    """Combine custom-window stores; caller coordinates access to output_path"""
    datasets = []

    try:
        for leadtime, path in prediction_paths:
            ds = open_zarr(path)
            ds = add_or_set_leadtime(ds, leadtime)
            datasets.append(ds)

        combined = xr.concat(
            datasets,
            dim="leadtime",
            coords="minimal",
            compat="override",
            join="outer",
        ).sortby("leadtime")

        combined = combined.chunk(
            safe_chunk_spec(combined)
        )

        save_zarr(
            combined,
            output_path,
            chunks={"leadtime": 1},
        )

        get_logger().print(
            "Saved combined predictions:",
            output_path,
            dict(combined.sizes),
        )

    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass

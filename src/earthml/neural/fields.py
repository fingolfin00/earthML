from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
import torch

from ..base.definitions import TimeRangeSplit
from ..base.settings import Settings
from ..base.datasets import (
    open_zarr,
    save_zarr,
    safe_chunk_spec,
    select_time_range,
)
from ..base.fields import Fields

from .dataset import XarrayDataset


def save_normalized_fields(
    dataset: XarrayDataset,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    baseline: torch.Tensor,
    filepath: Path,
    baseline_zero_correction: torch.Tensor | None = None,
) -> None:
    """Save normalized NN tensors with coordinates and validity masks."""

    # ------------------------------------------------------
    # Validate tensor shapes
    # ------------------------------------------------------

    if inputs.ndim != 4 or targets.ndim != 4 or predictions.ndim != 4:
        raise ValueError(
            "Expected normalized tensors with shape (N,C,H,W)"
        )

    if targets.shape != predictions.shape:
        raise ValueError("Target/prediction shape mismatch")

    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("Input/target sample count mismatch")

    if baseline.shape != targets.shape:
        raise ValueError(
            f"Baseline/target shape mismatch: "
            f"{baseline.shape} != {targets.shape}"
        )

    if (
        baseline_zero_correction is not None
        and baseline_zero_correction.shape != targets.shape
    ):
        raise ValueError(
            "Zero-correction baseline/target shape mismatch"
        )

    # ------------------------------------------------------
    # Reference dataset and coordinates
    # ------------------------------------------------------

    ref_ds = dataset.input_ds

    time_dim = ref_ds.earthml.guessed_dims.time
    lat_dim = ref_ds.earthml.guessed_dims.latitude
    lon_dim = ref_ds.earthml.guessed_dims.longitude

    if time_dim is None or lat_dim is None or lon_dim is None:
        raise ValueError(
            "Cannot determine input dataset dimensions"
        )

    times = np.asarray(ref_ds[time_dim].values)
    n_times = len(times)
    n_samples_per_init = dataset.samples_per_init

    if inputs.shape[0] != n_times * n_samples_per_init:
        raise ValueError(
            "Cannot reshape normalized tensors into "
            "initialization times: "
            f"{inputs.shape[0]} != "
            f"{n_times} * {n_samples_per_init}"
        )

    if inputs.shape[-2:] != (
        len(ref_ds[lat_dim]),
        len(ref_ds[lon_dim]),
    ):
        raise ValueError(
            "Input grid does not match dataset coordinates"
        )

    if targets.shape[-2:] != inputs.shape[-2:]:
        raise ValueError("Input and target grids differ")

    # ------------------------------------------------------
    # Validity masks
    # ------------------------------------------------------

    input_mask = dataset.x_mask.detach().cpu().bool()
    target_mask = dataset.y_mask.detach().cpu().bool()

    if dataset.pass_mask_as_input_extra_channel:
        n_extra_channels = (
            1
            if dataset.channel_representation == "realization"
            else input_mask.shape[1]
        )

        extra_mask = torch.ones(
            (
                input_mask.shape[0],
                n_extra_channels,
                input_mask.shape[2],
                input_mask.shape[3],
            ),
            dtype=torch.bool,
        )

        input_mask = torch.cat(
            [input_mask, extra_mask],
            dim=1,
        )

    if input_mask.shape != inputs.shape:
        raise ValueError(
            f"Input mask shape mismatch: "
            f"{input_mask.shape} != {inputs.shape}"
        )

    if target_mask.shape != targets.shape:
        raise ValueError(
            f"Target mask shape mismatch: "
            f"{target_mask.shape} != {targets.shape}"
        )

    # ------------------------------------------------------
    # Reshape tensors
    # ------------------------------------------------------

    def reshape(tensor: torch.Tensor) -> np.ndarray:
        tensor = tensor.detach().cpu()

        if tensor.dtype != torch.bool:
            tensor = tensor.float()

        values = tensor.numpy()

        return values.reshape(
            n_times,
            n_samples_per_init,
            values.shape[1],
            values.shape[2],
            values.shape[3],
        )

    input_dims = (
        time_dim,
        "sample_within_init",
        "input_channel",
        lat_dim,
        lon_dim,
    )

    target_dims = (
        time_dim,
        "sample_within_init",
        "target_channel",
        lat_dim,
        lon_dim,
    )

    # ------------------------------------------------------
    # Construct normalized dataset
    # ------------------------------------------------------

    ds = xr.Dataset(
        data_vars={
            "input": (
                input_dims,
                reshape(inputs),
            ),
            "target": (
                target_dims,
                reshape(targets),
            ),
            "prediction": (
                target_dims,
                reshape(predictions),
            ),
            "baseline": (
                target_dims,
                reshape(baseline),
            ),
            "input_mask": (
                input_dims,
                reshape(input_mask),
            ),
            "target_mask": (
                target_dims,
                reshape(target_mask),
            ),
        },
        coords={
            time_dim: times,
            "sample_within_init": np.arange(n_samples_per_init),
            "input_channel": np.arange(inputs.shape[1]),
            "target_channel": np.arange(targets.shape[1]),
            lat_dim: ref_ds[lat_dim].values,
            lon_dim: ref_ds[lon_dim].values,
        },
        attrs={
            "description": (
                "Normalized NN input, target, prediction "
                "and original-forecast baseline"
            ),
        },
    )

    if baseline_zero_correction is not None:
        ds["baseline_zero_correction"] = (
            target_dims,
            reshape(baseline_zero_correction),
        )

    # ------------------------------------------------------
    # Remove singleton sample dimension
    # ------------------------------------------------------

    if n_samples_per_init == 1:
        ds = ds.isel(
            sample_within_init=0,
            drop=True,
        )

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    ds = ds.chunk(
        safe_chunk_spec(ds, ref_ds)
    ).unify_chunks()

    save_zarr(
        ds,
        filepath,
        safe_chunk_spec(ds, ref_ds),
    )


def get_normalized_dataset(
    s: Settings,
    split: Literal["train", "val", "test"],
    leadtime: int | None = None,
    inference_period: TimeRangeSplit | tuple[str, str] | None = None,
    neural_member: int | None = None,
) -> xr.Dataset:
    """Load saved normalized neural-network fields."""

    if inference_period is None:
        path = s.output_dir / f"{split}_normalized.zarr"

    else:
        if split != "test":
            raise ValueError(
                "Custom inference normalized datasets "
                "use the test split."
            )

        start, end = select_time_range(
            s,
            inference_period,
        )

        path = (
            s.exp_dir
            / "inference"
            / f"{start}_{end}"
            / "test_normalized.zarr"
        )

    if not path.exists():
        raise FileNotFoundError(
            f"Normalized fields not found: {path}"
        )

    ds = open_zarr(path)

    # ------------------------------------------------------
    # Validate required fields
    # ------------------------------------------------------

    required = {
        "input",
        "target",
        "prediction",
        "baseline",
    }

    missing = required - set(ds.data_vars)

    if missing:
        raise ValueError(
            f"Missing fields in {path}: {sorted(missing)}"
        )

    # ------------------------------------------------------
    # Leadtime selection
    # ------------------------------------------------------

    if "leadtime" not in ds.dims:
        raise ValueError(
            f"Missing leadtime dimension in {path}"
        )

    if leadtime is not None:
        available_leadtimes = ds["leadtime"].values

        if leadtime not in available_leadtimes:
            raise ValueError(
                f"Leadtime {leadtime} is missing from {path}; "
                f"available: {available_leadtimes.tolist()}"
            )

        ds = ds.sel(
            leadtime=leadtime,
            drop=True,
        )

    # ------------------------------------------------------
    # Neural ensemble selection
    # ------------------------------------------------------

    if neural_member is not None:
        if "neural_member" not in ds.dims:
            raise ValueError(
                "Dataset has no neural_member dimension."
            )

        ds = ds.sel(
            neural_member=neural_member,
            drop=True,
        )

    return ds


def get_normalized_fields(
    ds: xr.Dataset,
    init_time: str | pd.Timestamp | None = None,
    sample_within_init: int | None = None,
    input_channel: int | None = None,
    target_channel: int | None = None,
    apply_masks: bool = True,
    baseline: Literal[
        "baseline",
        "baseline_zero_correction",
    ] = "baseline",
) -> Fields:
    """
    Construct Fields from saved normalized NN tensors.

    Unspecified selections preserve the corresponding dimensions.

    Input is expressed in normalized input space.
    Baseline, target and corrected are expressed in the same
    normalized target space.
    """

    # ------------------------------------------------------
    # Initialization time selection
    # ------------------------------------------------------

    if init_time is not None:
        time_dim = ds.earthml.guessed_dims.time

        if time_dim is None:
            raise ValueError(
                "Could not determine initialization time dimension."
            )

        ds = ds.sel(
            {time_dim: np.datetime64(pd.Timestamp(init_time))}
        )

    # ------------------------------------------------------
    # Sample selection
    # ------------------------------------------------------

    if sample_within_init is not None:
        if "sample_within_init" in ds.dims:
            ds = ds.sel(
                sample_within_init=sample_within_init,
                drop=True,
            )

        elif sample_within_init != 0:
            raise ValueError(
                "Cannot select a nonzero sample "
                "from a single-sample dataset."
            )

    # ------------------------------------------------------
    # Read individual fields
    # ------------------------------------------------------

    def get_field(name: str) -> xr.DataArray:
        da = ds[name]

        is_input = name == "input"

        channel_dim = (
            "input_channel"
            if is_input
            else "target_channel"
        )

        channel = (
            input_channel
            if is_input
            else target_channel
        )

        mask_name = (
            "input_mask"
            if is_input
            else "target_mask"
        )

        if channel_dim not in da.dims:
            raise ValueError(
                f"Missing {channel_dim!r} "
                f"in normalized {name}"
            )

        # Apply the saved validity mask.
        if apply_masks and mask_name in ds:
            mask = ds[mask_name]

            if not set(mask.dims).issubset(da.dims):
                raise ValueError(
                    f"Unexpected mask dimensions for {name}: "
                    f"{mask.dims}"
                )

            da, mask = xr.align(
                da,
                mask,
                join="exact",
            )

            da = da.where(
                mask.fillna(False).astype(bool)
            )

        # Select the channel independently for input and target.
        if channel is not None:
            da = da.sel(
                {channel_dim: channel},
                drop=True,
            )

        return da.assign_attrs(
            units="normalized",
            long_name=f"normalized {name}",
        )

    if baseline not in ds.data_vars:
        raise ValueError(
            f"Requested baseline {baseline!r} "
            "is not available in the normalized dataset."
        )

    return Fields(
        input=get_field("input"),
        target=get_field("target"),
        corrected=get_field("prediction"),
        baseline=get_field(baseline),
    )

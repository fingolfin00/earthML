from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import DataLoader

from ..base.climatology import select_clim_for_time
from ..base.datasets import (
    open_zarr,
    safe_chunk_spec,
    save_zarr,
    select_time_range,
)
from ..base.definitions import TimeRangeSplit
from ..base.fields import Fields
from ..base.settings import Settings

from .dataset import XarrayDataset
from .normalize import (
    MonthlyNormalize,
    Normalize,
    load_or_fit_normalizers,
    resolve_target_sample_kwargs,
)
from .preprocessing import (
    make_leadtime_datasets,
    neural_member_suffix,
    physical_to_target,
)

# ==========================================================
# Build and save normalized ds
# ==========================================================

def _collect_raw_fields(
    dataset: XarrayDataset,
    *,
    dim: Literal["x", "y"],
    channels: Sequence[int] | None = None,
    mask_only: bool = False,
    batch_size: int = 8,
) -> torch.Tensor:
    """Collect raw values or masks without materializing unused channels"""

    if dim == "x":
        shape = dataset.x_shape
        retrieve = dataset.get_raw_input_batch

    elif dim == "y":
        shape = dataset.y_shape
        retrieve = dataset.get_raw_target_batch

    else:
        raise ValueError(f"Unsupported field dimension: {dim!r}")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    n_channels = (
        shape[1]
        if channels is None
        else len(channels)
    )

    result = torch.empty(
        (shape[0], n_channels, *shape[2:]),
        dtype=torch.bool if mask_only else dataset.dtype,
    )

    for start in range(0, len(dataset), batch_size):
        stop = min(start + batch_size, len(dataset))

        values, mask = retrieve(
            range(start, stop),
            channels=channels,
        )

        result[start:stop] = mask if mask_only else values

        del values, mask

    return result


def build_normalized_dataset(
    dataset: XarrayDataset,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    baseline: torch.Tensor,
    baseline_zero_correction: torch.Tensor | None = None,
    baseline_climatological: torch.Tensor | None = None,
) -> xr.Dataset:
    """Construct an xarray dataset from normalized NN tensors."""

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
        raise ValueError("Zero-correction baseline/target shape mismatch")

    if (
        baseline_climatological is not None
        and baseline_climatological.shape != targets.shape
    ):
        raise ValueError("Climatological baseline/target shape mismatch")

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

    input_mask = _collect_raw_fields(
        dataset,
        dim="x",
        mask_only=True,
    )

    target_mask = _collect_raw_fields(
        dataset,
        dim="y",
        mask_only=True,
    )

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
                "and forecast baselines"
            ),
            "sample_target_mean": dataset.sample_target_mean,
            "sample_target_std": dataset.sample_target_std,
            "channel_representation": dataset.channel_representation,
            "output_realizations": dataset.output_realizations,
        },
    )

    ds = ds.assign_coords(
        input_channel_name=(
            "input_channel",
            [channel.name for channel in dataset.input_channels],
        ),
        target_channel_name=(
            "target_channel",
            [channel.name for channel in dataset.target_channels],
        ),
    )

    if baseline_zero_correction is not None:
        ds["baseline_zero_correction"] = (
            target_dims,
            reshape(baseline_zero_correction),
        )

    if baseline_climatological is not None:
        ds["baseline_climatological"] = (
            target_dims,
            reshape(baseline_climatological),
        )

    # Preserve the physical realization label of each separate NN sample
    # Pair normalized and physical members by label rather than relying solely on the packing order
    realization_dim = ref_ds.earthml.guessed_dims.realization
    if (
        n_samples_per_init > 1
        and dataset.channel_representation in {"variable", "init_period"}
        and realization_dim is not None
        and realization_dim in ref_ds.dims
        and ref_ds.sizes[realization_dim] == n_samples_per_init
    ):
        ds = ds.assign_coords(
            sample_realization=("sample_within_init", ref_ds[realization_dim].values),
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

    return ds.chunk(
        safe_chunk_spec(ds, ref_ds)
    ).unify_chunks()



def save_normalized_fields(
    dataset: XarrayDataset,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    baseline: torch.Tensor,
    filepath: Path,
    baseline_zero_correction: torch.Tensor | None = None,
    baseline_climatological: torch.Tensor | None = None,
) -> None:
    """Save normalized NN tensors to Zarr"""

    ds = build_normalized_dataset(
        dataset=dataset,
        inputs=inputs,
        targets=targets,
        predictions=predictions,
        baseline=baseline,
        baseline_zero_correction=baseline_zero_correction,
        baseline_climatological=baseline_climatological,
    )

    save_zarr(
        ds,
        filepath,
        safe_chunk_spec(ds, dataset.input_ds),
    )

# ==========================================================
# Baselines
# ==========================================================

def get_normalized_baseline(
    s: Settings,
    dataset: XarrayDataset,
    normalize_target: Normalize | MonthlyNormalize,
    target_sample_kwargs: dict,
    months: torch.Tensor,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
    *,
    climatological: bool = False,
) -> torch.Tensor:
    """
    Forecast baseline expressed in normalized NN target space.

    climatological=False:
        Original dynamical forecast.

    climatological=True:
        Forecast after conventional climatological bias correction.
    """
    target_shape = dataset.y_shape
    n_samples, n_channels, height, width = target_shape

    # Forecast values in the same raw representation as the input data
    def forecast_tensor() -> torch.Tensor:
        indices = dataset.target_to_input_channel_indices()

        result = _collect_raw_fields(
            dataset,
            dim="x",
            channels=indices,
        )

        if result.shape != target_shape:
            raise ValueError(
                "Cannot align central forecast channels with target: "
                f"{tuple(result.shape)} != {target_shape}"
            )

        return result

    # For deterministic anomaly-residual mode, the target uses the ensemble-mean forecast anomaly
    def climatology_difference() -> torch.Tensor:
        if fc_clim is None or an_clim is None:
            raise ValueError(f"Climatologies are required for target_mode={s.target_mode!r}")

        ref = dataset.target_ds
        time_dim = ref.earthml.guessed_dims.time
        lat_dim = ref.earthml.guessed_dims.latitude
        lon_dim = ref.earthml.guessed_dims.longitude
        if any(dim is None for dim in (time_dim, lat_dim, lon_dim)):
            raise ValueError("Cannot identify target time/latitude/longitude dims")

        times = ref[time_dim].values
        n_times = len(times)
        n_per_init = dataset.samples_per_init
        if n_samples != n_times * n_per_init:
            raise ValueError(
                f"Sample/time mismatch: {n_samples} != {n_times} * {n_per_init}"
            )

        fc = select_clim_for_time(fc_clim, times, s.clim_period)[s.var_fc]
        an = select_clim_for_time(an_clim, times, s.clim_period)[s.var_an]

        # The deterministic residual anomaly is defined using an ensemble mean of forecast anomalies
        if (
            s.target_mode in {
                "residual",
                "anomaly_residual",
            }
            and "realization" in fc.dims
        ):
            fc = fc.mean("realization", skipna=True)

        delta = (fc - an).sel({
            lat_dim: ref[lat_dim],
            lon_dim: ref[lon_dim],
        })

        expected_grid = (height, width)
        if (delta.sizes[lat_dim], delta.sizes[lon_dim]) != expected_grid:
            raise ValueError("Climatology/target spatial dimensions differ")

        extra = set(delta.dims) - {time_dim, lat_dim, lon_dim, "realization"}
        if extra:
            raise ValueError(f"Unexpected climatology dimensions: {sorted(extra)}")

        if "realization" not in delta.dims:
            values = np.asarray(
                delta.transpose(time_dim, lat_dim, lon_dim).values
            ).copy()

            result = torch.as_tensor(values, dtype=raw_target.dtype)
            result = result[:, None, :, :].repeat_interleave(n_per_init, dim=0)
            result = result.expand(-1, n_channels, -1, -1)

        else:
            values = np.asarray(
                delta.transpose(time_dim, "realization", lat_dim, lon_dim).values
            ).copy()

            n_realizations = values.shape[1]
            result = torch.as_tensor(values, dtype=raw_target.dtype)

            if n_realizations == n_per_init and n_channels == 1:
                # Time-major samples: (T,R,H,W) -> (T*R,1,H,W)
                result = result.reshape(n_samples, 1, height, width)
            elif n_per_init == 1 and n_realizations == n_channels:
                # Realizations packed as target channels: (T,R,H,W)
                pass
            elif n_realizations == 1:
                result = result.repeat_interleave(n_per_init, dim=0)
                result = result.expand(-1, n_channels, -1, -1)
            elif n_per_init == 1 and n_channels == 1:
                # Deterministic target with ensemble climatology
                result = result.mean(dim=1, keepdim=True)
            else:
                raise ValueError(
                    "Cannot align climatology realizations with target: "
                    f"climatology={tuple(result.shape)}, "
                    f"target={tuple(raw_target.shape)}, "
                    f"samples_per_init={n_per_init}"
                )

        if result.shape != raw_target.shape:
            raise ValueError(
                "Climatology/target shape mismatch: "
                f"{tuple(result.shape)} != {tuple(raw_target.shape)}"
            )
        return result

    if s.target_mode == "analysis":
        baseline_raw = forecast_tensor()

        if climatological:
            baseline_raw = (
                baseline_raw - climatology_difference()
            )

    elif s.target_mode in {
        "residual",
        "residual_realization",
    }:
        baseline_raw = (
            -climatology_difference()
            if climatological
            else torch.zeros_like(raw_target)
        )

    elif s.target_mode == "anomaly":
        baseline_raw = forecast_tensor()

        if not climatological:
            baseline_raw = (
                baseline_raw + climatology_difference()
            )

    elif s.target_mode in {
        "anomaly_residual",
        "anomaly_residual_realization",
    }:
        baseline_raw = (
            torch.zeros_like(raw_target)
            if climatological
            else climatology_difference()
        )

    else:
        raise ValueError(f"Unsupported target_mode={s.target_mode!r}")

    baseline_norm = normalize_target(
        baseline_raw,
        months=months,
        **target_sample_kwargs,
    )

    if baseline_norm.shape != raw_target.shape:
        raise ValueError(
            "Normalized baseline/target shape mismatch: "
            f"{tuple(baseline_norm.shape)} != {tuple(raw_target.shape)}"
        )

    return baseline_norm.detach().float().cpu()


def get_normalized_zero_correction_baseline(
    s: Settings,
    dataset: XarrayDataset,
    normalize_target: Normalize | MonthlyNormalize,
    target_sample_kwargs: dict,
    months: torch.Tensor,
) -> torch.Tensor:
    """Forecast without ML correction in normalized target space.

    For anomaly modes, the baseline includes climatological
    bias correction but no learned correction.
    """

    target_shape = dataset.y_shape

    if s.target_mode in {
        "analysis",
        "anomaly",
    }:
        indices = dataset.target_to_input_channel_indices()

        baseline_raw = _collect_raw_fields(
            dataset,
            dim="x",
            channels=indices,
        )

    elif s.target_mode in {
        "residual",
        "residual_realization",
        "anomaly_residual",
        "anomaly_residual_realization",
    }:
        baseline_raw = torch.zeros(
            target_shape,
            dtype=dataset.dtype,
        )

    else:
        raise ValueError(
            f"Unsupported target_mode={s.target_mode!r}"
        )

    if baseline_raw.shape != target_shape:
        raise ValueError(
            "Zero-correction baseline/target shape mismatch: "
            f"{tuple(baseline_raw.shape)} != "
            f"{target_shape}"
        )

    baseline_norm = normalize_target(
        baseline_raw,
        months=months,
        **target_sample_kwargs,
    )

    return baseline_norm.detach().float().cpu()


def get_normalized_dataset(
    s: Settings,
    split: Literal["train", "val", "test"],
    leadtime: int | None = None,
    inference_period: TimeRangeSplit | tuple[str, str] | None = None,
    neural_member: int | None = None,
    *,
    source: Literal[
        "saved",
        "reconstructed",
        "auto",
    ] = "saved",
    interpolate_analysis: bool | None = None,
    allow_refit: bool = True,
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

    if source not in {"saved", "reconstructed", "auto"}:
        raise ValueError(f"Unsupported source={source!r}")

    if (
        source == "reconstructed"
        or (source == "auto" and not path.exists())
    ):
        if inference_period is not None:
            raise NotImplementedError(
                "Reconstruction for custom inference periods "
                "is not yet supported"
            )

        if interpolate_analysis is None:
            raise ValueError(
                "Specify interpolate_analysis to reproduce "
                "the original training preprocessing"
            )

        return reconstruct_normalized_dataset(
            s=s,
            split=split,
            leadtime=leadtime,
            neural_member=neural_member,
            interpolate_analysis=interpolate_analysis,
            allow_refit=allow_refit,
        )

    if not path.exists():
        raise FileNotFoundError(f"Normalized fields not found: {path}")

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

# ==========================================================
# Get normalized ds
# ==========================================================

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
        "baseline_climatological",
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

# ==========================================================
# Reconstruction
# ==========================================================

def _infer_RT_from_source(
    dataset: XarrayDataset,
) -> tuple[int, int]:
    """Infer output realization and initialization counts."""

    target_ds = dataset.target_ds
    input_ds = dataset.input_ds

    time_dim = target_ds.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(
            "Could not determine target time dimension"
        )

    T_out = target_ds.sizes[time_dim]

    if dataset.channel_representation == "realization":
        if dataset.output_realizations == "ensemble":
            realization_dim = (
                input_ds.earthml.guessed_dims.realization
            )

            R_out = (
                input_ds.sizes[realization_dim]
                if realization_dim is not None
                else 1
            )
        else:
            R_out = 1

    else:
        R_out = dataset.samples_per_init

    return R_out, T_out

def _reconstruct_pred_tensor(
    data: torch.Tensor,     # (N,C,H,W)
    meta_ds: xr.Dataset,    # for slicing/copying coords/attrs
    R_out: int,
    T_out: int,
    realization_as_channel: bool = False,
    rdim: str = "realization",
    tdim: str = "time",
    ydim: str = "latitude",
    xdim: str = "longitude",
) -> tuple[torch.Tensor, xr.Dataset]:
    """
    Canonical output ALWAYS (C, R_out, T_out, H, W).
    If output is deterministic, ensures R_out==1 and adds singleton realization dim.
    """
    if data.ndim != 4:
        raise ValueError(f"Expected preds as (N,C,H,W), got {tuple(data.shape)}")

    # (C,N,H,W)
    x = data.permute(1, 0, 2, 3).contiguous()
    C_model, N, H, W = x.shape

    if realization_as_channel:
        # Here N should be time
        if T_out != N:
            raise ValueError(f"realization_as_channel=True expects N==T ({N} != {T_out})")

        if R_out == 1:
            x = x.unsqueeze(1)  # (C,1,T,H,W)
        else:
            # channels contain realizations: C_model == C * R_out
            if C_model % R_out != 0:
                raise ValueError(f"C_model={C_model} not divisible by R_out={R_out}")
            C = C_model // R_out
            # Inverse of dataset packing:
            # (C, T, R, H, W) -> transpose(0, 2, 1, 3, 4) -> (C*R, T, H, W)
            x = x.unflatten(0, (C, R_out)).contiguous()

    else:
        # Here realizations are flattened into N if R_out>1, else N is time
        if R_out == 1:
            if T_out != N:
                raise ValueError(f"deterministic expects N==T ({N} != {T_out})")
            x = x.unsqueeze(1)  # (C,1,T,H,W)
        else:
            if T_out * R_out != N:
                raise ValueError(f"ensemble expects N==T*R ({N} != {T_out*R_out})")
            # time-major flatten (t slow, r fast): (C,N,H,W)->(C,T,R,H,W)->(C,R,T,H,W)
            x = x.unflatten(1, (T_out, R_out)).permute(0, 2, 1, 3, 4).contiguous()

    indexers: dict[str, slice] = {}
    if rdim in meta_ds.dims:
        indexers[rdim] = slice(0, R_out)
    if tdim in meta_ds.dims:
        indexers[tdim] = slice(0, T_out)
    if ydim in meta_ds.dims:
        indexers[ydim] = slice(0, H)
    if xdim in meta_ds.dims:
        indexers[xdim] = slice(0, W)
    if indexers:
        meta_ds = meta_ds.isel(indexers)

    return x, meta_ds


def convert_to_xarray(
    data: torch.Tensor,
    dataset: XarrayDataset,
    var_list: Sequence,
):
    # Predictions live on the target grid, so keep target metadata/coords.
    meta_ds = dataset.target_ds

    R_source, T_out = _infer_RT_from_source(dataset)

    # print(f"R_source={R_source}, T_out={T_out}")

    channel_representation = getattr(
        dataset,
        "channel_representation",
        None,
    )

    R_out = R_source
    realization_as_channel = (channel_representation == "realization")

    input_ds = dataset.input_ds
    target_rdim = meta_ds.earthml.guessed_dims.realization
    input_rdim = input_ds.earthml.guessed_dims.realization
    rdim = target_rdim or input_rdim or "realization"
    tdim = meta_ds.earthml.guessed_dims.time or "time"
    ydim = meta_ds.earthml.guessed_dims.latitude or "latitude"
    xdim = meta_ds.earthml.guessed_dims.longitude or "longitude"

    allowed_dims = {tdim, ydim, xdim, rdim, "missed_time"}
    meta_ds = meta_ds.earthml.remove_dims_and_coords(allowed_dims)
    base_order = [rdim, tdim, ydim, xdim]
    order = [d for d in base_order if d in meta_ds.dims]
    order += [d for d in meta_ds.dims if d not in order]
    meta_ds = meta_ds.transpose(*order, missing_dims="ignore")

    input_has_matching_r = (
        input_rdim is not None
        and input_rdim in input_ds.dims
        and int(input_ds.sizes[input_rdim]) == R_out
    )

    # Ensemble predictions should follow the input realization convention
    # when the target metadata is deterministic/singleton.
    if (
        R_out > 1
        and rdim is not None
        and (
            rdim not in meta_ds.dims
            or int(meta_ds.sizes.get(rdim, 1)) != R_out
        )
    ):
        if not input_has_matching_r:
            raise ValueError(
                "Cannot reconstruct ensemble prediction coordinates: "
                f"target realization dim '{rdim}' has size "
                f"{meta_ds.sizes.get(rdim, 'missing')} but expected {R_out}, "
                f"and input realization dim '{input_rdim}' is unavailable."
            )

        if rdim in meta_ds.dims:
            meta_ds = meta_ds.drop_dims(rdim)

        input_rcoord = input_ds.coords.get(input_rdim)
        if input_rcoord is not None:
            if input_rdim != rdim:
                input_rcoord = input_rcoord.rename({input_rdim: rdim})
            meta_ds = meta_ds.assign_coords({rdim: input_rcoord})
        else:
            meta_ds = meta_ds.assign_coords({rdim: np.arange(R_out, dtype=np.int64)})

        base_order = [rdim, tdim, ydim, xdim]
        order = [d for d in base_order if d in meta_ds.dims]
        order += [d for d in meta_ds.dims if d not in order]
        meta_ds = meta_ds.transpose(*order, missing_dims="ignore")

    data_vars, meta_ds = _reconstruct_pred_tensor(
        data,
        meta_ds,
        R_out=R_out,
        T_out=T_out,
        realization_as_channel=realization_as_channel,
        rdim=rdim,
        tdim=tdim,
        ydim=ydim,
        xdim=xdim,
    )

    # Use meta dim names if present; otherwise drop them safely.
    dims = []
    if rdim in meta_ds.dims:
        dims.append(rdim)
    dims += [d for d in (tdim, ydim, xdim) if d in meta_ds.dims]

    # If metadata lacks realization dim, write deterministic view
    if rdim not in meta_ds.dims:
        data_vars = data_vars.squeeze(1)  # (C,T,H,W)

    return xr.Dataset(
        {
            var: (dims, data_vars[i].cpu().numpy())
            for i, var in enumerate(var_list)
        },
        coords={c: meta_ds.coords[c] for c in meta_ds.coords},
        attrs=meta_ds.attrs,
    )



def convert_to_tensor(
    ds: xr.Dataset,
    dataset: XarrayDataset,
    var_list: Sequence[str],
) -> torch.Tensor:
    """Convert raw NN target fields back to their original tensor layout."""

    ref_ds = dataset.target_ds

    time_dim = ref_ds.earthml.guessed_dims.time
    lat_dim = ref_ds.earthml.guessed_dims.latitude
    lon_dim = ref_ds.earthml.guessed_dims.longitude

    if any(dim is None for dim in (time_dim, lat_dim, lon_dim)):
        raise ValueError("Cannot determine target dimensions")

    R_out, T_out = _infer_RT_from_source(dataset)

    # Align to the original target time and spatial coordinates.
    ds = ds.sel({
        time_dim: ref_ds[time_dim],
        lat_dim: ref_ds[lat_dim],
        lon_dim: ref_ds[lon_dim],
    })

    realization_dim = ds.earthml.guessed_dims.realization

    da = ds[list(var_list)].to_array(dim="variable")

    if realization_dim is None or realization_dim not in da.dims:
        if R_out != 1:
            raise ValueError(
                f"Expected {R_out} output realizations, "
                "but prediction has no realization dimension"
            )

        realization_dim = "realization"
        da = da.expand_dims({realization_dim: [0]})

    if da.sizes[realization_dim] != R_out:
        raise ValueError(
            f"Prediction realization count mismatch: "
            f"{da.sizes[realization_dim]} != {R_out}"
        )

    # Follow the realization coordinate ordering used by
    # convert_to_xarray().
    if R_out > 1:
        target_rdim = ref_ds.earthml.guessed_dims.realization
        input_rdim = dataset.input_ds.earthml.guessed_dims.realization

        if (
            target_rdim is not None
            and ref_ds.sizes.get(target_rdim) == R_out
        ):
            realization_values = ref_ds[target_rdim].values

        elif (
            input_rdim is not None
            and dataset.input_ds.sizes.get(input_rdim) == R_out
        ):
            realization_values = dataset.input_ds[input_rdim].values

        else:
            raise ValueError(
                "Cannot determine reference realization ordering"
            )

        da = da.sel({
            realization_dim: realization_values,
        })

    da = da.transpose(
        "variable",
        time_dim,
        realization_dim,
        lat_dim,
        lon_dim,
    )

    values = np.asarray(
        da.values,
        dtype=np.float32,
    ).copy()

    C, T, R, H, W = values.shape

    if T_out != T:
        raise ValueError(
            f"Prediction time count mismatch: {T} != {T_out}"
        )

    if dataset.channel_representation == "realization":
        # (C,T,R,H,W) -> (T,C,R,H,W) -> (T,C*R,H,W)
        values = values.transpose(1, 0, 2, 3, 4)
        values = values.reshape(T, C * R, H, W)

    else:
        # (C,T,R,H,W) -> (T,R,C,H,W) -> (T*R,C,H,W)
        values = values.transpose(1, 2, 0, 3, 4)
        values = values.reshape(T * R, C, H, W)

    tensor = torch.from_numpy(values)

    if tensor.shape != dataset.y_shape:
        raise ValueError(
            f"Reconstructed prediction shape mismatch: "
            f"{tensor.shape} != {dataset.y_shape}"
        )

    return tensor


def reconstruct_normalized_fields(
    s: Settings,
    dataset: XarrayDataset,
    physical_predictions: xr.Dataset,
    normalize_input: Normalize,
    normalize_target: Normalize,
    fc_clim: xr.Dataset | None = None,
    an_clim: xr.Dataset | None = None,
) -> xr.Dataset:
    """
    Reconstruct normalized NN fields from physical predictions.

    The dataset must have been prepared using the original
    experiment preprocessing configuration and domain.

    The normalizers must have been fitted on the original
    training subset.
    """

    # ------------------------------------------------------
    # Enforce inference-time normalization
    # ------------------------------------------------------

    dataset.transform_x = normalize_input
    dataset.transform_y = normalize_target

    dataset.sample_target_mean = "input"
    dataset.sample_target_std = "input"

    target_sample_kwargs = resolve_target_sample_kwargs(
        dataset=dataset,
        normalize_input=normalize_input,
        normalize_target=normalize_target,
    )

    months = dataset.months.detach().cpu()

    # ------------------------------------------------------
    # Reconstruct normalized input and target
    # ------------------------------------------------------

    dataloader = DataLoader(
        dataset,
        batch_size=s.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    input_batches = []
    target_batches = []

    for x, y, _, _ in dataloader:
        input_batches.append(
            x.detach().float().cpu()
        )
        target_batches.append(
            y.detach().float().cpu()
        )

    inputs_norm = torch.cat(input_batches, dim=0)
    targets_norm = torch.cat(target_batches, dim=0)

    del input_batches, target_batches

    # ------------------------------------------------------
    # Physical prediction -> raw NN target representation
    # ------------------------------------------------------

    # Individual prediction stores use var_an
    # Other physical stores may use var_fc
    if s.var_an not in physical_predictions:
        if s.var_fc not in physical_predictions:
            raise ValueError("Cannot identify physical prediction variable")

        physical_predictions = physical_predictions.rename({
            s.var_fc: s.var_an,
        })

    physical_predictions = physical_predictions[[s.var_an]]

    ref = dataset.target_ds

    indexers = {}

    for dim in (
        ref.earthml.guessed_dims.time,
        ref.earthml.guessed_dims.latitude,
        ref.earthml.guessed_dims.longitude,
    ):
        if dim is None:
            raise ValueError(
                "Cannot identify reference dataset dimensions"
            )

        indexers[dim] = ref[dim]

    physical_predictions = physical_predictions.sel(indexers)

    prediction_target_ds = physical_to_target(
        s=s,
        physical_ds=physical_predictions,
        input_ds=dataset.input_ds,
        an_clim=an_clim,
    )

    predictions_raw = convert_to_tensor(
        prediction_target_ds,
        dataset,
        [s.var_an],
    )

    # ------------------------------------------------------
    # Apply the original target normalization
    # ------------------------------------------------------

    predictions_norm = normalize_target(
        predictions_raw,
        months=months,
        **target_sample_kwargs,
    )

    # ------------------------------------------------------
    # Normalized original forecast baseline
    # ------------------------------------------------------

    baseline_norm = get_normalized_baseline(
        s=s,
        dataset=dataset,
        normalize_target=normalize_target,
        target_sample_kwargs=target_sample_kwargs,
        months=months,
        fc_clim=fc_clim,
        an_clim=an_clim,
    )

    # ------------------------------------------------------
    # Normalized zero-correction baseline
    # ------------------------------------------------------

    zero_correction_norm = get_normalized_zero_correction_baseline(
        s=s,
        dataset=dataset,
        normalize_target=normalize_target,
        target_sample_kwargs=target_sample_kwargs,
        months=months,
    )

    # ------------------------------------------------------
    # Normalized climatological baseline
    # ------------------------------------------------------

    climatological_norm = get_normalized_baseline(
        s=s,
        dataset=dataset,
        normalize_target=normalize_target,
        target_sample_kwargs=target_sample_kwargs,
        months=months,
        fc_clim=fc_clim,
        an_clim=an_clim,
        climatological=True,
    )

    # ------------------------------------------------------
    # Construct normalized dataset
    # ------------------------------------------------------

    ds = build_normalized_dataset(
        dataset=dataset,
        inputs=inputs_norm,
        targets=targets_norm,
        predictions=predictions_norm,
        baseline=baseline_norm,
        baseline_zero_correction=zero_correction_norm,
        baseline_climatological=climatological_norm,
    )

    ds.attrs["normalized_source"] = "reconstructed"

    return ds


def open_reconstruction_predictions(
    s: Settings,
    split: Literal["train", "val", "test"],
    leadtime: int,
    member_index: int,
) -> xr.Dataset:
    """Open physical predictions for normalized reconstruction.

    Prefer consolidated predictions and fall back to individual
    prediction stores for experiments not yet consolidated.
    """

    # ------------------------------------------------------
    # Consolidated predictions
    # ------------------------------------------------------

    consolidated_path = (
        s.output_dir / f"{split}_corrected.zarr"
    )

    if consolidated_path.exists():
        ds = open_zarr(consolidated_path)

        try:
            if "leadtime" not in ds.dims:
                raise ValueError(
                    f"Missing leadtime dimension in {consolidated_path}"
                )

            selected = ds.sel(
                leadtime=leadtime,
                drop=True,
            )

            if s.neural_ensemble:
                if "neural_member" not in selected.dims:
                    raise ValueError(
                        f"Missing neural_member dimension in {consolidated_path}"
                    )

                selected = selected.sel(
                    neural_member=member_index,
                    drop=True,
                )

            elif "neural_member" in selected.dims:
                raise ValueError(
                    f"Unexpected neural_member dimension in {consolidated_path}"
                )

        except Exception:
            ds.close()
            raise

        selected.set_close(ds.close)

        return selected

    # ------------------------------------------------------
    # Individual predictions
    # ------------------------------------------------------

    members = (
        tuple(sorted(s.neural_members))
        if s.neural_ensemble
        else (None,)
    )

    member = members[member_index]
    suffix = neural_member_suffix(member)

    exp_dir = (
        s.exp_dir
        / f"exp_{leadtime}_{s.leadtime_unit.value}"
    )

    path = exp_dir / f"{split}_preds{suffix}.zarr"

    if not path.exists():
        raise FileNotFoundError(
            "Physical predictions not found:\n"
            f"  Consolidated: {consolidated_path}\n"
            f"  Individual:   {path}"
        )

    return open_zarr(path)


def reconstruct_normalized_dataset(
    s: Settings,
    split: Literal["train", "val", "test"],
    leadtime: int | None = None,
    neural_member: int | None = None,
    *,
    interpolate_analysis: bool,
    allow_refit: bool = True,
) -> xr.Dataset:
    """Reconstruct normalized fields for an existing experiment"""

    # ------------------------------------------------------
    # Validate supported configurations
    # ------------------------------------------------------

    if s.regional_training:
        raise NotImplementedError("Regional normalized reconstruction is not yet supported")

    if s.separate_training_by_init_period is not None:
        raise NotImplementedError("Separate initialization-period reconstruction is not yet supported")

    if s.split_strategy != "explicit":
        raise NotImplementedError("This reconstruction implementation requires split_strategy='explicit'")

    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split={split!r}")

    leadtimes = (
        list(s.leadtimes)
        if leadtime is None
        else [leadtime]
    )

    if any(lt not in s.leadtimes for lt in leadtimes):
        raise ValueError(f"Requested leadtimes must belong to {s.leadtimes}")

    # Match the neural member ordering in _combine_predictions().
    members = (
        tuple(sorted(s.neural_members))
        if s.neural_ensemble
        else (None,)
    )

    if neural_member is not None:
        if not s.neural_ensemble:
            raise ValueError("Experiment has no neural ensemble")

        if not 0 <= neural_member < len(members):
            raise ValueError(
                f"Invalid neural member {neural_member}"
            )

        selected_members = [(neural_member, members[neural_member])]

    else:
        selected_members = list(enumerate(members))

    # ------------------------------------------------------
    # Optional orography
    # ------------------------------------------------------

    orography_ds = None

    if s.orography_encoding:
        if s.orography_path is None:
            raise ValueError("Missing orography path")

        orography_ds = open_zarr(s.orography_path)

    leadtime_datasets = []

    try:
        for lt in leadtimes:
            prepared = make_leadtime_datasets(
                s=s,
                leadtime=lt,
                interpolate_analysis=interpolate_analysis,
                materialize=False,
                orography_ds=orography_ds,
                defer_dataset_creation=False,
                compute_climatologies=True,
            )

            train_dataset = prepared["train"]
            val_dataset = prepared["val"]
            dataset = prepared[split]

            if not isinstance(train_dataset, XarrayDataset):
                raise TypeError("Expected training XarrayDataset")

            if (
                val_dataset is not None
                and not isinstance(val_dataset, XarrayDataset)
            ):
                raise TypeError("Expected validation XarrayDataset")

            if not isinstance(dataset, XarrayDataset):
                raise ValueError(
                    f"Dataset for split={split!r} is unavailable"
                )

            exp_name = f"exp_{lt}_{s.leadtime_unit.value}"
            exp_dir = s.exp_dir / exp_name
            weights_dir = exp_dir / "weights"

            member_datasets = []

            for member_index, member in selected_members:
                suffix = neural_member_suffix(member)

                seed = (
                    member[0]
                    if member is not None
                    else s.seed
                )

                normalize_input, normalize_target = (
                    load_or_fit_normalizers(
                        s=s,
                        train_dataset=train_dataset,
                        val_dataset=val_dataset,
                        weights_dir=weights_dir,
                        suffix=suffix,
                        seed=seed,
                        allow_refit=allow_refit,
                    )
                )

                physical_predictions = open_reconstruction_predictions(
                    s=s,
                    split=split,
                    leadtime=lt,
                    member_index=member_index,
                )

                try:
                    ds = reconstruct_normalized_fields(
                        s=s,
                        dataset=dataset,
                        physical_predictions=physical_predictions,
                        normalize_input=normalize_input,
                        normalize_target=normalize_target,
                        fc_clim=prepared["x_clim"],
                        an_clim=prepared["y_clim"],
                    )

                finally:
                    physical_predictions.close()

                if s.neural_ensemble:
                    ds = ds.expand_dims({
                        "neural_member": [member_index],
                    })

                    ds = ds.assign_coords(
                        neural_seed=(
                            "neural_member",
                            [member[0]],
                        ),
                        neural_repeat=(
                            "neural_member",
                            [member[1]],
                        ),
                    )

                member_datasets.append(ds)

            if s.neural_ensemble:
                combined = xr.concat(
                    member_datasets,
                    dim="neural_member",
                    join="exact",
                    coords="minimal",
                    compat="equals",
                )
            else:
                combined = member_datasets[0]

            combined = combined.expand_dims({
                "leadtime": [lt],
            })

            leadtime_datasets.append(combined)

            for key in ("train", "val", "test"):
                obj = prepared[key]

                if isinstance(obj, XarrayDataset):
                    obj.transform_x = None
                    obj.transform_y = None

                    obj.input_ds.close()
                    obj.target_ds.close()

            for key in ("x_clim", "y_clim"):
                if prepared[key] is not None:
                    prepared[key].close()

    finally:
        if orography_ds is not None:
            orography_ds.close()

    ds = xr.concat(
        leadtime_datasets,
        dim="leadtime",
        join="outer",
        coords="minimal",
        compat="override",
    ).sortby("leadtime")

    ds["leadtime"].attrs.update({
        "long_name": "forecast lead time",
        "units": s.leadtime_unit.value,
    })

    if leadtime is not None:
        ds = ds.sel(
            leadtime=leadtime,
            drop=True,
        )

    if neural_member is not None:
        ds = ds.sel(
            neural_member=neural_member,
            drop=True,
        )

    ds.attrs["normalized_source"] = "reconstructed"

    return ds

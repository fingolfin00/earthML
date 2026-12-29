"""Reference forecasts in the same target space as neural predictions."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset, default_collate

from ..base.climatology import select_clim_for_time
from ..base.settings import Settings

from .dataset import XarrayDataset, XarraySubset
from .normalize import MonthlyNormalize, Normalize

# ==========================================================
# Climatological offset
# ==========================================================

_ANOMALY_MODES = {
    "anomaly",
    "anomaly_residual",
    "anomaly_residual_realization",
}


def _climatology_difference(
    s: Settings,
    dataset: XarrayDataset | XarraySubset,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
) -> xr.DataArray:
    if fc_clim is None or an_clim is None:
        raise ValueError(f"Climatologies are required for target_mode={s.target_mode!r}")

    ref = dataset.target_ds
    lat_dim = ref.earthml.guessed_dims.latitude
    lon_dim = ref.earthml.guessed_dims.longitude

    if lat_dim is None or lon_dim is None:
        raise ValueError("Cannot identify target latitude/longitude dims")

    fc = fc_clim[s.var_fc]
    an = an_clim[s.var_an]

    # Deterministic residual targets use the ensemble-mean forecast.
    if (
        s.target_mode in {"residual", "anomaly_residual"}
        and "realization" in fc.dims
    ):
        fc = fc.mean("realization", skipna=True)

    return (fc - an).sel({
        lat_dim: ref[lat_dim],
        lon_dim: ref[lon_dim],
    })


def _select_climatology_difference(
    s: Settings,
    dataset: XarrayDataset | XarraySubset,
    delta: xr.DataArray,
    indices: Sequence[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Expand only the climatological fields needed by these samples."""

    ref = dataset.target_ds
    dims = ref.earthml.guessed_dims
    time_dim = dims.time
    lat_dim = dims.latitude
    lon_dim = dims.longitude

    if time_dim is None or lat_dim is None or lon_dim is None:
        raise ValueError("Cannot identify target time/latitude/longitude dims")

    _, n_channels, height, width = dataset.y_shape
    n_per_init = dataset.samples_per_init

    times = ref[time_dim].values
    if len(dataset) != len(times) * n_per_init:
        raise ValueError("Dataset sample/time mismatch")

    sample_indices = np.asarray(indices, dtype=np.int64)
    time_indices = sample_indices // n_per_init
    member_indices = sample_indices % n_per_init

    # Unique initialization dates avoid replicating the climatology for
    # ensemble members before the final sample selection.
    unique_times, inverse = np.unique(
        time_indices,
        return_inverse=True,
    )

    selected = select_clim_for_time(
        delta.to_dataset(name="baseline_difference"),
        times[unique_times],
        s.clim_period,
        time_dim=time_dim,
    )["baseline_difference"]

    if (selected.sizes[lat_dim], selected.sizes[lon_dim]) != (height, width):
        raise ValueError("Climatology/target spatial dimensions differ")

    extra = set(selected.dims) - {time_dim, lat_dim, lon_dim, "realization"}
    if extra:
        raise ValueError(f"Unexpected climatology dimensions: {sorted(extra)}")

    if "realization" not in selected.dims:
        values = np.asarray(
            selected.transpose(time_dim, lat_dim, lon_dim).values
        ).copy()

        result = torch.as_tensor(values, dtype=dtype)
        result = result[inverse, None, :, :].expand(-1, n_channels, -1, -1)

    else:
        values = np.asarray(
            selected.transpose(time_dim, "realization", lat_dim, lon_dim).values
        ).copy()

        result = torch.as_tensor(values, dtype=dtype)
        n_realizations = result.shape[1]

        if n_realizations == n_per_init and n_channels == 1:
            # Time-major layout: realizations stored as separate samples.
            result = result[inverse, member_indices, :, :].unsqueeze(1)

        elif n_per_init == 1 and n_realizations == n_channels:
            # Realizations stored as channels.
            result = result[inverse]

        elif n_realizations == 1:
            result = result[inverse].expand(-1, n_channels, -1, -1)

        elif n_per_init == 1 and n_channels == 1:
            result = result.mean(dim=1, keepdim=True)[inverse]

        else:
            raise ValueError(
                "Cannot align climatology realizations with target: "
                f"climatology={tuple(result.shape)}, "
                f"target={dataset.y_shape}, "
                f"samples_per_init={n_per_init}"
            )

    expected = (len(indices), n_channels, height, width)
    if result.shape != expected:
        raise ValueError(f"Climatology/target shape mismatch: {result.shape} != {expected}")

    return result


# ==========================================================
# Normalized reference forecast
# ==========================================================


def get_normalized_baseline(
    s: Settings,
    dataset: XarrayDataset | XarraySubset,
    normalize_target: Normalize | MonthlyNormalize,
    target_sample_kwargs: dict,
    months: torch.Tensor,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
    *,
    climatological: bool = False,
    indices: Sequence[int] | None = None,
    mask_invalid: bool = False,
    climatology_delta: xr.DataArray | None = None,
) -> torch.Tensor:
    """Forecast reference in normalized NN target space.

    climatological=False selects the original dynamical forecast;
    climatological=True selects the conventional climatological correction.

    When indices are supplied, months and target_sample_kwargs must refer
    to those samples, in the same order. Only that batch is materialized.
    mask_invalid preserves missing reference values as NaN for verification.
    The default retains the historical diagnostic/saved-field behaviour.
    """

    selection = range(len(dataset)) if indices is None else tuple(indices)
    if not len(selection):
        raise ValueError("Cannot construct an empty baseline")

    if any(idx < 0 or idx >= len(dataset) for idx in selection):
        raise IndexError("Baseline sample index out of range")

    if months.numel() != len(selection):
        raise ValueError("Baseline sample/month mismatch")

    target_shape = (len(selection), *dataset.y_shape[1:])
    dtype = dataset.dataset.dtype if isinstance(dataset, XarraySubset) else dataset.dtype

    def forecast_tensor() -> torch.Tensor:
        channels = dataset.target_to_input_channel_indices()
        if len(channels) != target_shape[1]:
            raise ValueError("Cannot align central forecast channels with target")

        result = torch.empty(target_shape, dtype=dtype)

        # Keep the existing chunked retrieval for complete diagnostic fields.
        for start in range(0, len(selection), 8):
            stop = min(start + 8, len(selection))
            values, valid = dataset.get_raw_input_batch(
                selection[start:stop],
                channels=channels,
            )

            if mask_invalid:
                values = values.masked_fill(~valid, torch.nan)

            if values.shape != result[start:stop].shape:
                raise ValueError("Central forecast/target shape mismatch")

            result[start:stop] = values

        return result

    def climatology_difference() -> torch.Tensor:
        delta = climatology_delta
        if delta is None:
            delta = _climatology_difference(
                s,
                dataset,
                fc_clim,
                an_clim,
            )

        return _select_climatology_difference(
            s,
            dataset,
            delta,
            selection,
            dtype,
        )

    if s.target_mode == "analysis":
        baseline_raw = forecast_tensor()

        if climatological:
            baseline_raw = baseline_raw - climatology_difference()

    elif s.target_mode in {"residual", "residual_realization"}:
        baseline_raw = (
            -climatology_difference()
            if climatological
            else torch.zeros(target_shape, dtype=dtype)
        )

    elif s.target_mode == "anomaly":
        baseline_raw = forecast_tensor()

        if not climatological:
            baseline_raw = baseline_raw + climatology_difference()

    elif s.target_mode in {"anomaly_residual", "anomaly_residual_realization"}:
        baseline_raw = (
            torch.zeros(target_shape, dtype=dtype)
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

    if baseline_norm.shape != target_shape:
        raise ValueError(
            "Normalized baseline/target shape mismatch: "
            f"{tuple(baseline_norm.shape)} != {target_shape}"
        )

    return baseline_norm.detach().float().cpu()


# ==========================================================
# Validation/test dataset adapter
# ==========================================================


class BaselineDataset(Dataset):
    """Extend evaluation samples without modifying ordinary training samples.

    The normalizer and statistics are identical to those used by the target.
    Only the requested batch of reference fields is materialized. For anomaly
    targets, the compact climatology difference is computed once in the main
    process, not recomputed from training data in every DataLoader worker.
    """

    def __init__(
        self,
        dataset: XarrayDataset | XarraySubset,
        s: Settings,
        normalize_target: Normalize | MonthlyNormalize,
        fc_clim: xr.Dataset | None,
        an_clim: xr.Dataset | None,
    ) -> None:
        self.dataset = dataset
        self.settings = s
        self.normalize_target = normalize_target

        if dataset.transform_y is not normalize_target:
            raise ValueError("BaselineDataset requires the dataset's target normalizer")

        self.climatology_delta: xr.DataArray | None = None

        if s.target_mode in _ANOMALY_MODES:
            delta = _climatology_difference(
                s,
                dataset,
                fc_clim,
                an_clim,
            )

            # Materialize only compact climatology groups used by this split.
            # Do not expand the climatology to all sample timestamps.
            time_dim = dataset.target_ds.earthml.guessed_dims.time
            if time_dim is None:
                raise ValueError("Cannot identify target time dimension")

            times = pd.DatetimeIndex(dataset.target_ds[time_dim].values)
            group_dims = tuple(str(s.clim_period).split("_"))

            for dim in group_dims:
                delta = delta.sel({dim: np.unique(getattr(times, dim))})

            self.climatology_delta = delta.compute()

    def __len__(self) -> int:
        return len(self.dataset)

    @property
    def months(self) -> torch.Tensor:
        return self.dataset.months

    def _sample(self, idx: int):
        # Request the exact statistics already resolved for this target.
        # A subset must forward the parent index, not its local index.
        if isinstance(self.dataset, XarraySubset):
            return self.dataset.dataset._get_sample(
                self.dataset.indices[idx],
                return_target_stats=True,
            )

        return self.dataset._get_sample(
            idx,
            return_target_stats=True,
        )

    def __getitems__(self, indices: Sequence[int]) -> list[tuple]:
        samples = [self._sample(idx) for idx in indices]

        months = default_collate([sample[3] for sample in samples])
        target_kwargs = default_collate([sample[4] for sample in samples])

        baseline = get_normalized_baseline(
            s=self.settings,
            dataset=self.dataset,
            normalize_target=self.normalize_target,
            target_sample_kwargs=target_kwargs,
            months=months,
            fc_clim=None,
            an_clim=None,
            indices=indices,
            mask_invalid=True,
            climatology_delta=self.climatology_delta,
        )

        return [
            (*sample, baseline[i])
            for i, sample in enumerate(samples)
        ]

    def __getitem__(self, idx: int) -> tuple:
        return self.__getitems__((idx,))[0]

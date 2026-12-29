from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from operator import index
from typing import Literal

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset

from ..base import ClimPeriod
from ..logging import get_logger
from .channels import ChannelInfo, validate_channels
from .normalize import resolve_target_sample_kwargs

logger = get_logger(__name__)

# ==========================================================
# Channel storage
# ==========================================================

@dataclass(frozen=True)
class _ChannelStorage:
    """One physical variable, with singleton axes for absent dimensions.

    Both tensors have logical axis order (time, realization, latitude,
    longitude). Missing dimensions occupy singleton axes, without allocating
    repeated data.
    """

    values: torch.Tensor
    mask: torch.Tensor

    def select(
        self,
        time_indices: torch.Tensor,
        realization_indices: torch.Tensor,
        spatial_shape: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        times = (
            time_indices
            if self.values.shape[0] > 1
            else torch.zeros_like(time_indices)
        )
        realizations = (
            realization_indices
            if self.values.shape[1] > 1
            else torch.zeros_like(realization_indices)
        )

        shape = (len(times), *spatial_shape)

        return (
            self.values[times, realizations].expand(shape),
            self.mask[times, realizations].expand(shape),
        )


@dataclass(frozen=True)
class _ChannelSelection:
    """Map a logical tensor channel to one stored physical variable"""

    storage_index: int
    realization: int | None = None
    period: int | None = None


@dataclass(frozen=True)
class _DatasetLayout:
    time: str
    realization: str | None
    latitude: str
    longitude: str
    n_times: int
    n_realizations: int
    spatial_shape: tuple[int, int]

    @property
    def dims(self) -> tuple[str | None, ...]:
        return (
            self.time,
            self.realization,
            self.latitude,
            self.longitude,
        )

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        channels: Sequence[ChannelInfo],
    ) -> "_DatasetLayout":
        guessed = ds.earthml.guessed_dims
        time = guessed.time
        latitude = guessed.latitude
        longitude = guessed.longitude
        realization = guessed.realization

        used_dims = {
            dim
            for channel in channels
            for dim in ds[channel.name].dims
        }

        required = (time, latitude, longitude)

        if any(dim is None or dim not in used_dims for dim in required):
            raise ValueError(
                f"Dataset must contain time and spatial dimensions: {used_dims}"
            )

        if realization not in used_dims:
            realization = None

        supported = set(required)
        if realization is not None:
            supported.add(realization)

        if unexpected := used_dims - supported:
            raise ValueError(f"Unsupported dataset dimensions: {unexpected}")

        n_times = ds.sizes[time]
        n_realizations = ds.sizes[realization] if realization is not None else 1
        spatial_shape = (ds.sizes[latitude], ds.sizes[longitude])

        if min(n_times, n_realizations, *spatial_shape) <= 0:
            raise ValueError("Dataset dimensions must be nonempty")

        return cls(
            time=time,
            realization=realization,
            latitude=latitude,
            longitude=longitude,
            n_times=n_times,
            n_realizations=n_realizations,
            spatial_shape=spatial_shape,
        )


def _materialize_channel(
    da: xr.DataArray,
    layout: _DatasetLayout,
    *,
    fill_nan_value: float,
    average_realizations: bool = False,
) -> _ChannelStorage:
    """Materialize one variable without broadcasting missing dimensions."""

    dims = tuple(
        dim
        for dim in layout.dims
        if dim is not None and dim in da.dims
    )

    # Own the array before filling it. Never mutate the source xarray object,
    # which is also used for physical reconstruction.
    values = np.array(
        da.transpose(*dims).astype(np.float32).to_numpy(),
        dtype=np.float32,
        copy=True,
    )

    mask = np.isfinite(values)

    if average_realizations and layout.realization in dims:
        axis = dims.index(layout.realization)

        # Match the previous target reduction: nanmean before filling,
        # with validity determined by any finite ensemble member.
        values = np.asarray(np.nanmean(values, axis=axis), dtype=np.float32)
        mask = np.asarray(np.any(mask, axis=axis), dtype=np.bool_)
        dims = tuple(dim for dim in dims if dim != layout.realization)

    # No second full-sized filled array is retained.
    np.copyto(
        values,
        np.float32(fill_nan_value),
        where=~mask,
    )

    shape = tuple(
        da.sizes[dim] if dim is not None and dim in dims else 1
        for dim in layout.dims
    )

    return _ChannelStorage(
        values=torch.from_numpy(values.reshape(shape)),
        mask=torch.from_numpy(mask.reshape(shape)),
    )


def _normalize_indices(
    indices: Sequence[int],
    size: int,
) -> list[int]:
    result = []

    for item in indices:
        idx = index(item)

        if idx < 0:
            idx += size

        if not 0 <= idx < size:
            raise IndexError(f"Index {item} out of range for size {size}")

        result.append(idx)

    return result

# ==========================================================
# Raw sample and batch interface
# ==========================================================

class _RawDataset(Dataset):
    """Common explicit raw-data interface for datasets and subsets"""

    dtype = torch.float32

    def get_raw_input_batch(
        self,
        indices: Sequence[int],
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def get_raw_target_batch(
        self,
        indices: Sequence[int],
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def get_raw_input(
        self,
        idx: int,
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.get_raw_input_batch([idx], channels=channels)
        return x[0], mask[0]

    def get_raw_target(
        self,
        idx: int,
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, mask = self.get_raw_target_batch([idx], channels=channels)
        return y[0], mask[0]

    def get_raw_batch(
        self,
        indices: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return untransformed (x, y, input_mask, target_mask)"""
        indices = tuple(indices)

        x, mx = self.get_raw_input_batch(indices)
        y, my = self.get_raw_target_batch(indices)

        return x, y, mx, my

    def get_raw_sample(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, mx = self.get_raw_input(idx)
        y, my = self.get_raw_target(idx)

        return x, y, mx, my

    def iter_raw_batches(
        self,
        batch_size: int,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Iterate over raw batches in dataset sample order"""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        for start in range(0, len(self), batch_size):
            stop = min(start + batch_size, len(self))
            yield self.get_raw_batch(range(start, stop))

# ==========================================================
# Xarray dataset
# ==========================================================

class XarrayDataset(_RawDataset):
    """Store physical channels compactly and assemble model samples on demand.

    Raw shapes exclude optional mask channels and use (N, C, H, W).
    Input and target xarray datasets are retained for physical reconstruction.
    """

    def __init__(
        self,
        input_ds: xr.Dataset,
        target_ds: xr.Dataset,
        target_realization_avg: bool = True,
        transform_x: Callable | None = None,
        transform_y: Callable | None = None,
        transform_x_args: dict | None = None,
        transform_y_args: dict | None = None,
        channel_representation: Literal["variable", "realization", "init_period"] = "variable",
        init_period_dim: ClimPeriod = ClimPeriod.MONTH,
        output_realizations: Literal["deterministic", "ensemble"] = "deterministic",
        fill_nan_value: float = 0.0,
        pass_mask_as_input_extra_channel: bool = False,
        torch_mask: Literal["target", "input", "both"] = "both",
        sample_target_mean: Literal["input", "target"] = "input",
        sample_target_std: Literal["input", "target"] = "input",
        input_channels: Sequence[ChannelInfo] | None = None,
        target_channels: Sequence[ChannelInfo] | None = None,
        metadata_only: bool = False,
        return_target_stats: bool = False,
    ) -> None:
        if not isinstance(input_ds, xr.Dataset) or not isinstance(target_ds, xr.Dataset):
            raise TypeError("input_ds and target_ds must be xarray datasets")

        if channel_representation not in ("variable", "realization", "init_period"):
            raise ValueError(f"Unsupported channel representation: {channel_representation}")

        if output_realizations not in ("deterministic", "ensemble"):
            raise ValueError(f"Unsupported output_realizations: {output_realizations}")

        if channel_representation == "init_period" and init_period_dim != ClimPeriod.MONTH:
            raise NotImplementedError(
                f"Only init_period_dim={ClimPeriod.MONTH} is supported"
            )

        self.input_ds = input_ds
        self.target_ds = target_ds
        self.fill_nan_value = fill_nan_value

        self.transform_x = transform_x
        self.transform_y = transform_y
        self.transform_x_args = transform_x_args or {}
        self.transform_y_args = transform_y_args or {}

        self.torch_mask = torch_mask
        self.channel_representation = channel_representation
        self.target_realization_avg = target_realization_avg
        self.output_realizations = output_realizations
        self.pass_mask_as_input_extra_channel = pass_mask_as_input_extra_channel
        self.sample_target_mean = sample_target_mean
        self.sample_target_std = sample_target_std
        self.return_target_stats = return_target_stats

        # ----------------------------------------------------------
        # Source channels and sample layout
        # ----------------------------------------------------------

        source_x = self._prepare_source_channels(input_ds, input_channels, "input")
        source_y = self._prepare_source_channels(target_ds, target_channels, "target")

        x_layout = _DatasetLayout.from_dataset(input_ds, source_x)
        y_layout = _DatasetLayout.from_dataset(target_ds, source_y)

        if x_layout.n_times != y_layout.n_times:
            raise ValueError("Input and target initialization counts differ")

        if x_layout.spatial_shape != y_layout.spatial_shape:
            raise ValueError("Input and target spatial shapes differ")

        times = pd.DatetimeIndex(input_ds[x_layout.time].values)
        target_times = pd.DatetimeIndex(target_ds[y_layout.time].values)

        if not times.equals(target_times):
            raise ValueError("Input and target initialization times differ")

        self.n_init_times = x_layout.n_times
        self._spatial_shape = x_layout.spatial_shape

        x_realizations = x_layout.n_realizations
        average_target = (
            channel_representation == "realization"
            or target_realization_avg
        )
        y_realizations = 1 if average_target else y_layout.n_realizations

        if channel_representation == "realization":
            self.samples_per_init = 1
            target_channel_realizations = (
                x_realizations if output_realizations == "ensemble" else 1
            )
        else:
            if (
                x_realizations > 1
                and y_realizations > 1
                and x_realizations != y_realizations
            ):
                raise ValueError("Input and target realization counts differ")

            self.samples_per_init = max(x_realizations, y_realizations)
            target_channel_realizations = 1

        base_months = torch.as_tensor(
            times.month.to_numpy(),
            dtype=torch.long,
        )
        self.months = base_months.repeat_interleave(self.samples_per_init)

        # ----------------------------------------------------------
        # Logical tensor channels (no repeated storage)
        # ----------------------------------------------------------

        period_count = 12 if channel_representation == "init_period" else 1
        target_representation = (
            "realization" if channel_representation == "realization" else "variable"
        )

        self.tensor_input_channels = self._expand_channel_info(
            source_x,
            representation=channel_representation,
            realization_count=x_realizations,
            period_count=period_count,
        )
        self.target_channels = self._expand_channel_info(
            source_y,
            representation=target_representation,
            realization_count=target_channel_realizations,
            period_count=1,
        )

        self._input_selection = self._make_channel_selection(
            len(source_x),
            representation=channel_representation,
            realization_count=x_realizations,
            period_count=period_count,
        )
        self._target_selection = self._make_channel_selection(
            len(source_y),
            representation=target_representation,
            realization_count=target_channel_realizations,
            period_count=1,
        )

        self.input_channels = self.tensor_input_channels

        if self.pass_mask_as_input_extra_channel:
            if channel_representation == "realization":
                self.input_channels += (
                    ChannelInfo(name="input_mask", normalize=False),
                )
            else:
                self.input_channels += tuple(
                    ChannelInfo(name=f"mask__{c.name}", normalize=False)
                    for c in self.tensor_input_channels
                )

        validate_channels(self.input_channels)
        validate_channels(self.target_channels)

        n_samples = self.n_init_times * self.samples_per_init

        self.x_shape = (
            n_samples,
            len(self.tensor_input_channels),
            *self._spatial_shape,
        )
        self.y_shape = (
            n_samples,
            len(self.target_channels),
            *self._spatial_shape,
        )

        # ----------------------------------------------------------
        # Materialize each physical variable once
        # ----------------------------------------------------------

        self.metadata_only = metadata_only

        self._input_storage: tuple[_ChannelStorage, ...] = ()
        self._target_storage: tuple[_ChannelStorage, ...] = ()

        if self.metadata_only:
            logger.info(
                "Metadata-only dataset: x=%s, y=%s",
                self.x_shape,
                self.y_shape,
            )
            return

        self._input_storage = self._materialize_channels(
            input_ds,
            source_x,
            x_layout,
            label="input",
        )

        self._target_storage = self._materialize_channels(
            target_ds,
            source_y,
            y_layout,
            label="target",
            average_realizations=average_target,
        )

    # ----------------------------------------------------------
    # Channel metadata and layout
    # ----------------------------------------------------------

    @staticmethod
    def _prepare_source_channels(
        ds: xr.Dataset,
        channels: Sequence[ChannelInfo] | None,
        label: str,
    ) -> tuple[ChannelInfo, ...]:
        variables = tuple(ds.data_vars)

        if not variables:
            raise ValueError(f"{label} dataset contains no variables")

        if channels is None:
            channels = tuple(
                ChannelInfo(
                    name=name,
                    variable=ds[name].attrs.get("channel_variable", name),
                    temporal_offset=ds[name].attrs.get("channel_temporal_offset", None),
                    normalize=ds[name].attrs.get("channel_normalize", True),
                )
                for name in variables
            )
        else:
            channels = tuple(channels)

        validate_channels(channels)

        names = tuple(c.name for c in channels)
        if len(names) != len(variables) or set(names) != set(variables):
            raise ValueError(
                f"{label} channels must describe exactly the xarray data variables: "
                f"expected={variables}, received={names}"
            )

        return channels

    @staticmethod
    def _expand_channel_info(
        channels: tuple[ChannelInfo, ...],
        *,
        representation: str,
        realization_count: int,
        period_count: int,
    ) -> tuple[ChannelInfo, ...]:
        if representation == "realization" and realization_count > 1:
            return tuple(
                replace(c, name=f"{c.name}__r{r}")
                for c in channels
                for r in range(realization_count)
            )

        if representation == "init_period":
            return tuple(
                replace(c, name=f"{c.name}__period{period}")
                for period in range(period_count)
                for c in channels
            )

        return channels

    @staticmethod
    def _make_channel_selection(
        n_channels: int,
        *,
        representation: str,
        realization_count: int,
        period_count: int,
    ) -> tuple[_ChannelSelection, ...]:
        if representation == "realization":
            return tuple(
                _ChannelSelection(storage_index=c, realization=r)
                for c in range(n_channels)
                for r in range(realization_count)
            )

        if representation == "init_period":
            return tuple(
                _ChannelSelection(storage_index=c, period=period)
                for period in range(period_count)
                for c in range(n_channels)
            )

        return tuple(_ChannelSelection(storage_index=c) for c in range(n_channels))

    def _materialize_channels(
        self,
        ds: xr.Dataset,
        channels: Sequence[ChannelInfo],
        layout: _DatasetLayout,
        *,
        label: str,
        average_realizations: bool = False,
    ) -> tuple[_ChannelStorage, ...]:
        logger.info("Materializing %s storage: %d variables", label, len(channels))

        storage = tuple(
            _materialize_channel(
                ds[channel.name],
                layout,
                fill_nan_value=self.fill_nan_value,
                average_realizations=average_realizations,
            )
            for channel in channels
        )

        nbytes = sum(
            item.values.numel() * item.values.element_size()
            + item.mask.numel() * item.mask.element_size()
            for item in storage
        )

        logger.info("%s storage complete: %.2f GiB", label.capitalize(), nbytes / 1024**3)

        return storage

    def target_to_input_channel_indices(self) -> tuple[int, ...]:
        """Map target channels to unambiguous central input channels."""
        mapping: list[int] = []

        for target in self.target_channels:
            if target.variable is None:
                raise ValueError(f"Target {target.name!r} has no physical variable")

            candidates = [
                i
                for i, channel in enumerate(self.tensor_input_channels)
                if channel.variable == target.variable
                and channel.temporal_offset in (0, None)
                and channel.normalize
            ]

            explicit = [
                i for i in candidates
                if self.tensor_input_channels[i].temporal_offset == 0
            ]
            candidates = explicit if explicit else candidates

            if len(candidates) != 1:
                raise ValueError(
                    f"Target {target.name!r} requires exactly one central input "
                    f"channel for {target.variable!r}, found {candidates}"
                )

            mapping.append(candidates[0])

        return tuple(mapping)

    # ----------------------------------------------------------
    # Raw retrieval
    # ----------------------------------------------------------

    def __len__(self) -> int:
        return self.n_init_times * self.samples_per_init

    def _assemble_batch(
        self,
        indices: Sequence[int],
        storage: tuple[_ChannelStorage, ...],
        selection: tuple[_ChannelSelection, ...],
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.metadata_only:
            raise RuntimeError("Cannot retrieve samples from a metadata-only dataset")

        sample_indices = torch.tensor(
            _normalize_indices(indices, len(self)),
            dtype=torch.long,
        )

        channel_indices = (
            range(len(selection))
            if channels is None
            else _normalize_indices(channels, len(selection))
        )

        time_indices = sample_indices // self.samples_per_init
        realization_indices = sample_indices % self.samples_per_init
        months = self.months[sample_indices]

        shape = (len(sample_indices), len(channel_indices), *self._spatial_shape)
        values = torch.empty(shape, dtype=self.dtype)
        mask = torch.empty(shape, dtype=torch.bool)

        for position, channel_index in enumerate(channel_indices):
            channel = selection[channel_index]
            source = storage[channel.storage_index]

            members = (
                realization_indices
                if channel.realization is None
                else torch.full_like(realization_indices, channel.realization)
            )

            if channel.period is None:
                field, valid = source.select(
                    time_indices,
                    members,
                    self._spatial_shape,
                )

                values[:, position] = field
                mask[:, position] = valid
            else:
                # Inactive initialization-period channels have zero values
                # and false masks, irrespective of fill_nan_value
                values[:, position].zero_()
                mask[:, position].zero_()

                active = months == channel.period + 1

                if active.any():
                    field, valid = source.select(
                        time_indices[active],
                        members[active],
                        self._spatial_shape,
                    )

                    values[active, position] = field
                    mask[active, position] = valid

        return values, mask

    def get_raw_input_batch(
        self,
        indices: Sequence[int],
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._assemble_batch(
            indices,
            self._input_storage,
            self._input_selection,
            channels=channels,
        )

    def get_raw_target_batch(
        self,
        indices: Sequence[int],
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        return self._assemble_batch(
            indices,
            self._target_storage,
            self._target_selection,
            channels=channels,
        )

    # ----------------------------------------------------------
    # Model sample and transformations
    # ----------------------------------------------------------

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._get_sample(
            idx,
            return_target_stats=self.return_target_stats,
        )

    def _get_sample(
        self,
        idx: int,
        *,
        return_target_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y, mx, my = self.get_raw_sample(idx)

        if self.torch_mask == "target":
            mask = my
        elif self.torch_mask == "input":
            mask = mx
        elif self.torch_mask == "both":
            if self.channel_representation == "init_period":
                input_valid = mx.any(dim=0, keepdim=True)
                mask = input_valid & my
            else:
                mask = mx & my
        else:
            raise ValueError(f"Unsupported torch_mask={self.torch_mask}")

        months = int(self.months[idx].item())

        if self.transform_x is not None:
            input_kwargs = {}

            if self.transform_x.uses_sample_stats:
                sample_mean, sample_std = self.transform_x.resolve_sample_mean_or_std(
                    tensor=x,
                    mask=mx,
                )

                if self.transform_x.mean_spec == "sample":
                    input_kwargs["mean"] = sample_mean

                if self.transform_x.std_spec == "sample":
                    input_kwargs["std"] = sample_std

            x = self.transform_x(
                x,
                mask=mx,
                months=months,
                **input_kwargs,
                **self.transform_x_args,
            )

        target_kwargs = {}

        if self.transform_y is not None:
            target_kwargs = resolve_target_sample_kwargs(
                dataset=self,
                normalize_input=self.transform_x,
                normalize_target=self.transform_y,
                idx=idx,
            )

            y = self.transform_y(
                y,
                mask=my,
                months=months,
                **target_kwargs,
                **self.transform_y_args,
            )

        x_fill = self.fill_nan_value if self.transform_x is None else 0.0

        x = x.masked_fill(~mx, x_fill)
        y = y.masked_fill(~my, 0.0)

        if self.pass_mask_as_input_extra_channel:
            if self.channel_representation == "realization":
                mask_channel = mx.any(dim=0, keepdim=True).to(dtype=x.dtype)
            else:
                mask_channel = mx.to(dtype=x.dtype)

            x = torch.cat([x, mask_channel], dim=0)

        if return_target_stats:
            return x, y, mask, self.months[idx], target_kwargs

        return x, y, mask, self.months[idx]

# ==========================================================
# Dataset subsets
# ==========================================================

class XarraySubset(_RawDataset):
    """An initialization-aware view of a parent dataset, without data copies"""

    def __init__(
        self,
        dataset: XarrayDataset,
        sample_indices: Sequence[int],
        time_indices: Sequence[int],
    ) -> None:
        self.dataset = dataset
        self.return_target_stats = dataset.return_target_stats
        self.indices = _normalize_indices(sample_indices, len(dataset))
        self.time_indices = _normalize_indices(time_indices, dataset.n_init_times)

        expected_samples = len(self.time_indices) * dataset.samples_per_init

        if len(self.indices) != expected_samples:
            raise ValueError(
                "XarraySubset must contain complete initialization groups: "
                f"got {len(self.indices)} sample indices for "
                f"{len(self.time_indices)} initialization times with "
                f"{dataset.samples_per_init} samples per initialization "
                f"(expected {expected_samples})."
            )

        if not self.indices or not self.time_indices:
            raise ValueError("XarraySubset cannot be empty")

        input_time_dim = dataset.input_ds.earthml.guessed_dims.time
        target_time_dim = dataset.target_ds.earthml.guessed_dims.time

        if input_time_dim is None or target_time_dim is None:
            raise ValueError("Could not determine input/target time dimension")

        self.input_ds = dataset.input_ds.isel({input_time_dim: self.time_indices})
        self.target_ds = dataset.target_ds.isel({target_time_dim: self.time_indices})

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset._get_sample(
            self.indices[idx],
            return_target_stats=self.return_target_stats,
        )

    def _parent_indices(self, indices: Sequence[int]) -> list[int]:
        return [self.indices[i] for i in _normalize_indices(indices, len(self))]

    def get_raw_input_batch(
        self,
        indices: Sequence[int],
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dataset.get_raw_input_batch(
            self._parent_indices(indices),
            channels=channels,
        )

    def get_raw_target_batch(
        self,
        indices: Sequence[int],
        *,
        channels: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dataset.get_raw_target_batch(
            self._parent_indices(indices),
            channels=channels,
        )

    @property
    def x_shape(self) -> tuple[int, ...]:
        return (len(self), *self.dataset.x_shape[1:])

    @property
    def y_shape(self) -> tuple[int, ...]:
        return (len(self), *self.dataset.y_shape[1:])

    @property
    def months(self) -> torch.Tensor:
        return self.dataset.months[self.indices]

    def target_to_input_channel_indices(self) -> tuple[int, ...]:
        return self.dataset.target_to_input_channel_indices()

    @property
    def input_channels(self) -> tuple[ChannelInfo, ...]:
        return self.dataset.input_channels

    @property
    def tensor_input_channels(self) -> tuple[ChannelInfo, ...]:
        return self.dataset.tensor_input_channels

    @property
    def target_channels(self) -> tuple[ChannelInfo, ...]:
        return self.dataset.target_channels

    @property
    def channel_representation(self):
        return self.dataset.channel_representation

    @property
    def samples_per_init(self):
        return self.dataset.samples_per_init

    @property
    def n_init_times(self):
        return len(self.time_indices)

    @property
    def target_realization_avg(self):
        return self.dataset.target_realization_avg

    @property
    def output_realizations(self):
        return self.dataset.output_realizations

    @property
    def torch_mask(self):
        return self.dataset.torch_mask

    @property
    def fill_nan_value(self):
        return self.dataset.fill_nan_value

    @property
    def transform_x(self):
        return self.dataset.transform_x

    @transform_x.setter
    def transform_x(self, value):
        self.dataset.transform_x = value

    @property
    def transform_y(self):
        return self.dataset.transform_y

    @transform_y.setter
    def transform_y(self, value):
        self.dataset.transform_y = value

    @property
    def transform_x_args(self):
        return self.dataset.transform_x_args

    @property
    def transform_y_args(self):
        return self.dataset.transform_y_args

    @property
    def sample_target_mean(self):
        return self.dataset.sample_target_mean

    @sample_target_mean.setter
    def sample_target_mean(self, value):
        self.dataset.sample_target_mean = value

    @property
    def sample_target_std(self):
        return self.dataset.sample_target_std

    @sample_target_std.setter
    def sample_target_std(self, value):
        self.dataset.sample_target_std = value

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import joblib
import torch

from ..base.definitions import NormalizationMode
from ..logging import get_logger

if TYPE_CHECKING:
    from ..base.settings import Settings
    from .dataset import XarrayDataset, XarraySubset


logger = get_logger(__name__)


class Normalize:
    """Independently configure mean and standard deviation.

    Numeric/tensor values are fixed. Global/channel/gridpoint statistics are
    fitted on training data. Sample statistics are calculated dynamically.
    Data has shape (N,C,H,W), or (C,H,W) for a single sample.
    """

    def __init__(
        self,
        mean: NormalizationMode = "channel",
        std: NormalizationMode = "channel",
        *,
        eps: float = 1e-6,
        exclude_channels: Sequence[int] | None = None,
    ) -> None:
        self.mean_spec = mean
        self.std_spec = std
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self.eps = eps
        self.exclude_channels = tuple(exclude_channels or ())
        self.n_channels: int | None = None
        self.included_channels: tuple[int, ...] | None = None
        self.excluded_channels: tuple[int, ...] | None = None
        for spec in (mean, std):
            if isinstance(spec, str) and spec not in {
                "global", "channel", "gridpoint", "sample"
            }:
                raise ValueError(f"Unknown statistic specification: {spec!r}")


    def fitted(self) -> bool:
        return (
            self.n_channels is not None
            and (self.mean is not None or self._is_sample(self.mean_spec))
            and (self.std is not None or self._is_sample(self.std_spec))
        )


    @staticmethod
    def _is_sample(spec: NormalizationMode) -> bool:
        return isinstance(spec, str) and spec == "sample"

    @property
    def uses_sample_stats(self) -> bool:
        return (
            self._is_sample(self.mean_spec)
            or self._is_sample(self.std_spec)
        )


    @staticmethod
    def _reduce_dims(spec: str) -> tuple[int, ...]:
        return {
            "global": (0, 1, 2, 3),
            "channel": (0, 2, 3),
            "gridpoint": (0,),
        }[spec]


    @staticmethod
    def _prepare_mask(
        data: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if data.ndim not in (3, 4):
            raise ValueError(
                "Expected data shape (N,C,H,W) or (C,H,W), "
                f"got {tuple(data.shape)}"
            )

        finite_mask = torch.isfinite(data)

        if mask is None:
            return finite_mask

        if mask.shape != data.shape:
            raise ValueError(
                f"Mask shape mismatch: expected {tuple(data.shape)}, "
                f"got {tuple(mask.shape)}"
            )

        return (
            mask.to(device=data.device, dtype=torch.bool)
            & finite_mask
        )


    @staticmethod
    def _masked_mean_std(
        data: torch.Tensor,
        mask: torch.Tensor,
        *,
        reduce_dims: tuple[int, ...],
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calc_dtype = (
            torch.float32
            if data.dtype in (torch.float16, torch.bfloat16)
            else data.dtype
        )

        data = data.to(dtype=calc_dtype)
        mask = mask.to(device=data.device, dtype=torch.bool)

        count = mask.sum(
            dim=reduce_dims,
            keepdim=True,
        )

        if torch.any(count == 0):
            empty_groups = torch.nonzero(
                count == 0,
                as_tuple=False,
            )
            raise ValueError(
                "Cannot calculate normalization statistics because "
                f"some groups contain no valid values: {empty_groups.tolist()}"
            )

        count = count.to(dtype=calc_dtype)

        safe_data = torch.where(
            mask,
            data,
            torch.zeros(
                (),
                device=data.device,
                dtype=calc_dtype,
            ),
        )

        mean = safe_data.sum(
            dim=reduce_dims,
            keepdim=True,
        ) / count

        centered = torch.where(
            mask,
            data - mean,
            torch.zeros(
                (),
                device=data.device,
                dtype=calc_dtype,
            ),
        )

        variance = centered.square().sum(
            dim=reduce_dims,
            keepdim=True,
        ) / count

        std = torch.sqrt(variance).clamp_min(eps)

        return mean, std


    def _resolve_channels(
        self,
        n_channels: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        resolved_excluded: set[int] = set()

        for channel in self.exclude_channels:
            resolved = channel if channel >= 0 else n_channels + channel

            if not 0 <= resolved < n_channels:
                raise ValueError(
                    f"Excluded channel index {channel} is invalid for "
                    f"{n_channels} channels."
                )

            resolved_excluded.add(resolved)

        excluded = tuple(sorted(resolved_excluded))
        included = tuple(
            channel
            for channel in range(n_channels)
            if channel not in resolved_excluded
        )

        if not included:
            raise ValueError(
                "All input channels were excluded from normalization."
            )

        return included, excluded


    @staticmethod
    def _validate_statistic(
        name: Literal["mean", "std"],
        value: torch.Tensor,
        data_shape: tuple[int, ...],
    ) -> None:
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite")

        if name == "std" and not torch.all(value > 0):
            raise ValueError("std must be positive")

        try:
            result_shape = torch.broadcast_shapes(data_shape, value.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} cannot broadcast "
                f"to data shape {data_shape}"
            ) from exc

        if result_shape != data_shape:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} would expand "
                f"data shape {data_shape} to {result_shape}"
            )


    def _set_channel_configuration(
        self,
        n_channels: int,
    ) -> None:
        included, excluded = self._resolve_channels(n_channels)

        self.n_channels = n_channels
        self.included_channels = included
        self.excluded_channels = excluded


    def _check_channel_configuration(
        self,
        tensor: torch.Tensor,
    ) -> None:
        if self.n_channels is None or self.included_channels is None:
            raise ValueError("Normalizer channel configuration is not initialized")

        if tensor.ndim not in (3, 4):
            raise ValueError(
                "Expected tensor shape (N,C,H,W) or (C,H,W), "
                f"got {tuple(tensor.shape)}"
            )

        channel_dim = 1 if tensor.ndim == 4 else 0
        actual_channels = tensor.shape[channel_dim]

        if actual_channels != self.n_channels:
            raise ValueError(
                f"Normalizer was fitted with {self.n_channels} channels, "
                f"but received a tensor with {actual_channels} channels"
            )


    def _select_included_channels(
        self,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        self._check_channel_configuration(tensor)

        assert self.included_channels is not None

        if not self.excluded_channels:
            return tensor

        indices = torch.as_tensor(
            self.included_channels,
            device=tensor.device,
            dtype=torch.long,
        )

        channel_dim = 1 if tensor.ndim == 4 else 0
        return tensor.index_select(channel_dim, indices)


    def _restore_included_channels(
        self,
        original: torch.Tensor,
        transformed: torch.Tensor,
    ) -> torch.Tensor:
        self._check_channel_configuration(original)

        assert self.included_channels is not None

        if not self.excluded_channels:
            return transformed

        indices = torch.as_tensor(
            self.included_channels,
            device=original.device,
            dtype=torch.long,
        )

        result = original.clone()
        channel_dim = 1 if original.ndim == 4 else 0

        result.index_copy_(
            channel_dim,
            indices,
            transformed,
        )

        return result


    def _configure_dataset_channels(
        self,
        dataset: XarrayDataset | XarraySubset,
        dim: Literal["x", "y"],
    ) -> tuple[int, ...]:
        if dim not in ("x", "y"):
            raise ValueError(f"Unsupported dimension: {dim!r}")

        shape = dataset.x_shape if dim == "x" else dataset.y_shape
        if len(shape) != 4:
            raise ValueError(f"Expected (N,C,H,W), got {shape}")

        metadata = (
            dataset.tensor_input_channels if dim == "x" else dataset.target_channels
        )
        if len(metadata) != shape[1]:
            raise ValueError("Channel metadata does not match data shape")

        excluded = tuple(i for i, c in enumerate(metadata) if not c.normalize)
        if self.exclude_channels and excluded:
            if self._resolve_channels(shape[1])[1] != excluded:
                raise ValueError("Explicit channel exclusions conflict with channel metadata")
        elif not self.exclude_channels:
            self.exclude_channels = excluded

        self._set_channel_configuration(shape[1])
        assert self.included_channels is not None

        return (1, len(self.included_channels), *shape[2:])

    @staticmethod
    def _batch_size(
        shape: tuple[int, ...],
        batch_size: int,
    ) -> int:
        """Bound the float64 working array to approximately 32 MiB per batch."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        elements = shape[1] * shape[2] * shape[3]
        return min(batch_size, max(1, (32 * 1024**2) // (8 * elements)))

    def _stream_statistics(
        self,
        dataset: XarrayDataset | XarraySubset,
        *,
        dim: Literal["x", "y"],
        specs: Sequence[str],
        batch_size: int,
        indices: Sequence[int] | None = None,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Merge masked batch moments using the parallel variance algorithm."""
        assert self.included_channels is not None

        if not specs:
            return {}

        shape = dataset.x_shape if dim == "x" else dataset.y_shape
        batch_size = self._batch_size(
            (1, len(self.included_channels), *shape[2:]),
            batch_size,
        )
        indices = range(len(dataset)) if indices is None else indices
        if not len(indices):
            raise ValueError("Cannot fit statistics on an empty selection")

        retrieve = (
            dataset.get_raw_input_batch if dim == "x" else dataset.get_raw_target_batch
        )
        moments: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for start in range(0, len(indices), batch_size):
            data, mask = retrieve(
                indices[start:start + batch_size],
                channels=self.included_channels,
            )
            valid = self._prepare_mask(data, mask)
            data = data.to(dtype=torch.float64)
            safe = data.masked_fill(~valid, 0.0)

            for spec in specs:
                dims = self._reduce_dims(spec)
                count = valid.sum(dim=dims, keepdim=True).to(torch.float64)
                mean = safe.sum(dim=dims, keepdim=True) / count.clamp_min(1)
                centered = (data - mean).masked_fill_(~valid, 0.0)
                m2 = centered.square_().sum(dim=dims, keepdim=True)
                del centered

                if spec in moments:
                    old_count, old_mean, old_m2 = moments[spec]
                    total = old_count + count
                    delta = mean - old_mean
                    mean = old_mean + delta * (count / total.clamp_min(1))
                    m2 = old_m2 + m2 + delta.square() * (
                        old_count * count / total.clamp_min(1)
                    )
                    count = total

                moments[spec] = count, mean, m2

            del data, mask, valid, safe

        fitted = {}
        for spec, (count, mean, m2) in moments.items():
            if torch.any(count == 0):
                empty_groups = torch.nonzero(count == 0, as_tuple=False)
                raise ValueError(
                    "Cannot calculate normalization statistics because "
                    f"some groups contain no valid values: {empty_groups.tolist()}"
                )

            std = (m2 / count).clamp_min(0).sqrt().clamp_min(self.eps)
            fitted[spec] = (
                mean.to(dtype=dataset.dtype).detach().cpu(),
                std.to(dtype=dataset.dtype).detach().cpu(),
            )

        return fitted

    def fit(
        self,
        dataset: XarrayDataset | XarraySubset,
        *,
        dim: Literal["x", "y"] = "x",
        filepath: str | Path | None = None,
        batch_size: int = 32,
    ) -> Normalize:
        included_shape = self._configure_dataset_channels(dataset, dim)
        specs = tuple(dict.fromkeys(
            spec for spec in (self.mean_spec, self.std_spec)
            if isinstance(spec, str) and not self._is_sample(spec)
        ))

        fitted_stats = self._stream_statistics(
            dataset,
            dim=dim,
            specs=specs,
            batch_size=batch_size,
        )

        for name, spec in (("mean", self.mean_spec), ("std", self.std_spec)):
            if self._is_sample(spec):
                value = None
            elif isinstance(spec, str):
                value = fitted_stats[spec][0 if name == "mean" else 1]
            else:
                value = torch.as_tensor(spec, dtype=dataset.dtype)
                if value.ndim == 1:
                    value = value.reshape(1, -1, 1, 1)
                elif value.ndim == 3:
                    value = value.unsqueeze(0)

            if value is not None:
                value = value.detach().cpu()
                self._validate_statistic(name, value, included_shape)

            setattr(self, name, value)

        if filepath is not None:
            self.save(filepath)

        return self

    def _resolve_mean_or_std(
        self,
        name: Literal["mean", "std"],
        included: torch.Tensor,
        provided: torch.Tensor | None,
        sample_value: torch.Tensor | None,
        *,
        inverse: bool,
    ) -> torch.Tensor:
        spec = self.mean_spec if name == "mean" else self.std_spec

        if self._is_sample(spec):
            value = provided if provided is not None else sample_value

            if value is None:
                raise ValueError(
                    f"Inverse normalization needs the original sample {name}"
                    if inverse else f"Missing sample {name}"
                )

        else:
            if provided is not None:
                raise ValueError(f"Cannot override non-sample {name}")

            value = getattr(self, name)

        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)

        if included.ndim == 3 and value.ndim == 4 and value.shape[0] == 1:
            value = value.squeeze(0)

        value = value.to(device=included.device, dtype=included.dtype)

        if self._is_sample(spec):
            expected_shape = (
                (*included.shape[:2], 1, 1)
                if included.ndim == 4
                else (included.shape[0], 1, 1)
            )

            if value.shape != expected_shape:
                raise ValueError(
                    f"Sample {name} must have shape {expected_shape}, "
                    f"got {tuple(value.shape)}"
                )

        self._validate_statistic(
            name,
            value,
            tuple(included.shape),
        )

        return value


    def resolve_sample_mean_or_std(
        self,
        tensor: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return masked spatial mean/std for each sample and included channel"""

        included = self._select_included_channels(tensor)

        reduce_dims = (2, 3) if included.ndim == 4 else (1, 2)

        included_mask = self._select_included_channels(mask) if mask is not None else None
        valid_mask = self._prepare_mask(included, included_mask)

        return self._masked_mean_std(
            data=included,
            mask=valid_mask,
            reduce_dims=reduce_dims,
            eps=self.eps,
        )


    def __call__(
        self,
        tensor: torch.Tensor,
        *,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self.fitted():
            raise ValueError("Normalizer is not fitted")

        included = self._select_included_channels(tensor)

        sample_mean = sample_std = None

        if self.uses_sample_stats and (
            (self._is_sample(self.mean_spec) and mean is None)
            or (self._is_sample(self.std_spec) and std is None)
        ):
            sample_mean, sample_std = self.resolve_sample_mean_or_std(tensor, mask=mask)

        mu = self._resolve_mean_or_std("mean", included, mean, sample_mean, inverse=False)
        sigma = self._resolve_mean_or_std("std", included, std, sample_std, inverse=False)

        normalized = (included - mu) / sigma

        return self._restore_included_channels(tensor, normalized)


    def inverse_tensor(
        self,
        tensor: torch.Tensor,
        *,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self.fitted():
            raise ValueError("Normalizer is not fitted")

        included = self._select_included_channels(tensor)

        mu = self._resolve_mean_or_std("mean", included, mean, None, inverse=True)
        sigma = self._resolve_mean_or_std("std", included, std, None, inverse=True)

        return self._restore_included_channels(tensor, included * sigma + mu)


    def save(
        self,
        filepath: str | Path,
    ) -> None:
        if not self.fitted():
            raise ValueError("Cannot save an unfitted normalizer")

        joblib.dump(self, filepath)


    @classmethod
    def load(
        cls,
        filepath: str | Path,
    ) -> Normalize:
        loaded = joblib.load(filepath)

        if not isinstance(loaded, cls) or not loaded.fitted():
            raise ValueError("Loaded object is not a fitted Normalize")

        return loaded


class MonthlyNormalize(Normalize):
    """
    Monthly configurable normalizer.

    Resulting stored shapes:

    global:
        (12, 1, 1, 1)

    channel:
        (12, C, 1, 1)

    gridpoint:
        (12, C, H, W)
    """

    def fit(
        self,
        dataset: XarrayDataset | XarraySubset,
        *,
        dim: Literal["x", "y"] = "x",
        filepath: str | Path | None = None,
        batch_size: int = 32,
    ) -> MonthlyNormalize:
        shape = self._configure_dataset_channels(dataset, dim)
        if any(
            not isinstance(spec, str) or self._is_sample(spec)
            for spec in (self.mean_spec, self.std_spec)
        ):
            raise NotImplementedError(
                "Monthly normalization requires global, channel or gridpoint statistics"
            )

        specs = tuple(dict.fromkeys((self.mean_spec, self.std_spec)))
        months = torch.as_tensor(dataset.months, dtype=torch.long)
        if months.shape != (len(dataset),):
            raise ValueError("Month count does not match sample count")
        if torch.any((months < 1) | (months > 12)):
            raise ValueError("Month values must be between 1 and 12")

        means = []
        stds = []
        for month in range(1, 13):
            indices = torch.nonzero(months == month, as_tuple=True)[0].tolist()
            if not indices:
                raise ValueError(f"No samples available for month {month}")

            stats = self._stream_statistics(
                dataset,
                dim=dim,
                specs=specs,
                batch_size=batch_size,
                indices=indices,
            )
            mean = stats[self.mean_spec][0]
            std = stats[self.std_spec][1]
            self._validate_statistic("mean", mean, shape)
            self._validate_statistic("std", std, shape)
            means.append(mean.squeeze(0))
            stds.append(std.squeeze(0))

        self.mean = torch.stack(means)
        self.std = torch.stack(stds)
        if filepath is not None:
            self.save(filepath)

        return self


    def _monthly_params_for(
        self,
        tensor: torch.Tensor,
        months: torch.Tensor | int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.fitted():
            raise ValueError("Normalizer is not fitted")

        months = torch.as_tensor(
            months,
            device=tensor.device,
            dtype=torch.long,
        )

        if torch.any((months < 1) | (months > 12)):
            raise ValueError("Month values must be between 1 and 12")

        all_mean = self.mean.to(
            device=tensor.device,
            dtype=tensor.dtype,
        )
        all_std = self.std.to(
            device=tensor.device,
            dtype=tensor.dtype,
        )

        if tensor.ndim == 3:
            if months.numel() != 1:
                raise ValueError(
                    "A (C,H,W) tensor requires exactly one month"
                )

            month_idx = int(months.item()) - 1
            mean = all_mean[month_idx]
            std = all_std[month_idx]

        elif tensor.ndim == 4:
            if months.ndim != 1:
                raise ValueError(
                    "For batched data, months must have shape (N,)"
                )

            if months.shape[0] != tensor.shape[0]:
                raise ValueError(
                    f"Month count {months.shape[0]} does not match "
                    f"batch size {tensor.shape[0]}"
                )

            indices = months - 1
            mean = all_mean.index_select(0, indices)
            std = all_std.index_select(0, indices)

        else:
            raise ValueError(
                "Expected tensor shape (N,C,H,W) or (C,H,W), "
                f"got {tuple(tensor.shape)}"
            )

        try:
            torch.broadcast_shapes(
                tensor.shape,
                mean.shape,
            )
        except RuntimeError as exc:
            raise ValueError(
                f"Monthly parameter shape {tuple(mean.shape)} cannot "
                f"broadcast to tensor shape {tuple(tensor.shape)}"
            ) from exc

        return mean, std


    def __call__(
        self,
        tensor: torch.Tensor,
        *,
        months: torch.Tensor | int,
        **kwargs,
    ) -> torch.Tensor:
        included = self._select_included_channels(tensor)

        mean, std = self._monthly_params_for(
            included,
            months,
        )

        normalized = (included - mean) / std

        return self._restore_included_channels(
            tensor,
            normalized,
        )


    def inverse_tensor(
        self,
        tensor: torch.Tensor,
        *,
        months: torch.Tensor | int,
        **kwargs,
    ) -> torch.Tensor:
        included = self._select_included_channels(tensor)

        mean, std = self._monthly_params_for(
            included,
            months,
        )

        restored = included * std + mean

        return self._restore_included_channels(
            tensor,
            restored,
        )

# ======================================================
# Utils
# ======================================================

def resolve_target_sample_kwargs(
    dataset: XarrayDataset | XarraySubset,
    normalize_input: Normalize | None,
    normalize_target: Normalize,
    idx: int | None = None,
    *,
    indices: Sequence[int] | None = None,
    batch_size: int = 32,
    sample_target_mean: Literal["input", "target"] | None = None,
    sample_target_std: Literal["input", "target"] | None = None,
) -> dict[str, torch.Tensor]:
    """Resolve target statistics for a sample, selected batch or all samples.

    Only the required physical channels are retrieved. All-sample requests
    accumulate small (N,C,1,1) statistics rather than dense spatial tensors.
    """
    if not normalize_target.uses_sample_stats:
        return {}

    if idx is not None and indices is not None:
        raise ValueError("Provide either idx or indices, not both")

    mean_source = dataset.sample_target_mean if sample_target_mean is None else sample_target_mean
    std_source = dataset.sample_target_std if sample_target_std is None else sample_target_std

    sources = {}
    if normalize_target.mean_spec == "sample":
        sources["mean"] = mean_source
    if normalize_target.std_spec == "sample":
        sources["std"] = std_source

    if any(source not in ("input", "target") for source in sources.values()):
        raise ValueError("Sample statistic source must be input or target")

    target_channels = normalize_target.included_channels
    if target_channels is None:
        raise ValueError("Target normalizer has no channel configuration")

    if idx is not None:
        selection = (idx,)
    else:
        selection = range(len(dataset)) if indices is None else tuple(indices)
    if not len(selection):
        raise ValueError("Cannot calculate statistics for an empty selection")

    result: dict[str, torch.Tensor] = {}

    # ----------------------------------------------------------
    # Input- and target-derived statistics
    # ----------------------------------------------------------

    for source in dict.fromkeys(sources.values()):
        if source == "input":
            if normalize_input is None or normalize_input.included_channels is None:
                raise ValueError("Fitted input normalizer is required for input-derived statistics")

            central = dataset.target_to_input_channel_indices()
            if len(central) != len(dataset.target_channels):
                raise ValueError("Target/input sample-statistics channel mapping mismatch")

            channels = tuple(central[channel] for channel in target_channels)
            if any(channel not in normalize_input.included_channels for channel in channels):
                raise ValueError("Central forecast channel is excluded from input normalization")

            retrieve = dataset.get_raw_input_batch
            shape = dataset.x_shape
            eps = normalize_input.eps
        else:
            channels = target_channels
            retrieve = dataset.get_raw_target_batch
            shape = dataset.y_shape
            eps = normalize_target.eps

        size = Normalize._batch_size((1, len(channels), *shape[2:]), batch_size)
        names = tuple(name for name, value in sources.items() if value == source)
        batches: dict[str, list[torch.Tensor]] = {name: [] for name in names}

        for start in range(0, len(selection), size):
            data, mask = retrieve(selection[start:start + size], channels=channels)
            valid = Normalize._prepare_mask(data, mask)
            mean, std = Normalize._masked_mean_std(
                data,
                valid,
                reduce_dims=(2, 3),
                eps=eps,
            )
            if "mean" in batches:
                batches["mean"].append(mean)
            if "std" in batches:
                batches["std"].append(std)

        for name, values in batches.items():
            value = torch.cat(values, dim=0)
            result[name] = value[0] if idx is not None else value

    return result


def load_or_fit_normalizers(
    s: Settings,
    train_dataset: XarrayDataset,
    val_dataset: XarrayDataset | None,
    weights_dir: Path,
    *,
    suffix: str = "",
    seed: int,
    allow_refit: bool = True,
) -> tuple[Normalize, Normalize]:
    """Load fitted normalizers or reproduce their training-data fit."""

    from .module import SplitDataModule

    if s.normalization != "full":
        raise NotImplementedError(
            "Only full normalization is currently supported"
        )

    input_path = (
        weights_dir / f"normalize_input{suffix}.joblib"
    )

    target_path = (
        weights_dir / f"normalize_target{suffix}.joblib"
    )

    if input_path.exists() and target_path.exists():
        return (
            Normalize.load(input_path),
            Normalize.load(target_path),
        )

    if not allow_refit:
        raise FileNotFoundError(
            f"Missing fitted normalizers in {weights_dir}"
        )

    logger.warning(
        "Original fitted normalizers unavailable; "
        "refitting from the reconstructed training subset"
    )

    datamodule = SplitDataModule(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_fraction=s.train_fraction,
        batch_size=s.batch_size,
        seed=seed,
        num_workers=0,
        split_strategy=s.split_strategy,
        shuffle_train=s.shuffle_train_batch,
        pin_memory=False,
        persistent_workers=False,
        drop_last_train=False,
        group_batches_by_month=False,
        train_subsamples=s.train_subsamples,
        val_subsamples=s.val_subsamples,
    )

    datamodule.setup("fit")

    normalize_input = Normalize(
        mean=s.normalization_input_mean,
        std=s.normalization_input_std,
    ).fit(
        datamodule.train_dataset,
        dim="x",
    )

    normalize_target = Normalize(
        mean=s.normalization_target_mean,
        std=s.normalization_target_std,
    ).fit(
        datamodule.train_dataset,
        dim="y",
    )

    return normalize_input, normalize_target

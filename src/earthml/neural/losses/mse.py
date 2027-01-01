import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from ...logging import get_logger
from ..metrics import (
    expand_mask_to,
    spatial_cvar_mse,
    spatial_patch_mse,
    spatial_tail_mean,
)

logger = get_logger(__name__)

# ==========================================================
# MaskedMSELoss
# ==========================================================

class MaskedMSELoss(nn.Module):
    """
    MSE loss that respects a boolean mask. Returns sum(sq_err) / (number_of_valid_elements).
    """
    def __init__(
        self,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()

        self.eps = float(eps)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if y_pred.shape != y_true.shape:
            raise ValueError(f"y_pred ({y_pred.shape}) and y_true ({y_true.shape}) must have the same shape")

        # Broadcast mask to y_true shape; ensure boolean on same device
        mask_b = expand_mask_to(y_true, mask).to(device=y_true.device, dtype=torch.bool)

        pred = y_pred.float().masked_fill(
            ~mask_b,
            0.0,
        )
        target = y_true.float().masked_fill(
            ~mask_b,
            0.0,
        )
        sq_err = (pred - target).square()

        # Zero invalid
        sq_err = sq_err * mask_b.to(dtype=sq_err.dtype, device=sq_err.device)

        # valid_count as float on same device/dtype as sq_err to avoid dtype/device surprises
        valid_count = mask_b.to(dtype=sq_err.dtype, device=sq_err.device).sum()
        # Sync to CPU to check if zero
        if valid_count.item() == 0:
            raise ValueError("No valid pixels in mask")

        valid_count = valid_count.clamp_min(self.eps)

        return sq_err.sum() / valid_count

# ==========================================================
# GeoMSELoss
# ==========================================================

class GeoMSELoss(nn.Module):
    """
    Spatially weighted MSE loss that ignores boolean mask.
    latitudes: 1D tensor length H (degrees)
    """
    def __init__(
        self,
        latitudes: torch.Tensor,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()

        weights = torch.cos(
            torch.deg2rad(latitudes.float())
        ).clamp_min(0.0)
        self.register_buffer("weights", weights) # 1D tensor length H

        logger.debug("GeoMSELoss eps=%s", eps)

        self.eps = float(eps)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
    ) -> torch.Tensor:
        """
        y_pred / y_true: (N,C,H,W)
        mask: ignored, kept to respect signature of custom losses
        """
        if y_pred.shape != y_true.shape:
            raise ValueError("y_pred and y_true must have the same shape")

        sq_err = (
            y_pred.float()
            - y_true.float()
        ).square()

        # Build latitude weight shape and broadcast
        lat = self.weights.to(
            dtype=sq_err.dtype,
            device=sq_err.device,
        )

        # Assume 4D (N,C,H,W)
        H = y_true.shape[2]
        if lat.numel() != H:
            raise ValueError(f"latitudes length {lat.numel()} != H {H}")
        w = lat.view(1, 1, H, 1).expand_as(y_true).to(dtype=sq_err.dtype)

        # Compute weighted mean over all pixels
        numerator = (sq_err * w).sum()

        denom = w.sum()
        if denom.item() == 0:
            raise ValueError("GeoMSELoss: zero valid weighted elements")

        denom = denom.clamp_min(self.eps)

        return numerator / denom

# ==========================================================
# GeoMaskedMSELoss
# ==========================================================

class GeoMaskedMSELoss(nn.Module):
    """
    Spatially weighted MSE loss that respects a boolean mask.
    latitudes: 1D tensor length H (degrees)
    """
    def __init__(
        self,
        latitudes: torch.Tensor,
        eps: float = 1e-12,
        persistent: bool = True,
    ) -> None:
        super().__init__()

        weights = torch.cos(
            torch.deg2rad(latitudes.float())
        ).clamp_min(0.0)

        self.register_buffer(
            "weights",
            weights,
            persistent=persistent,
        )

        self.eps = float(eps)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        y_pred / y_true: (N,C,H,W)
        mask: broadcastable to y_true (True=valid)
        """
        if y_pred.shape != y_true.shape:
            raise ValueError("y_pred and y_true must have the same shape")

        # Boolean same shape as y_true
        mask_b = expand_mask_to(y_true, mask).to(device=y_true.device, dtype=torch.bool)

        pred = y_pred.float().masked_fill(
            ~mask_b,
            0.0,
        )
        target = y_true.float().masked_fill(
            ~mask_b,
            0.0,
        )
        sq_err = (pred - target).square()

        # Build latitude weight shape and broadcast
        lat = self.weights.to(
            dtype=sq_err.dtype,
            device=sq_err.device,
        )

        # Assume 4D (N,C,H,W)
        H = y_true.shape[2]
        if lat.numel() != H:
            raise ValueError(f"latitudes length {lat.numel()} != H {H}")

        w = lat.view(1, 1, H, 1).expand_as(y_true).to(dtype=sq_err.dtype)

        # Zero-out weights at masked positions, then compute weighted mean over valid pixels
        w_masked = w * mask_b.to(dtype=w.dtype, device=w.device)

        numerator = (sq_err * w_masked).sum()

        denom = w_masked.sum()
        if denom.item() == 0:
            raise ValueError("GeoMaskedMSELoss: mask has zero valid (weighted) elements")
        denom = denom.clamp_min(self.eps)

        return numerator / denom

# ==========================================================
# GeoMaskedEnsembleMeanMSELoss
# ==========================================================

class GeoMaskedEnsembleMeanMSELoss(GeoMaskedMSELoss):
    """
    Geographically weighted MSE of the ensemble mean.

    Realizations are packed into an existing tensor dimension,
    with realization as the fastest sub-index.

    Supported layouts:

        Batch-packed:
            (B * R, C, H, W)
            packed_dim=0

        Channel-packed:
            (B, C * R, H, W)
            packed_dim=1

    Prediction errors are averaged across realizations before
    computing squared errors.

    Supports both common and realization-specific targets,
    provided target normalization uses a common scale across
    realizations.

    The validity mask must be identical across realizations.
    """

    def __init__(
        self,
        num_realizations: int,
        latitudes: torch.Tensor,
        packed_dim: int = 0,
        eps: float = 1e-12,
        persistent: bool = True,
    ) -> None:
        super().__init__(
            latitudes=latitudes,
            eps=eps,
            persistent=persistent,
        )

        if num_realizations < 2:
            raise ValueError("'num_realizations' must be >= 2")

        if eps <= 0:
            raise ValueError("'eps' must be positive")

        self.num_realizations = int(num_realizations)
        self.packed_dim = int(packed_dim)

    # ----------------------------------------------------------
    # Loss
    # ----------------------------------------------------------

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Prediction shape {y_pred.shape} does not match target shape {y_true.shape}")

        if y_pred.ndim != 4:
            raise ValueError("GeoMaskedEnsembleMeanMSELoss requires 4D tensors")

        pdim = self.packed_dim

        if pdim < 0:
            pdim += y_pred.ndim

        if pdim not in (0, 1):
            raise ValueError(f"Unsupported 'packed_dim'={self.packed_dim}")

        realizations = self.num_realizations
        size = y_pred.shape[pdim]

        if size % realizations != 0:
            raise ValueError(f"Packed dimension size {size} is not divisible by {realizations}")

        rdim = pdim + 1

        # ------------------------------------------------------
        # Ensemble representation
        # ------------------------------------------------------

        mask = expand_mask_to(
            y_true,
            mask,
        )

        errors = (
            y_pred.float().masked_fill(~mask, 0.0)
            - y_true.float().masked_fill(~mask, 0.0)
        )

        shape = (
            size // realizations,
            realizations,
        )

        errors = errors.unflatten(
            pdim,
            shape,
        )

        valid = mask.unflatten(
            pdim,
            shape,
        )

        # ------------------------------------------------------
        # Common validity mask
        # ------------------------------------------------------

        valid_base = valid.select(rdim, 0)

        if not torch.equal(
            valid,
            valid_base.unsqueeze(rdim).expand_as(valid),
        ):
            raise ValueError("Ensemble-mean MSE requires identical validity masks across realizations")

        # ------------------------------------------------------
        # Ensemble-mean error
        # ------------------------------------------------------

        mean_error = errors.mean(dim=rdim)

        return super().forward(
            mean_error,
            torch.zeros_like(mean_error),
            mask=valid_base,
        )

# ==========================================================
# GeoMaskedHuberLoss
# ==========================================================

class GeoMaskedHuberLoss(nn.Module):
    """
    Latitude-weighted Huber loss with validity masking.

    Delta is expressed in normalized target units.
    """

    def __init__(
        self,
        latitudes: torch.Tensor,
        delta: float = 1.0,
        eps: float = 1e-12,
        persistent: bool = True,
    ) -> None:
        super().__init__()

        if not math.isfinite(delta) or delta <= 0.0:
            raise ValueError("delta must be finite and positive")

        weights = torch.cos(
            torch.deg2rad(latitudes)
        ).clamp_min(0.0)

        self.register_buffer(
            "weights",
            weights,
            persistent=persistent,
        )

        self.delta = float(delta)
        self.eps = float(eps)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if y_pred.shape != y_true.shape:
            raise ValueError("y_pred and y_true must have the same shape")

        if y_true.ndim != 4:
            raise ValueError("Expected tensors with shape (N, C, H, W)")

        mask_b = expand_mask_to(
            y_true,
            mask,
        ).to(
            device=y_true.device,
            dtype=torch.bool,
        )

        # Mask invalid values before computing the error
        pred = y_pred.masked_fill(~mask_b, 0.0).float()
        target = y_true.masked_fill(~mask_b, 0.0).float()

        error = F.huber_loss(
            pred,
            target,
            reduction="none",
            delta=self.delta,
        )

        # Latitude weights
        height = y_true.shape[2]

        if self.weights.numel() != height:
            raise ValueError(
                f"Latitude weights length "
                f"{self.weights.numel()} != {height}"
            )

        weights = self.weights.to(
            device=error.device,
            dtype=error.dtype,
        ).view(1, 1, height, 1)

        weights = weights * mask_b.to(
            dtype=error.dtype,
        )

        denominator = weights.sum()

        if denominator.item() <= 0.0:
            raise ValueError("GeoMaskedHuberLoss: no valid weighted elements")

        return (
            error * weights
        ).sum() / denominator.clamp_min(self.eps)

# ==========================================================
# GeoMaskedMSEMultiScaleLoss
# ==========================================================

class GeoMaskedMSEMultiScaleLoss(nn.Module):
    """
    Latitude-weighted masked pixel MSE plus multiscale bias penalties.

    The loss contains:

        pixel_loss
        + lambda_multiscale * sample_multiscale_loss
        + lambda_batch_mean * batch_mean_multiscale_loss

    sample_multiscale_loss:
        Penalizes spatially pooled signed errors independently for every sample.

    batch_mean_multiscale_loss:
        Groups samples by month, computes their mean signed error, and penalizes
        coherent spatial bias patterns at several spatial scales.

    Args:
        latitudes:
            Latitude coordinate with shape (H,).

        pool_kernel_sizes:
            Spatial pooling window sizes. For example, (5, 11, 21) penalizes
            increasingly broad error structures.

        scale_weights:
            Optional weight for each pooling scale. If omitted, all scales
            receive equal weight.

        lambda_multiscale:
            Weight applied to the per-sample multiscale loss.

        lambda_batch_mean:
            Weight applied to the month-grouped batch-mean multiscale loss.

        pool_stride:
            Pooling stride. If None, each scale uses stride equal to its
            kernel size. A smaller fixed stride gives overlapping windows.

        eps:
            Numerical stability constant.
    """
    def __init__(
        self,
        latitudes: torch.Tensor,
        pool_kernel_sizes: tuple[int, ...] = (5, 11, 21),
        scale_weights: tuple[float, ...] | None = None,
        lambda_multiscale: float = 0.1,
        lambda_batch_mean: float = 0.1,
        pool_stride: int | None = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if not pool_kernel_sizes:
            raise ValueError("pool_kernel_sizes must contain at least one scale")

        if any(kernel_size < 1 for kernel_size in pool_kernel_sizes):
            raise ValueError("All pool kernel sizes must be positive")

        if pool_stride is not None:
            if pool_stride < 1:
                raise ValueError("pool_stride must be positive or None")
            if pool_stride > min(pool_kernel_sizes):
                raise ValueError("pool_stride cannot exceed the smallest pooling kernel size")

        for name, value in (
            ("lambda_multiscale", lambda_multiscale),
            ("lambda_batch_mean", lambda_batch_mean),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

        if scale_weights is None:
            scale_weights = tuple(
                1.0 for _ in pool_kernel_sizes
            )

        if len(scale_weights) != len(pool_kernel_sizes):
            raise ValueError("scale_weights and pool_kernel_sizes must have the same length")

        if any(
            not math.isfinite(weight) or weight < 0.0
            for weight in scale_weights
        ):
            raise ValueError("scale_weights must be finite and non-negative")

        weight_sum = sum(scale_weights)

        if weight_sum <= 0:
            raise ValueError("At least one scale weight must be positive")

        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and positive")

        self.pool_kernel_sizes = tuple(
            int(size) for size in pool_kernel_sizes
        )
        self.pool_stride = pool_stride
        self.lambda_multiscale = float(lambda_multiscale)
        self.lambda_batch_mean = float(lambda_batch_mean)
        self.eps = float(eps)

        latitudes = torch.as_tensor(
            latitudes,
            dtype=torch.float32,
        )

        self.register_buffer(
            "latitude_weights",
            torch.cos(
                torch.deg2rad(latitudes)
            ).clamp_min(0.0),
        )

        normalized_scale_weights = torch.tensor(
            scale_weights,
            dtype=torch.float32,
        )
        normalized_scale_weights /= normalized_scale_weights.sum()

        self.register_buffer(
            "scale_weights",
            normalized_scale_weights,
        )

        self.pixel_loss = GeoMaskedMSELoss(
            latitudes=latitudes,
            eps=eps,
        )

        self.loss_components: dict[str, torch.Tensor] | None = None

    def _stride_for_scale(
        self,
        kernel_size: int,
    ) -> int:
        if self.pool_stride is None:
            return kernel_size

        return self.pool_stride

    def _single_scale_loss(
        self,
        error: torch.Tensor,
        mask: torch.Tensor,
        *,
        kernel_size: int,
    ) -> torch.Tensor:
        """
        Penalize geographically weighted pooled signed errors.

        Each pooling window contributes proportionally to its
        total valid geographical area.
        """

        error = error.float()

        mask = expand_mask_to(
            error,
            mask,
        ).to(
            device=error.device,
            dtype=torch.bool,
        )

        _, _, height, _ = error.shape

        if self.latitude_weights.numel() != height:
            raise ValueError(
                f"Latitude count {self.latitude_weights.numel()} "
                f"does not match tensor height {height}"
            )

        lat_weights = self.latitude_weights.to(
            device=error.device,
            dtype=error.dtype,
        ).view(1, 1, height, 1)

        # Valid geographical weights
        weights = (
            lat_weights
            * mask.to(dtype=error.dtype)
        )

        # Remove invalid values before multiplication
        error = error.masked_fill(
            ~mask,
            0.0,
        )

        stride = self._stride_for_scale(
            kernel_size,
        )

        pool_kwargs = dict(
            kernel_size=kernel_size,
            stride=stride,
            ceil_mode=True,
            count_include_pad=False,
            divisor_override=1,
        )

        # Geographically weighted error sum in each window
        pooled_error_sum = F.avg_pool2d(
            error * weights,
            **pool_kwargs,
        )

        # Total valid geographical weight in each window
        pooled_weights = F.avg_pool2d(
            weights,
            **pool_kwargs,
        )

        pooled_error = (
            pooled_error_sum
            / pooled_weights.clamp_min(self.eps)
        )

        numerator = (
            pooled_error.square()
            * pooled_weights
        ).sum()

        denominator = (
            pooled_weights.sum()
            .clamp_min(self.eps)
        )

        return numerator / denominator

    def _multiscale_loss(
        self,
        error: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Compute weighted loss over all configured pooling scales.
        """
        scale_losses = [
            self._single_scale_loss(
                error,
                mask,
                kernel_size=kernel_size,
            )
            for kernel_size in self.pool_kernel_sizes
        ]

        stacked_losses = torch.stack(scale_losses)

        scale_weights = self.scale_weights.to(
            device=stacked_losses.device,
            dtype=stacked_losses.dtype,
        )

        total = (stacked_losses * scale_weights).sum()

        return total, scale_losses

    def _batch_mean_error(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the masked mean signed error across samples.
        """

        error = (
            y_pred.float()
            - y_true.float()
        )

        mask = expand_mask_to(
            error,
            mask,
        ).to(
            device=error.device,
            dtype=torch.bool,
        )

        error = error.masked_fill(
            ~mask,
            0.0,
        )

        valid_count = mask.sum(
            dim=0,
            keepdim=True,
        )

        mean_error = error.sum(
            dim=0,
            keepdim=True,
        ) / valid_count.clamp_min(1)

        mean_mask = valid_count > 0

        return mean_error, mean_mask

    def _month_grouped_batch_mean_loss(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor,
        months: torch.Tensor,
    ) -> torch.Tensor:
        """
        Penalize multiscale patterns in the mean error of each month group.
        """
        month_losses: list[torch.Tensor] = []

        for month in months.unique():
            selected = months == month

            if selected.sum().item() < 2:
                continue

            mean_error, mean_mask = self._batch_mean_error(
                y_pred=y_pred[selected],
                y_true=y_true[selected],
                mask=mask[selected],
            )

            month_loss, _ = self._multiscale_loss(
                mean_error,
                mean_mask,
            )

            month_losses.append(month_loss)

        if not month_losses:
            return y_pred.sum() * 0.0

        return torch.stack(month_losses).mean()

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
        months: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if y_pred.shape != y_true.shape:
            raise ValueError(
                "y_pred and y_true must have the same shape"
            )

        if y_pred.ndim != 4:
            raise ValueError(
                "Expected tensors with shape (N, C, H, W)"
            )

        mask_b = expand_mask_to(
            y_true,
            mask,
        ).to(
            device=y_true.device,
            dtype=torch.bool,
        )

        y_pred = y_pred.float().masked_fill(~mask_b, 0.0)
        y_true = y_true.float().masked_fill(~mask_b, 0.0)

        # ----------------------------------------------------------
        # Pixel loss
        # ----------------------------------------------------------

        pixel_loss = self.pixel_loss(
            y_pred,
            y_true,
            mask=mask_b,
        )

        zero = pixel_loss.new_zeros(())

        # ----------------------------------------------------------
        # Sample multiscale loss
        # ----------------------------------------------------------

        multiscale_loss = zero
        sample_scale_losses = []

        if self.lambda_multiscale > 0.0:
            error = y_pred - y_true

            multiscale_loss, sample_scale_losses = (
                self._multiscale_loss(
                    error,
                    mask_b,
                )
            )

        # ----------------------------------------------------------
        # Batch-mean multiscale loss
        # ----------------------------------------------------------

        batch_mean_loss = zero

        if self.lambda_batch_mean > 0.0:
            if months is None:
                raise ValueError(
                    "months are required when "
                    "lambda_batch_mean is positive"
                )

            months = months.to(
                device=y_pred.device,
                dtype=torch.long,
            )

            if months.ndim != 1:
                raise ValueError(
                    "months must be a 1D tensor"
                )

            if months.shape[0] != y_pred.shape[0]:
                raise ValueError(
                    "months length must match batch size"
                )

            batch_mean_loss = (
                self._month_grouped_batch_mean_loss(
                    y_pred=y_pred,
                    y_true=y_true,
                    mask=mask_b,
                    months=months,
                )
            )

        # ----------------------------------------------------------
        # Total loss
        # ----------------------------------------------------------

        weighted_multiscale_loss = (
            self.lambda_multiscale * multiscale_loss
        )

        weighted_batch_mean_loss = (
            self.lambda_batch_mean * batch_mean_loss
        )

        total_loss = (
            pixel_loss
            + weighted_multiscale_loss
            + weighted_batch_mean_loss
        )

        # ----------------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------------

        components = {
            "pixel_loss": pixel_loss.detach(),
            "multiscale_loss": multiscale_loss.detach(),
            "batch_mean_loss": batch_mean_loss.detach(),
            "weighted_multiscale_loss": (
                weighted_multiscale_loss.detach()
            ),
            "weighted_batch_mean_loss": (
                weighted_batch_mean_loss.detach()
            ),
        }

        for kernel_size, scale_loss in zip(
            self.pool_kernel_sizes,
            sample_scale_losses,
            strict=False,
        ):
            components[
                f"scale_{kernel_size}_loss"
            ] = scale_loss.detach()

        self.loss_components = components

        return total_loss

# ==========================================================
# SpatialCVaRMSELoss
# ==========================================================

class SpatialCVaRMSELoss(nn.Module):
    """
    Latitude-weighted global MSE plus a spatial CVaR penalty.

    Loss:

        global_geo_mse + lambda_cvar * spatial_cvar_mse

    patch_reduction:
        batch:
            Select the worst geographical patches after
            averaging over samples.

        sample:
            Select the worst patches independently for
            each sample.

        joint:
            Select the worst sample-patch combinations
            across the entire batch.

    min_valid_fraction:
        Minimum valid fraction of the nominal patch area.
    """

    def __init__(
        self,
        latitudes: torch.Tensor,
        patch_size: int = 10,
        cvar_fraction: float = 0.2,
        lambda_cvar: float = 0.5,
        patch_reduction: Literal["batch", "sample", "joint"] = "batch",
        min_valid_fraction: float = 0.25,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if patch_size < 1:
            raise ValueError("patch_size must be positive")

        if not 0.0 < cvar_fraction <= 1.0:
            raise ValueError("cvar_fraction must be in (0, 1]")

        if not math.isfinite(lambda_cvar) or lambda_cvar < 0.0:
            raise ValueError("lambda_cvar must be finite and non-negative")

        if patch_reduction not in {"batch", "sample", "joint"}:
            raise ValueError(f"Unsupported patch_reduction={patch_reduction!r}")

        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be in [0, 1]")

        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and positive")

        self.patch_size = int(patch_size)
        self.cvar_fraction = float(cvar_fraction)
        self.lambda_cvar = float(lambda_cvar)
        self.patch_reduction = patch_reduction
        self.min_valid_fraction = float(min_valid_fraction)
        self.eps = float(eps)

        latitudes = torch.as_tensor(
            latitudes,
            dtype=torch.float32,
        )

        self.register_buffer(
            "latitudes",
            latitudes,
            persistent=False,
        )

        self.global_loss = GeoMaskedMSELoss(
            latitudes=latitudes,
            eps=eps,
            persistent=False,
        )

        self.loss_components: dict[str, torch.Tensor] | None = None

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if y_pred.shape != y_true.shape:
            raise ValueError("y_pred and y_true must have the same shape")

        if y_pred.ndim != 4:
            raise ValueError("Expected tensors with shape (N, C, H, W)")

        mask_b = expand_mask_to(
            y_true,
            mask,
        ).to(
            device=y_true.device,
            dtype=torch.bool,
        )

        y_pred = y_pred.float().masked_fill(~mask_b, 0.0)
        y_true = y_true.float().masked_fill(~mask_b, 0.0)

        # ----------------------------------------------------------
        # Global geographical MSE
        # ----------------------------------------------------------

        global_loss = self.global_loss(
            y_pred,
            y_true,
            mask=mask_b,
        )

        # ----------------------------------------------------------
        # Spatial CVaR penalty
        # ----------------------------------------------------------

        cvar_loss = global_loss.new_zeros(())

        if self.lambda_cvar > 0.0:

            cvar_loss, _, _, _ = spatial_cvar_mse(
                y_pred,
                y_true,
                mask_b,
                patch_size=self.patch_size,
                cvar_fraction=self.cvar_fraction,
                eps=self.eps,
                latitudes=self.latitudes,
                patch_reduction=self.patch_reduction,
                min_valid_fraction=self.min_valid_fraction,
            )

        weighted_cvar_loss = (
            self.lambda_cvar * cvar_loss
        )

        # ----------------------------------------------------------
        # Total loss
        # ----------------------------------------------------------

        total_loss = (
            global_loss
            + weighted_cvar_loss
        )

        self.loss_components = {
            "global_loss": global_loss.detach(),
            "cvar_loss": cvar_loss.detach(),
            "weighted_cvar_loss": (
                weighted_cvar_loss.detach()
            ),
        }

        return total_loss

# ==========================================================
# SpatialDegradationMSELoss
# ==========================================================

class SpatialDegradationMSELoss(nn.Module):
    """
    Latitude-weighted global MSE plus a penalty on the worst
    relative spatial degradations with respect to a baseline.

    Loss:

        global_geo_mse
        + lambda_degradation * degradation_loss

    Relative degradation:

        (model_patch_mse - baseline_patch_mse)
        / baseline_scale

    Only positive degradation within the selected tail
    contributes to the penalty.

    When baseline_pred is omitted, a zero-output baseline
    is used.

    For residual targets, this represents the original
    dynamical forecast.

    For anomaly-residual targets, this represents the
    climatologically corrected forecast.

    Both interpretations require physical zero to map to
    zero in normalized target space.

    patch_reduction:
        batch:
            Select worst geographical patches after
            averaging over samples.

        sample:
            Select worst patches independently for each
            sample.

        joint:
            Select worst sample-patch combinations across
            the entire batch.

    min_valid_fraction:
        Minimum valid fraction of the nominal patch area.

    relative_floor_fraction:
        Minimum relative degradation denominator, expressed
        as a fraction of the mean valid baseline patch MSE.
    """

    def __init__(
        self,
        latitudes: torch.Tensor,
        patch_size: int = 10,
        lambda_degradation: float = 0.5,
        degradation_fraction: float = 0.2,
        relative_floor_fraction: float = 0.05,
        patch_reduction: Literal["batch", "sample", "joint"] = "batch",
        min_valid_fraction: float = 0.25,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if patch_size < 1:
            raise ValueError("patch_size must be positive")

        if (
            not math.isfinite(lambda_degradation)
            or lambda_degradation < 0.0
        ):
            raise ValueError("lambda_degradation must be finite and non-negative")

        if not 0.0 < degradation_fraction <= 1.0:
            raise ValueError("degradation_fraction must be in (0, 1]")

        if (
            not math.isfinite(relative_floor_fraction)
            or relative_floor_fraction < 0.0
        ):
            raise ValueError("relative_floor_fraction must be finite and non-negative")

        if patch_reduction not in {"batch", "sample", "joint"}:
            raise ValueError(f"Unsupported patch_reduction={patch_reduction!r}")

        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be in [0, 1]")

        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and positive")

        self.patch_size = int(patch_size)
        self.lambda_degradation = float(lambda_degradation)
        self.degradation_fraction = float(degradation_fraction)
        self.relative_floor_fraction = float(relative_floor_fraction)
        self.patch_reduction = patch_reduction
        self.min_valid_fraction = float(min_valid_fraction)
        self.eps = float(eps)

        latitudes = torch.as_tensor(
            latitudes,
            dtype=torch.float32,
        )

        self.register_buffer(
            "latitudes",
            latitudes,
            persistent=False,
        )

        self.global_loss = GeoMaskedMSELoss(
            latitudes=latitudes,
            eps=eps,
        )

        self.loss_components: dict[str, torch.Tensor] | None = None

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
        baseline_pred: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if y_pred.shape != y_true.shape:
            raise ValueError("y_pred and y_true must have the same shape")

        if y_pred.ndim != 4:
            raise ValueError("Expected tensors with shape (N, C, H, W)")

        mask_b = expand_mask_to(
            y_true,
            mask,
        ).to(
            device=y_true.device,
            dtype=torch.bool,
        )

        y_pred = y_pred.float().masked_fill(~mask_b, 0.0)
        y_true = y_true.float().masked_fill(~mask_b, 0.0)

        # ----------------------------------------------------------
        # Global geographical MSE
        # ----------------------------------------------------------

        global_loss = self.global_loss(
            y_pred,
            y_true,
            mask=mask_b,
        )

        zero = global_loss.new_zeros(())

        # ----------------------------------------------------------
        # Skip inactive degradation penalty
        # ----------------------------------------------------------

        if self.lambda_degradation == 0.0:

            self.loss_components = {
                "global_loss": global_loss.detach(),
                "degradation_loss": zero,
                "weighted_degradation_loss": zero,
                "loss_ratio": zero,
            }

            return global_loss

        # ----------------------------------------------------------
        # Baseline prediction
        # ----------------------------------------------------------

        if baseline_pred is None:
            baseline_pred = torch.zeros_like(y_true)

        else:
            baseline_pred = baseline_pred.detach().to(
                device=y_true.device,
                dtype=y_true.dtype,
            )

            try:
                baseline_pred = torch.broadcast_to(
                    baseline_pred,
                    y_true.shape,
                )

            except RuntimeError as exc:
                raise ValueError("baseline_pred must be broadcastable to y_true") from exc

        # The baseline may not be valid everywhere.
        # Restrict only the patch comparison to common coverage.

        patch_mask = (
            mask_b
            & torch.isfinite(y_true)
            & torch.isfinite(baseline_pred)
        )

        baseline_pred = baseline_pred.masked_fill(
            ~patch_mask,
            0.0,
        )

        # ----------------------------------------------------------
        # Spatial patch MSE
        # ----------------------------------------------------------

        patch_kwargs = dict(
            patch_size=self.patch_size,
            eps=self.eps,
            latitudes=self.latitudes,
            patch_reduction=self.patch_reduction,
            min_valid_fraction=self.min_valid_fraction,
        )

        model_patch_mse, model_valid = spatial_patch_mse(
            y_pred - y_true,
            patch_mask,
            **patch_kwargs,
        )

        baseline_patch_mse, baseline_valid = spatial_patch_mse(
            baseline_pred - y_true,
            patch_mask,
            **patch_kwargs,
        )

        valid_patches = model_valid & baseline_valid

        if not torch.any(valid_patches):
            raise ValueError("SpatialDegradationMSELoss found no valid patches")

        valid_model_mse = model_patch_mse[
            valid_patches
        ]

        valid_baseline_mse = baseline_patch_mse[
            valid_patches
        ]

        # ----------------------------------------------------------
        # Relative degradation
        # ----------------------------------------------------------

        mean_baseline_patch_mse = (
            valid_baseline_mse.mean()
        )

        baseline_floor = (
            self.relative_floor_fraction
            * mean_baseline_patch_mse
        ).clamp_min(self.eps)

        baseline_scale = baseline_patch_mse.clamp_min(
            baseline_floor
        )

        relative_degradation = (
            model_patch_mse - baseline_patch_mse
        ) / baseline_scale

        # ----------------------------------------------------------
        # Worst relative degradation
        # ----------------------------------------------------------

        degradation_loss, _, _ = spatial_tail_mean(
            relative_degradation,
            valid_patches,
            fraction=self.degradation_fraction,
            patch_reduction=self.patch_reduction,
            positive_only=True,
        )

        weighted_degradation_loss = (
            self.lambda_degradation * degradation_loss
        )

        # ----------------------------------------------------------
        # Total loss
        # ----------------------------------------------------------

        total_loss = (
            global_loss
            + weighted_degradation_loss
        )

        # ----------------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------------

        degraded_patches = (
            (relative_degradation > 0.0)
            & valid_patches
        )

        degraded_patch_fraction = (
            degraded_patches.sum()
            / valid_patches.sum().clamp_min(1)
        )

        self.loss_components = {
            "global_loss": global_loss.detach(),
            "degradation_loss": degradation_loss.detach(),
            "weighted_degradation_loss": (
                weighted_degradation_loss.detach()
            ),
            "loss_ratio": (
                weighted_degradation_loss.detach()
                / global_loss.detach().clamp_min(self.eps)
            ),
            "degraded_patch_fraction": (
                degraded_patch_fraction.detach()
            ),
            "mean_model_patch_mse": (
                valid_model_mse.mean().detach()
            ),
            "mean_baseline_patch_mse": (
                mean_baseline_patch_mse.detach()
            ),
            "baseline_floor": baseline_floor.detach(),
        }

        return total_loss

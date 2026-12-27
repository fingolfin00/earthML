import math

import torch
import torch.nn.functional as F
from torch import nn

from ...logging import get_logger
from ..metrics import (
    expand_mask_to,
    spatial_cvar_mse,
    spatial_patch_mse,
)

logger = get_logger(__name__)

# ==========================================================
# MaskedMSELoss
# ==========================================================

class MaskedMSELoss(nn.Module):
    """
    MSE loss that respects a boolean mask. Returns sum(sq_err) / (number_of_valid_elements).
    """
    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = float(eps)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor | None = None):
        if y_pred.shape != y_true.shape:
            raise ValueError(f"y_pred ({y_pred.shape}) and y_true ({y_true.shape}) must have the same shape")

        # Broadcast mask to y_true shape; ensure boolean on same device
        mask_b = expand_mask_to(y_true, mask).to(device=y_true.device, dtype=torch.bool)

        sq_err = (y_pred - y_true) ** 2
        sq_err = sq_err * mask_b.to(dtype=sq_err.dtype, device=sq_err.device)  # zero invalid

        # valid_count as float on same device/dtype as sq_err to avoid dtype/device surprises
        valid_count = mask_b.to(dtype=sq_err.dtype, device=sq_err.device).sum()
        if valid_count.item() == 0: # sync to CPU to check if zero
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
    def __init__(self, latitudes: torch.Tensor, eps: float = 1e-12):
        super().__init__()
        weights = torch.cos(torch.deg2rad(latitudes))
        self.register_buffer("weights", weights)  # 1D tensor length H
        logger.debug("GeoMSELoss eps=%s", eps)
        self.eps = float(eps)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        """
        y_pred / y_true: (N,C,H,W)
        mask: ignored, kept to respect signature of custom losses
        """
        if y_pred.shape != y_true.shape:
            raise ValueError("y_pred and y_true must have the same shape")

        sq_err = (y_pred - y_true) ** 2

        # build latitude weight shape and broadcast
        lat = self.weights.to(dtype=y_true.dtype, device=y_true.device)
        # assume 4D (N,C,H,W)
        H = y_true.shape[2]
        if lat.numel() != H:
            raise ValueError(f"latitudes length {lat.numel()} != H {H}")
        w = lat.view(1, 1, H, 1).expand_as(y_true).to(dtype=sq_err.dtype)

        # compute weighted mean over all pixels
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
    ):
        super().__init__()

        weights = torch.cos(
            torch.deg2rad(latitudes)
        )

        self.register_buffer(
            "weights",
            weights,
            persistent=persistent,
        )

        self.eps = float(eps)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor | None = None):
        """
        y_pred / y_true: (N,C,H,W)
        mask: broadcastable to y_true (True=valid)
        """
        if y_pred.shape != y_true.shape:
            raise ValueError("y_pred and y_true must have the same shape")

        mask_b = expand_mask_to(y_true, mask).to(device=y_true.device, dtype=torch.bool)  # boolean same shape as y_true
        sq_err = (y_pred - y_true) ** 2
        # sq_err = sq_err * mask_b.to(dtype=sq_err.dtype, device=sq_err.device)  # redundant

        # build latitude weight shape and broadcast
        lat = self.weights.to(dtype=y_true.dtype, device=y_true.device)
        # assume 4D (N,C,H,W)
        H = y_true.shape[2]
        if lat.numel() != H:
            raise ValueError(f"latitudes length {lat.numel()} != H {H}")
        w = lat.view(1, 1, H, 1).expand_as(y_true).to(dtype=sq_err.dtype)

        # zero-out weights at masked positions, then compute weighted mean over valid pixels
        w_masked = w * mask_b.to(dtype=w.dtype, device=w.device)
        numerator = (sq_err * w_masked).sum()
        denom = w_masked.sum()
        if denom.item() == 0:
            raise ValueError("GeoMaskedMSELoss: mask has zero valid (weighted) elements")
        denom = denom.clamp_min(self.eps)

        return numerator / denom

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
# GaussianNLLFromLogits
# ==========================================================

class GaussianNLLFromLogits(nn.Module):
    """
    Computes Gaussian NLL from logits (mu, raw_var) with optional mask:
      - if pred is (mu, var) pair, var must be positive already
      - if pred is tensor with 2*C channels, split into mu and raw_var -> var = softplus(raw_var)+eps
    Masking: compute elementwise NLL, zero invalid positions, then average over valid pixels.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred, target: torch.Tensor, mask: torch.Tensor | None = None):
        if isinstance(pred, (tuple, list)):
            mu, var = pred
        else:
            mu, raw_var = torch.chunk(pred, 2, dim=1)
            var = F.softplus(raw_var) + self.eps

        if mu.shape != target.shape:
            raise ValueError("mu and target must have same shape")

        mask_b = expand_mask_to(target, mask).to(device=target.device, dtype=torch.bool)
        # Gaussian NLL per element (no reduction):
        # 0.5 * (log(2*pi*var) + (target-mu)^2 / var)
        var = var.clamp_min(self.eps)
        diff2 = (target - mu) ** 2
        nll_elem = 0.5 * (torch.log(2.0 * math.pi * var) + diff2 / var)
        nll_elem = nll_elem * mask_b.to(dtype=nll_elem.dtype, device=nll_elem.device)
        valid_count = mask_b.to(dtype=nll_elem.dtype, device=nll_elem.device).sum()
        if valid_count.item() == 0:
            raise ValueError("GaussianNLLFromLogits: mask has zero valid elements")
        valid_count = valid_count.clamp_min(self.eps)
        return nll_elem.sum() / valid_count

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

        if pool_stride is not None and pool_stride < 1:
            raise ValueError("pool_stride must be positive or None")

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

        if any(weight < 0 for weight in scale_weights):
            raise ValueError("scale_weights must be non-negative")

        weight_sum = sum(scale_weights)

        if weight_sum <= 0:
            raise ValueError("At least one scale weight must be positive")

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

    def _masked_pool(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        *,
        kernel_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute mask-aware spatial mean pooling.

        Returns:
            pooled_x:
                Mean value over valid cells in each window.

            pooled_valid_fraction:
                Fraction of valid cells in each window.
        """
        mask_f = mask.to(
            device=x.device,
            dtype=x.dtype,
        )

        stride = self._stride_for_scale(kernel_size)

        pooled_sum = F.avg_pool2d(
            x * mask_f,
            kernel_size=kernel_size,
            stride=stride,
            ceil_mode=True,
            count_include_pad=False,
        )

        pooled_valid_fraction = F.avg_pool2d(
            mask_f,
            kernel_size=kernel_size,
            stride=stride,
            ceil_mode=True,
            count_include_pad=False,
        )

        pooled_x = (
            pooled_sum
            / pooled_valid_fraction.clamp_min(self.eps)
        )

        return pooled_x, pooled_valid_fraction

    def _pool_geo_weights(
        self,
        *,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
        kernel_size: int,
    ) -> torch.Tensor:
        """
        Pool latitude-area weights using the same geometry as the error.
        """
        lat_weights = self.latitude_weights.to(
            device=device,
            dtype=dtype,
        )

        if lat_weights.numel() != height:
            raise ValueError(
                f"Latitude count {lat_weights.numel()} "
                f"does not match tensor height {height}"
            )

        geo_weights = lat_weights.view(
            1,
            1,
            height,
            1,
        ).expand(
            1,
            1,
            height,
            width,
        )

        stride = self._stride_for_scale(kernel_size)

        return F.avg_pool2d(
            geo_weights,
            kernel_size=kernel_size,
            stride=stride,
            ceil_mode=True,
            count_include_pad=False,
        )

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

    The spatial field is divided into non-overlapping patches.
    MSE is computed independently for each patch, and the mean
    of the worst fraction of patch losses is added to the global loss.

    This reduces compensation between well-performing and poorly-performing
    geographical regions.

    Loss:

        global_geo_mse + lambda_cvar * spatial_cvar_mse

    Args:
        latitudes:
            Latitude coordinate with shape (H,).

        patch_size:
            Spatial patch size in grid cells.

        cvar_fraction:
            Fraction of worst patches included in the CVaR term.
            For example, 0.2 means the worst 20% of patches.

        lambda_cvar:
            Weight applied to the spatial CVaR term.

        eps:
            Numerical stability constant.
    """
    def __init__(
        self,
        latitudes: torch.Tensor,
        patch_size: int = 10,
        cvar_fraction: float = 0.2,
        lambda_cvar: float = 0.5,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if patch_size < 1:
            raise ValueError("patch_size must be positive")

        if not 0.0 < cvar_fraction <= 1.0:
            raise ValueError(
                "cvar_fraction must be in (0, 1]"
            )

        self.patch_size = int(patch_size)
        self.cvar_fraction = float(cvar_fraction)
        self.lambda_cvar = float(lambda_cvar)
        self.eps = float(eps)

        self.global_loss = GeoMaskedMSELoss(
            latitudes=latitudes,
            eps=eps,
            persistent=False,
        )

        self.loss_components = None

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask_b = expand_mask_to(
            y_true,
            mask,
        ).to(
            device=y_true.device,
            dtype=torch.bool,
        )

        global_loss = self.global_loss(
            y_pred,
            y_true,
            mask=mask_b,
        )

        cvar_loss, _, _, _ = spatial_cvar_mse(
            y_pred,
            y_true,
            mask_b,
            patch_size=self.patch_size,
            cvar_fraction=self.cvar_fraction,
            eps=self.eps,
        )

        weighted_cvar_loss = (
            self.lambda_cvar * cvar_loss
        )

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
    relative spatial degradations with respect to a configurable baseline prediction.

    When baseline_pred is omitted, a zero-output baseline is used.
    For an anomaly-residual target, this represents the deterministic
    climatological correction. For a full residual target, it represents
    the original raw forecast, provided physical zero maps to zero in the
    normalized target space.

    The spatial field is divided into non-overlapping patches.

    This loss assumes that predicting zero corresponds to applying
    no correction to the baseline forecast. It is therefore intended
    for residual correction targets.

    For each geographical patch:

        relative_degradation =
            (model_patch_mse - baseline_patch_mse)
            / baseline_scale

    The worst fraction of patches according to relative degradation
    is selected, and only positive degradation within that tail is penalized.

    Baseline_pred must represent the baseline prediction in exactly
    the same target space as y_pred and y_true.

    Examples in physical target space:

        residual target:
            raw-forecast baseline_pred = 0

        anomaly-residual target:
            climatology baseline_pred = 0
            raw-forecast baseline_pred = -residual_climatology

    If the target is normalized, baseline_pred must be normalized
    using the same target normalizer.

    Final loss:

        global_geo_mse
            + lambda_degradation
            * worst_relative_degradation_loss

    Args:
        latitudes:
            Latitude coordinate with shape (H,).

        patch_size:
            Spatial patch size in grid cells.

        lambda_degradation:
            Weight applied to the relative degradation penalty.

        degradation_fraction:
            Fraction of spatial patches included in the worst-degradation tail.
            For example, 0.2 means the worst 20% of patches.

        relative_floor_fraction:
            Minimum denominator used for relative degradation,
            expressed as a fraction of mean baseline patch MSE.

        eps:
            Numerical stability constant.
    """

    def __init__(
        self,
        latitudes: torch.Tensor,
        patch_size: int = 10,
        lambda_degradation: float = 0.5,
        degradation_fraction: float = 0.2,
        relative_floor_fraction: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if patch_size < 1:
            raise ValueError(
                "patch_size must be positive"
            )

        if lambda_degradation < 0:
            raise ValueError(
                "lambda_degradation must be non-negative"
            )

        if not 0.0 < degradation_fraction <= 1.0:
            raise ValueError(
                "degradation_fraction must be in (0, 1]"
            )

        if relative_floor_fraction < 0:
            raise ValueError(
                "relative_floor_fraction must be non-negative"
            )

        self.patch_size = int(patch_size)
        self.lambda_degradation = float(
            lambda_degradation
        )
        self.degradation_fraction = float(
            degradation_fraction
        )
        self.relative_floor_fraction = float(
            relative_floor_fraction
        )
        self.eps = float(eps)

        self.global_loss = GeoMaskedMSELoss(
            latitudes=latitudes,
            eps=eps,
        )

        self.loss_components: (
            dict[str, torch.Tensor] | None
        ) = None

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
        baseline_pred: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if y_pred.shape != y_true.shape:
            raise ValueError(
                "Prediction/target shape mismatch: "
                f"{y_pred.shape} != {y_true.shape}"
            )

        if y_pred.ndim != 4:
            raise ValueError(
                "Expected tensors with shape "
                "(batch, channel, latitude, longitude)"
            )

        if baseline_pred is None:
            baseline_pred = torch.zeros_like(y_true)
        else:
            baseline_pred = baseline_pred.to(
                device=y_true.device,
                dtype=y_true.dtype,
            )

            try:
                baseline_pred = torch.broadcast_to(
                    baseline_pred,
                    y_true.shape,
                )
            except RuntimeError as exc:
                raise ValueError(
                    "baseline_pred must be broadcastable to y_true: "
                    f"{baseline_pred.shape} versus {y_true.shape}"
                ) from exc

            baseline_pred = baseline_pred.detach()

        mask_b = expand_mask_to(
            y_true,
            mask,
        ).to(
            device=y_true.device,
            dtype=torch.bool,
        )

        valid_values = (
            torch.isfinite(y_true)
            & torch.isfinite(baseline_pred)
        )
        mask_b = mask_b & valid_values

        global_loss = self.global_loss(
            y_pred,
            y_true,
            mask=mask_b,
        )

        model_error = y_pred - y_true
        baseline_error = baseline_pred - y_true

        model_patch_mse, model_valid = spatial_patch_mse(
            model_error,
            mask_b,
            patch_size=self.patch_size,
            eps=self.eps,
        )

        baseline_patch_mse, baseline_valid = spatial_patch_mse(
            baseline_error,
            mask_b,
            patch_size=self.patch_size,
            eps=self.eps,
        )

        valid_patches = model_valid & baseline_valid

        if not torch.any(valid_patches):
            raise ValueError(
                "SpatialDegradationMSELoss found no valid patches"
            )

        valid_model_mse = model_patch_mse[valid_patches]
        valid_baseline_mse = baseline_patch_mse[valid_patches]

        mean_baseline_patch_mse = valid_baseline_mse.mean()

        baseline_floor = (
            self.relative_floor_fraction
            * mean_baseline_patch_mse
        ).clamp_min(self.eps)

        baseline_scale = torch.clamp(
            baseline_patch_mse,
            min=baseline_floor,
        )

        relative_degradation = (
            model_patch_mse - baseline_patch_mse
        ) / baseline_scale

        valid_degradation = relative_degradation[
            valid_patches
        ]

        number_of_tail_patches = max(
            1,
            math.ceil(
                self.degradation_fraction
                * valid_degradation.numel()
            ),
        )

        degradation_tail = torch.topk(
            valid_degradation,
            k=number_of_tail_patches,
        ).values

        positive_degradation_tail = torch.clamp(
            degradation_tail,
            min=0.0,
        )

        degradation_loss = positive_degradation_tail.mean()

        weighted_degradation_loss = (
            self.lambda_degradation
            * degradation_loss
        )

        total_loss = global_loss + weighted_degradation_loss

        degraded_patches = (
            relative_degradation > 0
        ) & valid_patches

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

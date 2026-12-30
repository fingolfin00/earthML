import torch
from torch import nn

from ..metrics import expand_mask_to

# ==========================================================
# Empirical CRPS
# ==========================================================

class EmpiricalCRPSLoss(nn.Module):
    """
    Empirical or fair CRPS for ensemble predictions.

    Realizations are packed into an existing tensor dimension,
    with realization as the fastest sub-index.

    Supported layouts include:

        Batch-packed ensemble:
            (B * R, C, H, W)
            packed_dim=0

        Channel-packed ensemble:
            (B, C * R, H, W)
            packed_dim=1

        Time-packed ensemble:
            (B, C, T * R, H, W)
            packed_dim=2

        Channel-packed:
            (N, C * R, H, W)

        Time-packed:
            (N, C, T * R, H, W)

    The target and validity mask must be identical across
    realizations at each valid location.

    The final reduction is a masked mean, optionally weighted
    by cosine latitude.
    """

    def __init__(
        self,
        num_realizations: int,
        packed_dim: int = 1,
        latitudes: torch.Tensor | None = None,
        eps: float = 1e-12,
        fair: bool = False,
    ) -> None:
        super().__init__()

        if num_realizations < 1:
            raise ValueError("'num_realizations' must be >= 1")

        if fair and num_realizations < 2:
            raise ValueError("Fair CRPS requires at least two realizations")

        if eps <= 0:
            raise ValueError("'eps' must be positive")

        self.num_realizations = int(num_realizations)
        self.packed_dim = int(packed_dim)
        self.eps = float(eps)
        self.fair = bool(fair)

        if latitudes is not None:
            latitudes = torch.as_tensor(
                latitudes,
                dtype=torch.float32,
            )

        self.register_buffer(
            "latitudes",
            latitudes,
        )

    # ----------------------------------------------------------
    # Ensemble representation
    # ----------------------------------------------------------

    def _canonical_dim(
        self,
        ndim: int,
        dim: int,
    ) -> int:
        if dim < 0:
            dim += ndim

        if not 0 <= dim < ndim:
            raise ValueError(f"Invalid dim={dim} for tensor with ndim={ndim}")

        return dim

    def _unpack_realizations(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        pdim = self._canonical_dim(
            x.ndim,
            self.packed_dim,
        )

        size = x.shape[pdim]
        realizations = self.num_realizations

        if size % realizations != 0:
            raise ValueError(f"Packed dimension size {size} is not divisible by {realizations}")

        return x.unflatten(
            pdim,
            (
                size // realizations,
                realizations,
            ),
        )

    # ----------------------------------------------------------
    # Geographical weights
    # ----------------------------------------------------------

    def _build_lat_weights(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.latitudes is None:
            return torch.ones_like(x)

        if x.ndim not in (4, 5):
            raise ValueError("Latitude weighting requires a 4D or 5D tensor")

        latitudes = self.latitudes.to(
            device=x.device,
            dtype=x.dtype,
        )

        if latitudes.numel() != x.shape[-2]:
            raise ValueError(f"Latitude count {latitudes.numel()} does not match grid height {x.shape[-2]}")

        weights = torch.cos(
            torch.deg2rad(latitudes)
        ).clamp_min(0.0)

        shape = (
            *((1,) * (x.ndim - 2)),
            x.shape[-2],
            1,
        )

        return weights.reshape(shape).expand_as(x)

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

        mask = expand_mask_to(
            y_true,
            mask,
        )

        # Use at least float32 for score computation
        if y_pred.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            y_pred = y_pred.float()
            y_true = y_true.float()

        prediction = self._unpack_realizations(y_pred)
        target = self._unpack_realizations(y_true)
        valid = self._unpack_realizations(mask)

        rdim = (
            self._canonical_dim(
                y_pred.ndim,
                self.packed_dim,
            ) + 1
        )

        realizations = self.num_realizations

        # ------------------------------------------------------
        # Common verification field
        # ------------------------------------------------------

        target_base = target.select(rdim, 0)
        valid_base = valid.select(rdim, 0)

        if not torch.equal(
            valid,
            valid_base.unsqueeze(rdim).expand_as(valid),
        ):
            raise ValueError("CRPS requires identical validity masks across realizations")

        # Mask before arithmetic to avoid NaN propagation
        prediction = prediction.masked_fill(
            ~valid,
            0.0,
        )

        target = target.masked_fill(
            ~valid,
            0.0,
        )

        target_base = target_base.masked_fill(
            ~valid_base,
            0.0,
        )

        if not torch.allclose(
            target,
            target_base.unsqueeze(rdim).expand_as(target),
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError("CRPS requires a common verification field across realizations")

        # ------------------------------------------------------
        # Observation term
        # ------------------------------------------------------

        observation_term = torch.abs(
            prediction - target_base.unsqueeze(rdim)
        ).mean(dim=rdim)

        # ------------------------------------------------------
        # Ensemble spread term
        # ------------------------------------------------------

        sorted_prediction = torch.sort(
            prediction,
            dim=rdim,
        ).values

        ranks = torch.arange(
            1,
            realizations + 1,
            device=prediction.device,
            dtype=prediction.dtype,
        )

        coefficients = (
            2.0 * ranks - realizations - 1
        )

        shape = [1] * prediction.ndim
        shape[rdim] = realizations

        pairwise_sum = (
            sorted_prediction
            * coefficients.reshape(shape)
        ).sum(dim=rdim)

        if self.fair:
            spread_denominator = (
                realizations * (realizations - 1)
            )
        else:
            spread_denominator = realizations ** 2

        spread_term = (
            pairwise_sum / spread_denominator
        )

        crps = observation_term - spread_term

        # ------------------------------------------------------
        # Masked geographical reduction
        # ------------------------------------------------------

        weights = self._build_lat_weights(crps)

        weights = weights.masked_fill(
            ~valid_base,
            0.0,
        )

        denominator = weights.sum()

        if denominator.item() <= 0:
            raise ValueError("EmpiricalCRPSLoss: no valid weighted elements")

        return (
            (crps * weights).sum()
            / denominator.clamp_min(self.eps)
        )

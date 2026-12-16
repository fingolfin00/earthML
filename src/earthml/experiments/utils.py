import logging
import torch
import lightning as L

from ..base import Settings
from ..neural import XarrayDataset

from .artifacts import (
    training_marker,
    inference_marker,
    consolidation_marker,
    training_is_complete,
)
from .execution import resolve_accelerator_and_device
from .runner import run_experiments


LOG_EXTERNAL_LOGGERS = ("lightning", "py.warnings") + tuple(
    name for name in ("lightning.pytorch", "lightning.fabric")
    if not logging.getLogger(name).propagate
)


def make_net_kwargs(
    s: Settings,
    train_dataset: XarrayDataset,
    region_name: str,
    latitudes: torch.Tensor,
) -> dict:
    lat_dim = train_dataset.target_ds.earthml.guessed_dims.latitude
    grid_spacing = abs(
        float(
            train_dataset.target_ds[lat_dim]
            .diff(lat_dim)
            .median()
            .values
        )
    )

    loss_kwargs = dict(s.loss_kwargs)

    losses_with_latitudes = {
        "GeoMSELoss",
        "GeoMaskedMSELoss",
        "GeoMaskedMSEMultiScaleLoss",
        "SpatialCVaRMSELoss",
        "SpatialDegradationMSELoss",
    }

    if s.loss_name in losses_with_latitudes:
        loss_kwargs["latitudes"] = latitudes

    if "spatial_patch_size_degrees" in loss_kwargs:
        spatial_patch_size_degrees = float(
            loss_kwargs.pop("spatial_patch_size_degrees")
        )
        if spatial_patch_size_degrees <= 0:
            raise ValueError(
                "spatial_patch_size_degrees must be positive"
            )
        loss_kwargs["patch_size"] = max(
            1,
            round(spatial_patch_size_degrees / grid_spacing),
        )

    if s.loss_name == "GeoMaskedMSEMultiScaleLoss":
        if "scales_degrees" not in loss_kwargs:
            raise ValueError(
                "GeoMaskedMSEMultiScaleLoss requires "
                "loss_kwargs['scales_degrees']"
            )

        scales_degrees = loss_kwargs.pop("scales_degrees")
        pool_kernel_sizes = []

        for scale_degrees in scales_degrees:
            kernel_size = max(
                3,
                round(float(scale_degrees) / grid_spacing),
            )

            if kernel_size % 2 == 0:
                kernel_size += 1

            pool_kernel_sizes.append(kernel_size)

        loss_kwargs["pool_kernel_sizes"] = tuple(
            pool_kernel_sizes
        )

    base_loss_params = {
        "loss": loss_kwargs,
        "net": {},
    }

    # ----------------------------------------------------------
    # Torch model init
    # ----------------------------------------------------------

    # Set input channels
    n_channels = train_dataset.x.shape[1]
    n_classes = train_dataset.y.shape[1] # TODO not sure this works if realization_as_channel is True

    # Initialize model args with defaults that will be overwritten by s.extra_net_kwargs
    longitude_padding = "circular" if region_name=="World" else "replicate"
    common_net_kwargs = {
        "learning_rate": s.init_learning_rate,
        "weight_decay": s.weight_decay,
        "loss": s.loss_name,
        "loss_params": base_loss_params,
        "norm": s.training_norm,
        "supervised": True,
        "latitudes": latitudes,
        "n_channels": n_channels,
        "n_classes": n_classes,
        "longitude_padding": longitude_padding,
        "zero_init_output": True if s.target_mode in (
            "residual",
            "residual_realization",
            "anomaly_residual",
            "anomaly_residual_realization",
        ) else False,
    }

    net_kwargs = {
        **common_net_kwargs,
        **s.extra_net_kwargs,
    }

    return net_kwargs

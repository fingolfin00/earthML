from .crps import EmpiricalCRPSLoss
from .mse import (
    GeoMaskedHuberLoss,
    GeoMaskedMSELoss,
    GeoMaskedMSEMultiScaleLoss,
    GeoMSELoss,
    MaskedMSELoss,
    SpatialCVaRMSELoss,
    SpatialDegradationMSELoss,
)
from .nll import GaussianNLLFromLogits
from .registry import build_loss, get_loss_class, list_losses

__all__ = [
    "EmpiricalCRPSLoss",
    "GaussianNLLFromLogits",
    "GeoMSELoss",
    "GeoMaskedMSELoss",
    "GeoMaskedHuberLoss",
    "GeoMaskedMSEMultiScaleLoss",
    "MaskedMSELoss",
    "SpatialCVaRMSELoss",
    "SpatialDegradationMSELoss",
    "build_loss",
    "get_loss_class",
    "list_losses",
]

from .crps import EmpiricalCRPSLoss
from .mse import (
    GeoMaskedEnsembleMeanMSELoss,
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
    "GeoMaskedEnsembleMeanMSELoss",
    "GeoMaskedHuberLoss",
    "GeoMaskedMSELoss",
    "GeoMaskedMSEMultiScaleLoss",
    "MaskedMSELoss",
    "SpatialCVaRMSELoss",
    "SpatialDegradationMSELoss",
    "build_loss",
    "get_loss_class",
    "list_losses",
]

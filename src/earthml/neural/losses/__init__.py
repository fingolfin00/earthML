from .crps import EmpiricalCRPSLoss
from .mse import (
    GeoMaskedHuberLoss,
    GeoMaskedMSELoss,
    GeoMaskedMSEMultiScaleLoss,
    GeoMSELoss,
    HeteroBiasCorrectionLoss,
    MaskedMSELoss,
    SpatialCVaRMSELoss,
    SpatialDegradationMSELoss,
    VarNormMaskMSELoss,
)
from .nll import GaussianNLLFromLogits
from .registry import build_loss, get_loss_class, list_losses

__all__ = [
    "EmpiricalCRPSLoss",
    "GaussianNLLFromLogits",
    "GeoMaskedHuberLoss"
    "GeoMSELoss",
    "GeoMaskedMSELoss",
    "GeoMaskedMSEMultiScaleLoss",
    "HeteroBiasCorrectionLoss",
    "MaskedMSELoss",
    "SpatialCVaRMSELoss",
    "SpatialDegradationMSELoss",
    "VarNormMaskMSELoss",
    "build_loss",
    "get_loss_class",
    "list_losses",
]

from .registry import get_loss_class, build_loss, list_losses
from .crps import EmpiricalCRPSLoss
from .mse import (
    MaskedMSELoss,
    GeoMSELoss,
    GeoMaskedMSELoss,
    GeoMaskedMSEMultiScaleLoss,
    SpatialCVaRMSELoss,
    SpatialDegradationMSELoss,
    VarNormMaskMSELoss,
    HeteroBiasCorrectionLoss,
)
from .nll import GaussianNLLFromLogits

__all__ = [
    "EmpiricalCRPSLoss",
    "GaussianNLLFromLogits",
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

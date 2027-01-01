from collections.abc import Iterator
from time import perf_counter
from typing import Literal

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback, EarlyStopping, RichProgressBar
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn
from torch.utils.data import BatchSampler, DataLoader
from torchmetrics import MetricCollection

from ..base import (
    BASELINE_METRICS,
    DEFAULT_METRICS_TEST,
    DEFAULT_METRICS_TRAIN,
    DEFAULT_METRICS_VALIDATION,
    DEFAULT_METRICS_VALIDATION_PHYSICAL,
    DETERMINISTIC_METRICS,
    ENSEMBLE_METRICS,
    EVALUATION_METRICS,
    PHYSICAL_METRICS,
    Settings,
    SplitStrategy,
)
from ..logging import get_logger
from .baseline import BaselineDataset
from .dataset import XarrayDataset, XarraySubset
from .metrics import (
    MaskedBias,
    MaskedCRMSE,
    MaskedEnsembleMetric,
    MaskedGeoBias,
    MaskedGeoCRMSE,
    MaskedGeoGradientRMSE,
    MaskedGeoMAE,
    MaskedGeoMAESkill,
    MaskedGeoRMSE,
    MaskedGeoRMSESkill,
    MaskedGeoSpatialCorr,
    MaskedGeoSpatialDegradationFraction,
    MaskedGeoStdRatio,
    MaskedGeoTemporalCorr,
    MaskedHighFreqPowerRatio,
    MaskedMAE,
    MaskedMAESkill,
    MaskedRMSE,
    MaskedRMSESkill,
    MaskedSpatialCorr,
    MaskedSpatialDegradationFraction,
    MaskedSpectralPowerError,
    MaskedStdRatio,
    MaskedTemporalCorr,
    expand_mask_to,
)
from .normalize import Normalize

logger = get_logger(__name__)

Stage = Literal[
    "train",
    "validation",
    "test",
]

# ------------------------------------------------------
# Callbacks
# ------------------------------------------------------

def rich_print(
    trainer: L.Trainer,
    message: str,
) -> None:
    progress_bar = trainer.progress_bar_callback

    if isinstance(progress_bar, RichProgressBar):
        progress = getattr(
            progress_bar,
            "progress",
            None,
        )

        if progress is not None:
            progress.console.print(message)

            logger.print(
                message,
                console=False,
            )
            return

    logger.print(message)


class RichEarlyStopping(EarlyStopping):
    @staticmethod
    def _log_info(
        trainer: L.Trainer,
        message: str,
        log_rank_zero_only: bool,
    ) -> None:
        if (
            log_rank_zero_only
            and trainer.global_rank != 0
        ):
            return

        rich_print(
            trainer,
            message,
        )

class LearningRateChangePrinter(Callback):
    def __init__(
        self,
        *,
        rtol: float = 1e-12,
        atol: float = 0.0,
    ) -> None:
        super().__init__()

        self.rtol = rtol
        self.atol = atol

        self.previous_lr: float | None = None

    def on_train_epoch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ) -> None:
        optimizer = trainer.optimizers[0]

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        if self.previous_lr is None:
            self.previous_lr = current_lr
            return

        if not np.isclose(
            current_lr,
            self.previous_lr,
            rtol=self.rtol,
            atol=self.atol,
        ):
            rich_print(
                trainer,
                (
                    f"[cyan]Epoch {trainer.current_epoch}: learning rate changed "
                    f"{self.previous_lr} → "
                    f"{current_lr}[/cyan]"
                ),
            )

        self.previous_lr = current_lr

class EpochLoggingCallback(Callback):
    """Report one compact summary per completed training epoch"""

    def __init__(self) -> None:
        super().__init__()
        self._epoch_start: float | None = None

    def on_train_epoch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ) -> None:
        self._epoch_start = perf_counter()

    @staticmethod
    def _format_metric(
        value,
        format_spec: str = ".4f",
    ) -> str:
        if value is None:
            return "n/a"

        return format(float(value), format_spec)

    def on_train_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ) -> None:

        if not trainer.is_global_zero:
            return

        metrics = trainer.callback_metrics

        train_loss = self._format_metric(
            metrics.get("train_loss_epoch")
        )

        val_loss = self._format_metric(
            metrics.get("val_loss")
        )

        lr = self._format_metric(
            trainer.optimizers[0].param_groups[0]["lr"],
            ".3e",
        )

        elapsed = (
            perf_counter() - self._epoch_start
            if self._epoch_start is not None
            else 0.0
        )

        logger.info(
            "Epoch %03d/%03d | "
            "train=%s | val=%s | lr=%s | %.1fs",
            trainer.current_epoch + 1,
            trainer.max_epochs,
            train_loss,
            val_loss,
            lr,
            elapsed,
        )

# ------------------------------------------------------
# Module
# ------------------------------------------------------

class EarthMLLightningModule(L.LightningModule):
    optimizer_lr: float
    weight_decay: float

    loss: nn.Module
    loss_name: str
    supervised: bool

    def __init__(
        self,
        optimizer_lr: float = 1e-3,
        weight_decay: float = 1e-4,
        latitudes: torch.Tensor | None = None,
    ) -> None:
        super().__init__()

        self.optimizer_lr = optimizer_lr
        self.weight_decay = weight_decay

        self.validation_monitor_key = "val_loss"
        self.validation_monitor_mode: Literal["min", "max"] = "min"

        self.validation_target_normalizer: Normalize | None = None
        self.val_physical_metrics: MetricCollection | None = None

        self.val_physical_ensemble_metrics: MetricCollection | None = None
        self.validation_members_per_init: int | None = None

        self.val_baseline_metrics: MetricCollection | None = None
        self.val_physical_baseline_metrics: MetricCollection | None = None
        self.test_baseline_metrics: MetricCollection | None = None

        self.channels_last = False

        # ------------------------------------------------------
        # Metric configuration
        # ------------------------------------------------------

        if latitudes is not None:
            latitudes = torch.as_tensor(
                latitudes,
                dtype=torch.float32,
            )

        self.register_buffer(
            "metric_latitudes",
            latitudes,
            persistent=True,
        )

        # Each gradient metric owns its device buffers
        self.metric_longitudes: torch.Tensor | None = None

        self.configure_metrics()
        self.register_load_state_dict_pre_hook(
            self._reconcile_metric_buffers,
        )

        # ------------------------------------------------------
        # Test outputs
        # ------------------------------------------------------

        self.test_step_outputs: list[
            dict[str, torch.Tensor]
        ] = []

        self.test_preds: torch.Tensor | None = None
        self.test_targets: torch.Tensor | None = None
        self.test_months: torch.Tensor | None = None
        self.test_masks: torch.Tensor | None = None

    def _make_metrics(
        self,
        selection: tuple[str, ...],
        prefix: str,
    ) -> MetricCollection | None:
        """Instantiate only selected deterministic metrics"""

        factories = {
            "bias": (MaskedBias, MaskedGeoBias),
            "mae": (MaskedMAE, MaskedGeoMAE),
            "rmse": (MaskedRMSE, MaskedGeoRMSE),
            "crmse": (MaskedCRMSE, MaskedGeoCRMSE),
            "std_ratio": (MaskedStdRatio, MaskedGeoStdRatio),
            "tcc": (MaskedTemporalCorr, MaskedGeoTemporalCorr),
            "scc": (MaskedSpatialCorr, MaskedGeoSpatialCorr),
            "spectral_power_error": (MaskedSpectralPowerError, None),
            "high_freq_power_ratio": (MaskedHighFreqPowerRatio, None),
        }

        metrics = {}
        latitudes = self.metric_latitudes

        for name in selection:
            if name in BASELINE_METRICS:
                continue

            if name == "grad_rmse":
                if latitudes is None or self.metric_longitudes is None:
                    raise ValueError("grad_rmse requires latitude and longitude coordinates")

                metric = MaskedGeoGradientRMSE(
                    latitudes,
                    self.metric_longitudes,
                )
            else:
                plain, geographic = factories[name]
                metric = (
                    plain()
                    if latitudes is None or geographic is None
                    else geographic(latitudes)
                )

            # These buffers are derived from metric_latitudes. Keep legacy
            # persistent buffers for the original normalized metric keys.
            if prefix == "val_physical_" or (
                name == "scc" and prefix != "test_"
            ):
                metric.register_buffer(
                    "latitude_weights",
                    metric.latitude_weights,
                    persistent=False,
                )

            metrics[name] = metric

        if not metrics:
            return None

        # Equal initial error sums do not imply interchangeable metric states.
        return MetricCollection(
            metrics,
            prefix=prefix,
            compute_groups=False,
        ).to(self.device)

    def configure_metrics(
        self,
        *,
        metrics_train: tuple[str, ...] = DEFAULT_METRICS_TRAIN,
        metrics_validation: tuple[str, ...] = DEFAULT_METRICS_VALIDATION,
        metrics_test: tuple[str, ...] = DEFAULT_METRICS_TEST,
        longitudes: torch.Tensor | None = None,
    ) -> None:
        """Configure normalized deterministic collections before fitting/testing"""

        if longitudes is not None:
            self.metric_longitudes = torch.as_tensor(longitudes).detach().cpu()

        Settings.validate_metric_selection(
            "metrics_train",
            metrics_train,
            DETERMINISTIC_METRICS,
        )
        Settings.validate_metric_selection(
            "metrics_validation",
            metrics_validation,
            EVALUATION_METRICS,
        )
        Settings.validate_metric_selection(
            "metrics_test",
            metrics_test,
            EVALUATION_METRICS,
        )

        self.train_metrics = self._make_metrics(
            metrics_train,
            "train_",
        )

        self.val_metrics = self._make_metrics(
            metrics_validation,
            "val_",
        )

        self.test_metrics = self._make_metrics(
            metrics_test,
            "test_",
        )

    def _reconcile_metric_buffers(
        self,
        module: nn.Module,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Allow strict checkpoint loading after a diagnostic selection change.

        Only known derived metric latitude buffers may be added or removed.
        Network parameters and the model's latitude coordinates remain strict.
        """

        current = module.state_dict()

        for collection in ("train_metrics", "val_metrics", "test_metrics"):
            for name in DETERMINISTIC_METRICS:
                key = f"{collection}.{name}.latitude_weights"
                saved_key = prefix + key

                if key not in current:
                    state_dict.pop(saved_key, None)
                elif saved_key not in state_dict:
                    state_dict[saved_key] = current[key]

    def _make_baseline_metrics(
        self,
        prefix: str,
        spatial_shape: tuple[int, int, int],
        selection: tuple[str, ...],
    ) -> MetricCollection | None:
        latitudes = self.metric_latitudes

        factories = {
            "rmse_skill": (MaskedRMSESkill, MaskedGeoRMSESkill),
            "mae_skill": (MaskedMAESkill, MaskedGeoMAESkill),
            "degradation_fraction": (
                MaskedSpatialDegradationFraction,
                MaskedGeoSpatialDegradationFraction,
            ),
        }

        metrics = {}

        for name in selection:
            if name not in BASELINE_METRICS:
                continue

            plain, geographic = factories[name]
            kwargs = (
                {"spatial_shape": spatial_shape}
                if name == "degradation_fraction"
                else {}
            )

            metrics[name] = (
                plain(**kwargs)
                if latitudes is None
                else geographic(latitudes, **kwargs)
            )

        if not metrics:
            return None

        return MetricCollection(
            metrics,
            prefix=prefix,
            compute_groups=False,
        ).to(self.device)

    def configure_baseline_metrics(
        self,
        *,
        stage: Literal["validation", "test"],
        spatial_shape: tuple[int, int, int],
        normalize_target: Normalize | None = None,
        metrics: tuple[str, ...] | None = None,
        physical_metrics: tuple[str, ...] = DEFAULT_METRICS_VALIDATION_PHYSICAL,
    ) -> None:
        """Enable selected reference-forecast metrics for evaluation only"""

        if len(spatial_shape) != 3 or min(spatial_shape) <= 0:
            raise ValueError("Expected positive baseline metric shape (C, H, W)")

        if stage == "validation":
            if metrics is None:
                metrics = DEFAULT_METRICS_VALIDATION

            Settings.validate_metric_selection(
                "metrics_validation",
                metrics,
                EVALUATION_METRICS,
            )
            Settings.validate_metric_selection(
                "metrics_validation_physical",
                physical_metrics,
                PHYSICAL_METRICS,
            )

            if BASELINE_METRICS.intersection(physical_metrics):
                if normalize_target is None or not normalize_target.fitted():
                    raise ValueError("Physical baseline metrics require a fitted target normalizer")

                self.validation_target_normalizer = normalize_target

            self.val_baseline_metrics = self._make_baseline_metrics(
                "val_",
                spatial_shape,
                metrics,
            )

            self.val_physical_baseline_metrics = self._make_baseline_metrics(
                "val_physical_",
                spatial_shape,
                physical_metrics,
            )

        elif stage == "test":
            if metrics is None:
                metrics = DEFAULT_METRICS_TEST

            Settings.validate_metric_selection(
                "metrics_test",
                metrics,
                EVALUATION_METRICS,
            )

            self.test_baseline_metrics = self._make_baseline_metrics(
                "test_",
                spatial_shape,
                metrics,
            )

        else:
            raise ValueError(f"Unsupported baseline metric stage={stage!r}")

    def _update_baseline_metrics(
        self,
        stage: Stage,
        prediction: torch.Tensor,
        target: torch.Tensor,
        baseline: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        if stage == "validation":
            metrics = self.val_baseline_metrics
        elif stage == "test":
            metrics = self.test_baseline_metrics
        else:
            metrics = None

        if metrics is None:
            # Physical-only validation can legitimately supply a baseline.
            if baseline is not None and not (
                stage == "validation"
                and self.val_physical_baseline_metrics is not None
            ):
                raise RuntimeError("Received a baseline without configured baseline metrics")
            return

        if baseline is None:
            raise RuntimeError("Configured baseline metrics require a reference forecast")

        metrics.update(
            prediction,
            target,
            baseline,
            mask,
        )

        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            logger=self.logger is not None,
        )


    def configure_physical_validation(
        self,
        normalize_target: Normalize,
        metrics: tuple[str, ...] = DEFAULT_METRICS_VALIDATION_PHYSICAL,
        *,
        members_per_init: int | None = None,
    ) -> None:
        """Configure selected physical-space validation metrics"""

        Settings.validate_metric_selection(
            "metrics_validation_physical",
            metrics,
            PHYSICAL_METRICS,
        )

        if not normalize_target.fitted():
            raise ValueError("Target normalizer must be fitted")

        self.validation_target_normalizer = normalize_target
        self.validation_members_per_init = members_per_init

        # ------------------------------------------------------
        # Member-wise metrics
        # ------------------------------------------------------

        deterministic_metrics = tuple(
            name
            for name in metrics
            if name not in ENSEMBLE_METRICS
        )

        self.val_physical_metrics = self._make_metrics(
            deterministic_metrics,
            "val_physical_",
        )

        # ------------------------------------------------------
        # Ensemble metrics
        # ------------------------------------------------------

        ensemble_metrics = {}

        for name in metrics:
            if name not in ENSEMBLE_METRICS:
                continue

            if members_per_init is None or members_per_init < 2:
                raise ValueError("Ensemble validation metrics require at least two grouped realizations")

            metric = MaskedEnsembleMetric(
                metric=name,
                latitudes=self.metric_latitudes,
            )

            metric.register_buffer(
                "latitude_weights",
                metric.latitude_weights,
                persistent=False,
            )

            ensemble_metrics[name] = metric

        self.val_physical_ensemble_metrics = (
            MetricCollection(
                ensemble_metrics,
                prefix="val_physical_",
                compute_groups=False,
            ).to(self.device)
            if ensemble_metrics
            else None
        )

    def _update_physical_validation_metrics(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        target_kwargs: dict[str, torch.Tensor] | None = None,
        *,
        baseline: torch.Tensor | None = None,
        months: torch.Tensor | None = None,
    ) -> None:
        """
        Evaluate error metrics in physical target units.

        Additive components used to reconstruct physical
        forecasts cancel when computing prediction errors.
        """

        if (
            self.val_physical_metrics is None
            and self.val_physical_baseline_metrics is None
            and self.val_physical_ensemble_metrics is None
        ):
            return

        if self.validation_target_normalizer is None:
            raise RuntimeError("Physical validation requires a target normalizer")

        normalizer = self.validation_target_normalizer
        target_kwargs = target_kwargs or {}

        prediction_physical = normalizer.inverse_tensor(
            prediction.float(),
            months=months,
            **target_kwargs,
        )

        target_physical = normalizer.inverse_tensor(
            target.float(),
            months=months,
            **target_kwargs,
        )

        mask_b = expand_mask_to(
            target_physical,
            mask,
        )

        prediction_physical = prediction_physical.masked_fill(
            ~mask_b,
            0.0,
        )

        target_physical = target_physical.masked_fill(
            ~mask_b,
            0.0,
        )

        if self.val_physical_metrics is not None:
            self.val_physical_metrics.update(
                prediction_physical,
                target_physical,
                mask_b,
            )

            self.log_dict(
                self.val_physical_metrics,
                on_step=False,
                on_epoch=True,
                logger=self.logger is not None,
            )

        if self.val_physical_baseline_metrics is not None:
            if baseline is None:
                raise RuntimeError("Physical baseline metrics require a reference forecast")

            baseline_physical = normalizer.inverse_tensor(
                baseline.float(),
                months=months,
                **target_kwargs,
            )

            self.val_physical_baseline_metrics.update(
                prediction_physical,
                target_physical,
                baseline_physical,
                mask_b,
            )

            self.log_dict(
                self.val_physical_baseline_metrics,
                on_step=False,
                on_epoch=True,
                logger=self.logger is not None,
            )

        # ------------------------------------------------------
        # Physical ensemble metrics
        # ------------------------------------------------------

        if self.val_physical_ensemble_metrics is not None:
            members_per_init = self.validation_members_per_init

            if members_per_init is None:
                raise RuntimeError("Missing validation ensemble group size")

            if prediction_physical.shape[0] % members_per_init != 0:
                raise ValueError("Validation batch size is not divisible by the ensemble group size")

            errors = (
                prediction_physical - target_physical
            ).unflatten(
                0,
                (
                    -1,
                    members_per_init,
                ),
            )

            ensemble_mask = mask_b.unflatten(
                0,
                (
                    -1,
                    members_per_init,
                ),
            ).all(dim=1)

            self.val_physical_ensemble_metrics.update(
                errors,
                ensemble_mask,
            )

            self.log_dict(
                self.val_physical_ensemble_metrics,
                on_step=False,
                on_epoch=True,
                logger=self.logger is not None,
            )

    def _log_loss_components(
        self,
        stage: Stage,
        batch_size: int,
    ) -> None:
        components = getattr(
            self.loss,
            "loss_components",
            None,
        )

        if not components:
            return

        for name, value in components.items():
            self.log(
                f"loss_components/{stage}/{name}",
                value,
                on_step=False,
                on_epoch=True,
                logger=self.logger is not None,
                batch_size=batch_size,
            )

    def _shared_step(
        self,
        batch,
        stage: Stage,
    ) -> torch.Tensor:
        target_kwargs = {}
        baseline = None

        if len(batch) == 6:
            x, y, mask, months, target_kwargs, baseline = batch
        elif len(batch) == 5:
            x, y, mask, months, target_kwargs = batch
        else:
            x, y, mask, months = batch

        if not self.supervised:
            y = x

        # Optimize network input memory format
        model_input = (
            x.to(memory_format=torch.channels_last)
            if self.channels_last and x.ndim == 4
            else x
        )

        pred = self(model_input).contiguous()
        y = y.contiguous()
        mask = mask.to(self.device)

        loss = self.compute_loss(
            prediction=pred,
            target=y,
            mask=mask,
            months=months,
        )

        # Probabilistic losses may return distribution parameters
        # Metrics use only the predictive mean
        if self.loss_name == "GaussianNLLFromLogits":
            mu, _ = torch.chunk(
                pred,
                2,
                dim=1,
            )
        else:
            mu = pred

        mu = mu.contiguous()

        batch_size = x.shape[0]

        if stage == "train":
            metrics = self.train_metrics

            self.log(
                "train_loss",
                loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                batch_size=batch_size,
            )

        elif stage == "validation":
            metrics = self.val_metrics

            self.log(
                "val_loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                batch_size=batch_size,
            )

        else:
            metrics = self.test_metrics

            self.log(
                "test_loss",
                loss,
                on_step=False,
                on_epoch=True,
                logger=self.logger is not None,
                batch_size=batch_size,
            )

        # ------------------------------------------------------
        # Metrics
        # ------------------------------------------------------

        if metrics is not None:
            metrics.update(
                mu,
                y,
                mask,
            )

            self.log_dict(
                metrics,
                on_step=False,
                on_epoch=True,
                logger=self.logger is not None,
            )

        # ------------------------------------------------------
        # Baseline-dependent metrics
        # ------------------------------------------------------

        self._update_baseline_metrics(
            stage,
            mu,
            y,
            baseline,
            mask,
        )

        # ------------------------------------------------------
        # Physical validation metrics
        # ------------------------------------------------------

        if stage == "validation":
            self._update_physical_validation_metrics(
                prediction=mu,
                target=y,
                mask=mask,
                target_kwargs=target_kwargs,
                baseline=baseline,
                months=months,
            )

        # ------------------------------------------------------
        # Loss-specific components
        # ------------------------------------------------------

        self._log_loss_components(
            stage,
            batch_size=batch_size,
        )

        # ------------------------------------------------------
        # Store test predictions for post-test diagnostics/output
        # ------------------------------------------------------

        if stage == "test":
            self.test_step_outputs.append(
                {
                    "preds": mu.detach().cpu(),
                    "targets": y.detach().cpu(),
                    "months": months.detach().cpu(),
                    "mask": mask.detach().cpu(),
                }
            )

        return loss

    # ==========================================================
    # Spatial utilities
    # ==========================================================

    @staticmethod
    def center_crop_to(
        x: torch.Tensor,
        target_h: int,
        target_w: int,
    ) -> torch.Tensor:
        _, _, height, width = x.shape

        offset_y = max(
            (height - target_h) // 2,
            0,
        )

        offset_x = max(
            (width - target_w) // 2,
            0,
        )

        return x[
            :,
            :,
            offset_y : offset_y + target_h,
            offset_x : offset_x + target_w,
        ]

    def match_spatial(
        self,
        x: torch.Tensor,
        target_h: int,
        target_w: int,
    ) -> torch.Tensor:
        """Center-crop or replicate-pad x to the requested size"""
        _, _, height, width = x.shape

        delta_h = target_h - height
        delta_w = target_w - width

        if delta_h == 0 and delta_w == 0:
            return x

        if delta_h < 0 or delta_w < 0:
            x = self.center_crop_to(
                x,
                min(height, target_h),
                min(width, target_w),
            )

            _, _, height, width = x.shape

            delta_h = target_h - height
            delta_w = target_w - width

        if delta_h != 0 or delta_w != 0:
            pad_left = delta_w // 2
            pad_right = delta_w - pad_left

            pad_top = delta_h // 2
            pad_bottom = delta_h - pad_top

            x = F.pad(
                x,
                (
                    pad_left,
                    pad_right,
                    pad_top,
                    pad_bottom,
                ),
                mode="replicate",
            )

        return x

    # ==========================================================
    # Lightning steps
    # ==========================================================

    def training_step(
        self,
        batch,
        batch_idx: int,
    ) -> torch.Tensor:
        return self._shared_step(
            batch,
            "train",
        )

    def validation_step(
        self,
        batch,
        batch_idx: int,
    ) -> None:
        self._shared_step(
            batch,
            "validation",
        )

    def test_step(
        self,
        batch,
        batch_idx: int,
    ) -> None:
        self._shared_step(
            batch,
            "test",
        )

    # ==========================================================
    # Epoch hooks
    # ==========================================================

    def on_train_epoch_start(self) -> None:
        scheduler = self.lr_schedulers()

        current_lr = scheduler.get_last_lr()[0]

        self.log(
            "lr",
            current_lr,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            return

    def on_test_epoch_start(self) -> None:
        self.test_step_outputs.clear()

        self.test_preds = None
        self.test_targets = None
        self.test_months = None
        self.test_masks = None

    def on_test_epoch_end(self) -> None:
        labels = {
            "bias": "Bias",
            "mae": "MAE",
            "rmse": "RMSE",
            "crmse": "cRMSE",
            "grad_rmse": "Gradient RMSE",
            "spectral_power_error": "Spectral power error",
            "high_freq_power_ratio": "High-frequency power ratio",
            "std_ratio": "Std ratio",
            "tcc": "TCC",
            "scc": "SCC",
            "rmse_skill": "RMSE skill",
            "mae_skill": "MAE skill",
            "degradation_fraction": "Degradation fraction",
        }

        for collection, heading in (
            (self.test_metrics, "Test Results"),
            (self.test_baseline_metrics, "Test baseline comparison"),
        ):
            if collection is None:
                continue

            values = collection.compute()
            summary = []

            for name, label in labels.items():
                key = f"test_{name}"

                if key not in values:
                    continue

                format_spec = ".4e" if name == "grad_rmse" else ".4f"
                summary.append(f"{label}: {float(values[key]):{format_spec}}")

            logger.info("%s - %s", heading, ", ".join(summary))

        if not self.test_step_outputs:
            raise RuntimeError("Testing produced no prediction batches")

        self.test_preds = torch.cat(
            [
                output["preds"]
                for output in self.test_step_outputs
            ],
            dim=0,
        )

        self.test_targets = torch.cat(
            [
                output["targets"]
                for output in self.test_step_outputs
            ],
            dim=0,
        )

        self.test_months = torch.cat(
            [
                output["months"]
                for output in self.test_step_outputs
            ],
            dim=0,
        )

        self.test_masks = torch.cat(
            [
                output["mask"]
                for output in self.test_step_outputs
            ],
            dim=0,
        )

        self.test_step_outputs.clear()

    # ==========================================================
    # Optimizer
    # ==========================================================

    def configure_optimizers(
        self,
    ) -> OptimizerLRScheduler:

        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.optimizer_lr,
            weight_decay=self.weight_decay,
        )

        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=self.validation_monitor_mode,
                factor=0.1,
                patience=4,
                min_lr=1e-8,
            )
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": self.validation_monitor_key,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    # ==========================================================
    # Loss dispatch
    # ==========================================================

    def compute_loss(
        self,
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        months: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if self.loss_name in {
            "MSELoss",
            "HuberLoss",
            "GeoMSELoss",
        }:
            return self.loss(
                prediction,
                target,
            )

        if self.loss_name in {
            "MaskedMSELoss",
            "GeoMaskedMSELoss",
            "GeoMaskedEnsembleMeanMSELoss",
            "GeoMaskedHuberLoss",
            "GaussianNLLFromLogits",
            "EmpiricalCRPSLoss",
            "SpatialCVaRMSELoss",
            "SpatialDegradationMSELoss",
        }:
            return self.loss(
                prediction,
                target,
                mask=mask,
            )

        if self.loss_name == "GeoMaskedMSEMultiScaleLoss":
            return self.loss(
                y_pred=prediction,
                y_true=target,
                mask=mask,
                months=months,
            )

        raise ValueError(
            f"No loss-call rule is defined for "
            f"{self.loss_name!r}"
        )


class SplitDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_dataset: XarrayDataset,
        val_dataset: XarrayDataset | None = None,
        *,
        train_fraction: float = 0.9,
        batch_size: int = 32,
        seed: int = 42,
        num_workers: int = 0,
        split_strategy: SplitStrategy = "time",
        shuffle_train: bool = True,
        pin_memory: bool | None = None,
        persistent_workers: bool | None = None,
        drop_last_train: bool = False,
        group_batches_by_month: bool = False,
        group_batches_members_per_init: int | None = None,
        train_subsamples: int | None = None,
        val_subsamples: int | None = None,
    ) -> None:
        super().__init__()

        if split_strategy != "explicit" and not 0.0 < train_fraction < 1.0:
            raise ValueError(f"train_fraction must be between 0 and 1, got {train_fraction}")

        if split_strategy == "explicit" and val_dataset is None:
            raise ValueError("val_dataset is required when split_strategy='explicit'")

        if split_strategy != "explicit" and val_dataset is not None:
            raise ValueError("val_dataset must be None unless split_strategy='explicit'")

        self.source_dataset = train_dataset
        self.explicit_val_dataset = val_dataset

        self._train_dataset: XarrayDataset | XarraySubset | None = None
        self._val_dataset: XarrayDataset | XarraySubset | None = None
        self.validation_baseline_dataset: BaselineDataset | None = None

        self.train_fraction = train_fraction
        self.batch_size = batch_size
        self.seed = seed
        self.num_workers = num_workers
        self.split_strategy = split_strategy
        self.shuffle_train = shuffle_train
        self.drop_last_train = drop_last_train

        self.group_batches_by_month = group_batches_by_month
        self.group_batches_members_per_init = group_batches_members_per_init

        self.pin_memory = (
            torch.cuda.is_available()
            if pin_memory is None
            else pin_memory
        )
        self.persistent_workers = (
            num_workers > 0
            if persistent_workers is None
            else persistent_workers
        )

        if self.persistent_workers and self.num_workers == 0:
            raise ValueError("persistent_workers=True requires num_workers > 0")

        self.train_indices: list[int] | None = None
        self.val_indices: list[int] | None = None

        self.train_subsamples = train_subsamples
        self.val_subsamples = val_subsamples

        for name, value in (
            ("train_subsamples", self.train_subsamples),
            ("val_subsamples", self.val_subsamples),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0")


    def setup(
        self,
        stage: str | None = None,
    ) -> None:
        """Create the train/validation datasets.

        ``stage`` is ignored because the split is stage-independent.
        """

        if self._train_dataset is not None and self._val_dataset is not None:
            return

        if self.split_strategy == "explicit":
            assert self.explicit_val_dataset is not None

            self._train_dataset, self.train_indices = (
                self._subsample_explicit_dataset(
                    self.source_dataset,
                    self.train_subsamples,
                    partition="train",
                )
            )

            self._val_dataset, self.val_indices = (
                self._subsample_explicit_dataset(
                    self.explicit_val_dataset,
                    self.val_subsamples,
                    partition="val",
                )
            )

            return

        (
            self.train_indices,
            self.val_indices,
            train_time_indices,
            val_time_indices,
        ) = self._get_indices()

        self._train_dataset = XarraySubset(
            self.source_dataset,
            sample_indices=self.train_indices,
            time_indices=train_time_indices,
        )

        self._val_dataset = XarraySubset(
            self.source_dataset,
            sample_indices=self.val_indices,
            time_indices=val_time_indices,
        )


    def _samples_per_initialization(
        self,
        dataset: XarrayDataset,
    ) -> tuple[int, int]:
        return dataset.n_init_times, dataset.samples_per_init

    def _subsample_time_indices(
        self,
        time_indices: list[int],
        num_subsamples: int | None,
        *,
        partition: str,
    ) -> list[int]:
        if num_subsamples is None:
            return time_indices

        if num_subsamples > len(time_indices):
            raise ValueError(
                f"{partition}_subsamples cannot exceed the available "
                "initialization times in the partition: "
                f"requested={num_subsamples}, "
                f"available={len(time_indices)}."
            )

        generator = torch.Generator().manual_seed(self.seed)
        selected = torch.randperm(
            len(time_indices),
            generator=generator,
        )[:num_subsamples].tolist()

        return sorted(time_indices[i] for i in selected)

    def _subsample_explicit_dataset(
        self,
        dataset: XarrayDataset,
        num_subsamples: int | None,
        *,
        partition: str,
    ) -> tuple[XarrayDataset | XarraySubset, list[int] | None]:
        if num_subsamples is None:
            return dataset, None

        n_times, samples_per_time = self._samples_per_initialization(dataset)

        selected_times = self._subsample_time_indices(
            list(range(n_times)),
            num_subsamples,
            partition=partition,
        )

        sample_indices = self._expand_time_indices(
            selected_times,
            samples_per_time,
        )

        return (
            XarraySubset(
                dataset,
                sample_indices=sample_indices,
                time_indices=selected_times,
            ),
            sample_indices,
        )

    @staticmethod
    def _expand_time_indices(
        time_indices: list[int],
        samples_per_time: int,
    ) -> list[int]:
        sample_indices: list[int] = []

        for time_idx in time_indices:
            start = time_idx * samples_per_time
            sample_indices.extend(
                range(start, start + samples_per_time)
            )

        return sample_indices

    def _get_indices(
        self,
    ) -> tuple[
        list[int], # train_sample_indices
        list[int], # val_sample_indices
        list[int], # train_time_indices
        list[int], # val_time_indices
    ]:
        if self.split_strategy == "explicit":
            raise RuntimeError("_get_indices() is not used for split_strategy='explicit'")

        n_times, samples_per_time = self._samples_per_initialization(
            self.source_dataset
        )

        time_indices = list(range(n_times))

        n_selected_times = len(time_indices)
        n_train_times = int(n_selected_times * self.train_fraction)

        if not 0 < n_train_times < n_selected_times:
            raise ValueError(
                "The requested split produces an empty partition: "
                f"n_times={n_selected_times}, "
                f"train_fraction={self.train_fraction}, "
                f"n_train_times={n_train_times}"
            )

        if self.split_strategy == "time":
            train_time_indices = time_indices[:n_train_times]
            val_time_indices = time_indices[n_train_times:]

        elif self.split_strategy == "random":
            generator = torch.Generator().manual_seed(self.seed)

            shuffled = torch.randperm(
                n_selected_times,
                generator=generator,
            ).tolist()

            train_time_indices = sorted(
                time_indices[i]
                for i in shuffled[:n_train_times]
            )
            val_time_indices = sorted(
                time_indices[i]
                for i in shuffled[n_train_times:]
            )

        else:
            raise ValueError(f"Unknown split_strategy={self.split_strategy!r}")

        train_time_indices = self._subsample_time_indices(
            train_time_indices,
            self.train_subsamples,
            partition="train",
        )
        val_time_indices = self._subsample_time_indices(
            val_time_indices,
            self.val_subsamples,
            partition="val",
        )

        train_sample_indices = self._expand_time_indices(
            train_time_indices,
            samples_per_time,
        )

        val_sample_indices = self._expand_time_indices(
            val_time_indices,
            samples_per_time,
        )

        return (
            train_sample_indices,
            val_sample_indices,
            train_time_indices,
            val_time_indices,
        )

    def train_dataloader(self) -> DataLoader:
        dataset = self.train_dataset

        if (
            self.group_batches_by_month
            or self.group_batches_members_per_init is not None
        ):
            batch_sampler = GroupedBatchSampler(
                dataset,
                batch_size=self.batch_size,
                group_batches_by_month=self.group_batches_by_month,
                group_batches_members_per_init=(
                    self.group_batches_members_per_init
                ),
                shuffle=self.shuffle_train,
                drop_last=self.drop_last_train,
                seed=self.seed,
            )

            return DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=self.persistent_workers,
            )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle_train,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            drop_last=self.drop_last_train,
        )

    def val_dataloader(self) -> DataLoader:
        dataset = (
            self.validation_baseline_dataset
            if self.validation_baseline_dataset is not None
            else self.val_dataset
        )

        if (
            self.group_batches_by_month
            or self.group_batches_members_per_init is not None
        ):
            batch_sampler = GroupedBatchSampler(
                dataset,
                batch_size=self.batch_size,
                group_batches_by_month=self.group_batches_by_month,
                group_batches_members_per_init=(
                    self.group_batches_members_per_init
                ),
                shuffle=False,
                drop_last=False,
                seed=self.seed,
            )

            return DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=self.persistent_workers,
            )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    @property
    def train_dataset(self) -> XarrayDataset | XarraySubset:
        if self._train_dataset is None:
            raise RuntimeError("setup() must be called before accessing 'train_dataset'")
        return self._train_dataset

    @property
    def val_dataset(self) -> XarrayDataset | XarraySubset:
        if self._val_dataset is None:
            raise RuntimeError("setup() must be called before accessing 'val_dataset'")
        return self._val_dataset

# ==========================================================
# Grouped batch sampler
# ==========================================================

class GroupedBatchSampler(BatchSampler):
    """
    Yield batches with optional calendar-month and ensemble
    initialization grouping constraints.

    group_batches_by_month:
        All samples within a batch belong to the same calendar
        month, potentially from different initialization years.

    group_batches_members_per_init:
        Each batch contains groups of a fixed number of ensemble
        members belonging to the same initialization.

    Both constraints can be applied simultaneously.

    Incomplete ensemble groups are discarded. When shuffle=True,
    member selection changes between epochs.

    Batch size always refers to the total number of individual
    network samples, not the number of initialization groups.
    """

    def __init__(
        self,
        dataset: XarrayDataset | XarraySubset | BaselineDataset,
        batch_size: int,
        *,
        group_batches_by_month: bool = False,
        group_batches_members_per_init: int | None = None,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"'batch_size' must be positive, got {batch_size}")

        if group_batches_members_per_init is not None:
            if group_batches_members_per_init < 2:
                raise ValueError("'group_batches_members_per_init' must be >= 2")

            if batch_size % group_batches_members_per_init != 0:
                raise ValueError("'batch_size' must be divisible by 'group_batches_members_per_init'")

        self.dataset = dataset
        self.batch_size = int(batch_size)

        self.group_batches_by_month = group_batches_by_month
        self.group_batches_members_per_init = group_batches_members_per_init

        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        self.months = self._extract_months(dataset)

        if len(self.months) != len(dataset):
            raise ValueError(
                f"Month count {len(self.months)} does not "
                f"match dataset length {len(dataset)}"
            )

        if len(dataset) == 0:
            raise ValueError("Dataset contains no samples")

        if torch.any(
            (self.months < 1) | (self.months > 12)
        ):
            raise ValueError("Dataset contains invalid calendar months")

        # ------------------------------------------------------
        # Construct sampling partitions
        # ------------------------------------------------------

        if self.group_batches_members_per_init is None:
            self.partitions = self._sample_partitions()
            self.groups_per_init = 1

        else:
            (
                self.partitions,
                self.groups_per_init,
            ) = self._initialization_partitions()

    # ----------------------------------------------------------
    # Dataset metadata
    # ----------------------------------------------------------

    @staticmethod
    def _extract_months(
        dataset: XarrayDataset | XarraySubset | BaselineDataset,
    ) -> torch.Tensor:
        months = torch.as_tensor(
            dataset.months,
            dtype=torch.long,
        )

        if months.ndim != 1:
            raise ValueError(f"Expected months shape (N,), got {months.shape}")

        return months

    # ----------------------------------------------------------
    # Individual sample partitions
    # ----------------------------------------------------------

    def _sample_partitions(
        self,
    ) -> dict[int, list[list[int]]]:
        partitions = {}

        for index, month in enumerate(self.months.tolist()):
            key = (
                month
                if self.group_batches_by_month
                else 0
            )

            partitions.setdefault(
                key,
                [],
            ).append([index])

        return partitions

    # ----------------------------------------------------------
    # Initialization partitions
    # ----------------------------------------------------------

    def _initialization_partitions(
        self,
    ) -> tuple[dict[int, list[list[int]]], int]:
        dataset = self.dataset

        # BaselineDataset preserves the underlying sample indices
        if isinstance(dataset, BaselineDataset):
            dataset = dataset.dataset

        samples_per_init = dataset.samples_per_init
        members_per_group = self.group_batches_members_per_init

        assert members_per_group is not None

        if members_per_group > samples_per_init:
            raise ValueError(
                f"Requested {members_per_group} members per group, "
                f"but the dataset contains only "
                f"{samples_per_init} samples per initialization"
            )

        # Resolve local sample indices to parent initialization
        # indices, including potentially reordered subsets
        if isinstance(dataset, XarraySubset):
            parent_indices = dataset.indices
        else:
            parent_indices = range(len(dataset))

        init_to_indices = {}

        for local_index, parent_index in enumerate(parent_indices):
            init_index = parent_index // samples_per_init

            init_to_indices.setdefault(
                init_index,
                [],
            ).append(local_index)

        partitions = {}

        for init_index, indices in init_to_indices.items():
            if len(indices) != samples_per_init:
                raise ValueError(
                    f"Initialization {init_index} contains "
                    f"{len(indices)} samples, expected "
                    f"{samples_per_init}"
                )

            months = self.months[indices]

            if torch.unique(months).numel() != 1:
                raise ValueError(f"Initialization {init_index} contains inconsistent calendar months")

            key = (
                int(months[0])
                if self.group_batches_by_month
                else 0
            )

            partitions.setdefault(
                key,
                [],
            ).append(indices)

        groups_per_init = (
            samples_per_init // members_per_group
        )

        return partitions, groups_per_init

    # ----------------------------------------------------------
    # Epoch control
    # ----------------------------------------------------------

    def set_epoch(
        self,
        epoch: int,
    ) -> None:
        self.epoch = int(epoch)

    def _shuffle_indices(
        self,
        indices: list[int],
        generator: torch.Generator,
    ) -> list[int]:
        if not self.shuffle:
            return indices

        permutation = torch.randperm(
            len(indices),
            generator=generator,
        ).tolist()

        return [
            indices[index]
            for index in permutation
        ]

    # ----------------------------------------------------------
    # Batch generation
    # ----------------------------------------------------------

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        members_per_group = (
            self.group_batches_members_per_init or 1
        )

        groups_per_batch = (
            self.batch_size // members_per_group
        )

        batches = []

        for key in sorted(self.partitions):
            initialization_groups = self.partitions[key]

            # Shuffle members independently within each initialization
            if self.group_batches_members_per_init is not None:
                initialization_groups = [
                    self._shuffle_indices(
                        indices,
                        generator,
                    )
                    for indices in initialization_groups
                ]

            # One group from each initialization per round
            for group_index in range(self.groups_per_init):
                start = group_index * members_per_group
                stop = start + members_per_group

                groups = [
                    indices[start:stop]
                    for indices in initialization_groups
                ]

                order = self._shuffle_indices(
                    list(range(len(groups))),
                    generator,
                )

                for offset in range(
                    0,
                    len(order),
                    groups_per_batch,
                ):
                    batch_groups = order[
                        offset : offset + groups_per_batch
                    ]

                    if (
                        len(batch_groups) < groups_per_batch
                        and self.drop_last
                    ):
                        continue

                    batch = [
                        sample_index
                        for index in batch_groups
                        for sample_index in groups[index]
                    ]

                    batches.append(batch)

        # Shuffle complete batches without breaking any calendar-month or initialization constraints
        order = self._shuffle_indices(
            list(range(len(batches))),
            generator,
        )

        self.epoch += 1

        for index in order:
            yield batches[index]

    # ----------------------------------------------------------
    # Number of batches
    # ----------------------------------------------------------

    def __len__(self) -> int:
        members_per_group = (
            self.group_batches_members_per_init or 1
        )

        groups_per_batch = (
            self.batch_size // members_per_group
        )

        total = 0

        for groups in self.partitions.values():
            count = len(groups)

            if self.drop_last:
                batches = count // groups_per_batch
            else:
                batches = (
                    count + groups_per_batch - 1
                ) // groups_per_batch

            total += self.groups_per_init * batches

        return total

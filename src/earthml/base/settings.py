import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Literal, get_args

import pandas as pd
from lightning.fabric.plugins.precision.precision import (
    _PRECISION_INPUT as TrainerPrecision,  # private define, may change in the future
)

from .definitions import (
    DEFAULT_METRICS_TEST,
    DEFAULT_METRICS_TRAIN,
    DEFAULT_METRICS_VALIDATION,
    DEFAULT_METRICS_VALIDATION_PHYSICAL,
    DETERMINISTIC_METRICS,
    ENSEMBLE_METRICS,
    EVALUATION_METRICS,
    METRIC_SELECTION_FIELDS,
    PHYSICAL_METRICS,
    ClimPeriod,
    DeterministicMetric,
    EvaluationMetric,
    LeadtimeUnit,
    NormalizationMode,
    PhysicalMetric,
    SplitStrategy,
    TargetMode,
    ValidationMonitor,
    ValidationMonitorSpace,
)
from .persistence import atomic_write_text

CONFIG_COMPARE_IGNORE = {
    "root_dir",
    "data_root_dir",
    "exp_root_dir",
    "plot_root_dir",
    "profiling_root_dir",
    "extra_suffix_folder",
    *METRIC_SELECTION_FIELDS,
}


@dataclass(frozen=True)
class Settings:
    root_dir: Path | None = Path.home() / "ML" / "training"

    # if root_dir=None, provide the following
    data_root_dir: Path | None = None
    exp_root_dir: Path | None = None
    plot_root_dir: Path | None = None
    profiling_root_dir: Path | None = None

    extra_suffix_folder: str = ""

    interpolate_analysis: bool = True
    lead_period_offset: int = -1

    var_file_fc: str = "mslp"
    var_file_an: str = "mslp"
    var_fc: str = "mslp"
    var_an: str = "mslp"
    model_fc: str = "sps4_atmo"
    model_an: str = "era5"

    leadtimes: list[int | float] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    leadtime_unit: LeadtimeUnit = LeadtimeUnit.MONTHS
    seasonal_window_size: int = 3

    separate_training_by_init_period: ClimPeriod | None = None

    regional_training: bool = False
    regional_training_lat_size: int | float = 30
    regional_training_lon_size: int | float = 30

    region_name: str = "World"
    region: dict[str, tuple[int | float, int | float]] | None = None

    train_start: str = "1993-01-01"
    train_end: str = "2016-12-01"
    val_start: str = "2017-01-01"
    val_end: str = "2020-12-01"
    test_start: str = "2021-01-01"
    test_end: str = "2022-12-01"

    train_subsamples: int | None = None
    val_subsamples: int | None = None

    target_mode: TargetMode = "analysis"
    clim_period: ClimPeriod = ClimPeriod.MONTH

    seed: int | tuple[int, ...] = 42
    neural_repeats: int = 1

    channel_representation: Literal["variable", "realization", "init_period"] = "variable"

    init_period_dim: ClimPeriod = ClimPeriod.MONTH
    output_realizations: Literal["deterministic", "ensemble"] = "deterministic"
    split_strategy: SplitStrategy = "time"
    shuffle_train_batch: bool = True

    normalization: Literal["full", "monthly"] = "full"

    normalization_input_mean: NormalizationMode = "channel"
    normalization_input_std: NormalizationMode = "channel"
    normalization_target_mean: NormalizationMode = "channel"
    normalization_target_std: NormalizationMode = "channel"

    extra_input_variables: tuple[str, ...] = ()

    climatology_encoding: bool = False
    climatology_error_encoding: bool = False
    temporal_evolution_encoding: tuple[int, ...] = ()
    seasonal_encoding: bool = False
    ensemble_encoding: bool = False
    spatial_encoding: bool = False
    orography_encoding: bool = False
    orography_path: Path | None = None
    input_realization_avg: bool = False

    net_name: Literal["SmaAt_UNet", "ConvNeXtTransformerUNet"] = "SmaAt_UNet"
    loss_name: str = "MSELoss"
    loss_kwargs: dict = field(default_factory=dict)

    group_batches_by_month: bool = False
    group_batches_members_per_init: int | None = None

    init_learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 50

    target_realization_avg: bool = False
    fill_nan_value: float = 0.0
    torch_mask: Literal["target", "input", "both"] = "target"
    sample_target_mean: Literal["input", "target"] = "input"
    sample_target_std: Literal["input", "target"] = "input"

    training_norm: Literal["BatchNorm2d", "GroupNorm", "InstanceNorm2d", "LayerNorm"] = "GroupNorm"

    smaatunet_kwargs: dict = field(
        default_factory=lambda: {
            "depth": 5,
            "reduction_ratio": 16,
            "kernels_per_layer": 1,
            "base_channels": 32,
        }
    )

    convnext_kwargs: dict = field(
        default_factory=lambda: {
            "dims": (64, 128, 256, 512),
            "encoder_depths": (3, 3, 9, 3),
            "decoder_depths": (2, 3, 4),
            "drop_path_rate": 0.0,
            "layer_scale_init_value": 1e-6,
            "head_init_scale": 1.0,
        }
    )

    train_fraction: float = 0.85
    accumulate_grad_batches: int = 2

    validation_monitor: ValidationMonitor = "loss"
    validation_monitor_space: ValidationMonitorSpace = "normalized"

    metrics_train: tuple[DeterministicMetric, ...] = DEFAULT_METRICS_TRAIN
    metrics_validation: tuple[EvaluationMetric, ...] = DEFAULT_METRICS_VALIDATION
    metrics_validation_physical: tuple[PhysicalMetric, ...] = DEFAULT_METRICS_VALIDATION_PHYSICAL
    metrics_test: tuple[EvaluationMetric, ...] = DEFAULT_METRICS_TEST

    early_stopping_patience: int = 10

    trainer_precision: TrainerPrecision = "16-mixed"

    @property
    def data_dir(self) -> Path:
        if self.data_root_dir is not None:
            return self.data_root_dir
        return self.root_dir / "data"

    @property
    def download_dir(self) -> Path:
        return self.data_dir / "download"

    @property
    def input_dir(self) -> Path:
        return self.data_dir / "input"

    @property
    def input_clim_dir(self) -> Path:
        return self.data_dir / "climatology"

    @property
    def exp_dir(self) -> Path:
        base = (
            self.exp_root_dir
            if self.exp_root_dir is not None
            else self.root_dir / "experiments"
        )
        return base / self.output_name

    @property
    def output_dir(self) -> Path:
        return self.exp_dir / "output"

    @property
    def output_clim_dir(self) -> Path:
        return self.exp_dir / "climatology"

    @property
    def plot_dir(self) -> Path:
        return (
            self.exp_dir / "plots"
            if self.plot_root_dir is None
            else self.plot_root_dir / self.output_name
        )

    @property
    def profiling_dir(self) -> Path:
        if self.profiling_root_dir is None:
            return self.exp_dir

        return self.profiling_root_dir / self.output_name

    @property
    def config_path(self) -> Path:
        return self.exp_dir / "config.json"

    @property
    def input_fc(self) -> Path:
        return self._find_dataset(self.model_fc, self.var_file_fc)

    @property
    def input_an(self) -> Path:
        return self._find_dataset(self.model_an, self.var_file_an)

    @property
    def output_mlfc_train(self) -> Path:
        return self.output_dir / "train_corrected.zarr"

    @property
    def output_mlfc_val(self) -> Path:
        return self.output_dir / "val_corrected.zarr"

    @property
    def output_mlfc_test(self) -> Path:
        return self.output_dir / "test_corrected.zarr"

    @property
    def input_fc_clim(self) -> Path:
        return self.input_clim_dir / f"{self.model_fc}_{self.var_fc}_train_clim.zarr"

    @property
    def input_an_clim(self) -> Path:
        return self.input_clim_dir / f"{self.model_an}_{self.var_an}_train_clim.zarr"

    @property
    def input_mlfc_clim(self) -> Path:
        return self.output_clim_dir / "train_corrected_clim.zarr"

    @property
    def extra_input_fc(self) -> tuple[Path, ...]:
        return tuple(
            self._find_dataset(self.model_fc, var)
            for var in self.extra_input_variables
        )

    @property
    def output_name_fields(self) -> set[str]:
        """Settings fields already represented in the output name."""

        names = {
            "var_fc",
            "var_an",
            "region_name",
            "target_mode",
            "extra_input_variables",
            "train_subsamples",
            "val_subsamples",
            "climatology_encoding",
            "climatology_error_encoding",
            "temporal_evolution_encoding",
            "ensemble_encoding",
            "spatial_encoding",
            "orography_encoding",
            "input_realization_avg",
            "separate_training_by_init_period",
            "regional_training",
            "channel_representation",
            "lead_period_offset",
            "normalization",
            "normalization_input_mean",
            "normalization_input_std",
            "normalization_target_mean",
            "normalization_target_std",
            "net_name",
            "loss_name",
        }

        if self.target_mode in (
            "anomaly",
            "anomaly_residual",
            "anomaly_residual_realization",
        ):
            names.add("clim_period")

        if self.channel_representation != "init_period":
            names.add("seasonal_encoding")

        if self.regional_training:
            names.update({
                "regional_training_lon_size",
                "regional_training_lat_size",
            })

        if self.normalization_target_mean == "sample":
            names.add("sample_target_mean")

        if self.normalization_target_std == "sample":
            names.add("sample_target_std")

        return names

    @property
    def output_name(self) -> str:
        parts = [
            self.var_fc,
            self.var_an,
            self.region_name,
            f"tr{pd.Timestamp(self.train_start):%Y%m}-{pd.Timestamp(self.train_end):%Y%m}",
            f"va{pd.Timestamp(self.val_start):%Y%m}-{pd.Timestamp(self.val_end):%Y%m}",
            f"te{pd.Timestamp(self.test_start):%Y%m}-{pd.Timestamp(self.test_end):%Y%m}",
            str(self.target_mode),
        ]

        if self.extra_input_variables:
            parts.append(
                "x-" + "-".join(self.extra_input_variables)
            )

        if self.train_subsamples is not None:
            parts.append(f"{self.train_subsamples}s")

        if self.val_subsamples is not None:
            parts.append(f"{self.val_subsamples}s")

        if self.target_mode in (
            "anomaly",
            "anomaly_residual",
            "anomaly_residual_realization",
        ):
            parts.append(f"clim-{self.clim_period}")

        if self.climatology_encoding:
            parts.append("clime")

        if self.climatology_error_encoding:
            parts.append("climerre")

        if self.temporal_evolution_encoding:
            offsets = ",".join(
                f"{offset:+d}"
                for offset in sorted(self.temporal_evolution_encoding)
            )
            parts.append(f"te{offsets}")

        if self.seasonal_encoding and self.channel_representation != "init_period":
            parts.append("se")

        if self.ensemble_encoding:
            parts.append("ee")

        if self.spatial_encoding:
            parts.append("spe")

        if self.orography_encoding:
            parts.append("oroe")

        if self.input_realization_avg:
            parts.append("ensmean")

        if self.separate_training_by_init_period is not None:
            parts.append(f"init-{self.separate_training_by_init_period}")

        if self.regional_training:
            parts.append(
                f"rbox-{self.regional_training_lon_size:g}x"
                f"{self.regional_training_lat_size:g}"
            )

        parts += [
            f"c-{self.channel_representation}",
            f"l{self.lead_period_offset:+d}",
            f"{self.normalization}",
            f"im-{self.normalization_input_mean}",
            f"is-{self.normalization_input_std}",
            f"tm-{self.normalization_target_mean}",
            f"ts-{self.normalization_target_std}",
        ]

        if self.normalization_target_mean == "sample":
            parts.append(f"sm-{self.sample_target_mean}")

        if self.normalization_target_std == "sample":
            parts.append(f"ss-{self.sample_target_std}")

        parts += [
            self.net_name.lower(),
            self.loss_name.lower().replace("loss", ""),
            self.extra_suffix_folder,
        ]

        return "_".join(filter(None, parts))

    @property
    def config_hash(self) -> str:
        payload = self.comparison_key(ignore=CONFIG_COMPARE_IGNORE)
        return hashlib.sha1(payload.encode()).hexdigest()[:6]

    @property
    def seasonal_leadtime_windows(self) -> dict[str, list[int | float]]:
        n = self.seasonal_window_size
        return {
            "-".join(str(lead + self.lead_period_offset) for lead in window): list(window)
            for window in (
                self.leadtimes[i:i + n]
                for i in range(len(self.leadtimes) - n + 1)
            )
        }

    @property
    def extra_net_kwargs(self):
        if self.net_name == "SmaAt_UNet":
            return self.smaatunet_kwargs
        if self.net_name == "ConvNeXtTransformerUNet":
            return self.convnext_kwargs
        raise ValueError(f"Unknown network {self.net_name}")

    @property
    def loss_kwargs_suffix(self) -> str:
        if not self.loss_kwargs:
            return ""

        abbreviations = {
            "spatial_patch_size_degrees": "ps",
            "scales_degrees": "sd",
            "scale_weights": "sw",
            "cvar_fraction": "cf",
            "lambda_cvar": "lc",
            "lambda_degradation": "ld",
            "degradation_fraction": "df",
            "relative_floor_fraction": "rf",
            "lambda_multiscale": "lm",
            "lambda_batch_mean": "lb",
            "pool_stride": "st",
            "delta": "d",
            "patch_reduction": "pr",
            "min_valid_fraction": "mvf",
        }

        excluded = {"eps"}
        parts = []

        for original_key in sorted(self.loss_kwargs):
            if original_key in excluded:
                continue

            value = self.loss_kwargs[original_key]
            key = abbreviations.get(original_key, original_key)

            if isinstance(value, (tuple, list)):
                value = "-".join(
                    f"{item:g}" if isinstance(item, float) else str(item)
                    for item in value
                )
            elif isinstance(value, float):
                value = f"{value:g}"

            parts.append(f"{key}{value}")

        return "_".join(parts)

    @property
    def net_kwargs_suffix(self) -> str:
        abbreviations = {
            "depth": "d",
            "encoder_depths": "ed",
            "decoder_depths": "dd",
            "base_channels": "c",
            "dims": "c",
            "reduction_ratio": "rr",
            "kernels_per_layer": "k",
            "drop_path_rate": "dp",
            "layer_scale_init_value": "ls",

            "transformer_depth": "td",
            "transformer_heads": "th",
            "transformer_mlp_ratio": "tm",
            "transformer_dropout": "tdp",
            "refinement_depth": "rd",
        }

        excluded = {
            "zero_init_output",
            "longitude_padding",
            "layer_scale_init_value",
        }

        key_order = {
            "encoder_depths": 0,
            "decoder_depths": 1,
            "dims": 2,
            "depth": 3,
            "base_channels": 4,
            "reduction_ratio": 5,
            "kernels_per_layer": 6,
            "drop_path_rate": 7,

            "transformer_depth": 8,
            "transformer_heads": 9,
            "transformer_mlp_ratio": 10,
            "transformer_dropout": 11,
            "refinement_depth": 12,
        }

        kwargs = self.extra_net_kwargs
        ordered_keys = sorted(
            kwargs,
            key=lambda key: (key_order.get(key, 100), key),
        )
        parts = []
        for original_key in ordered_keys:
            if original_key in excluded:
                continue
            value = kwargs[original_key]
            key = abbreviations.get(original_key, original_key)
            if isinstance(value, (tuple, list)):
                value = "-".join(map(str, value))
            elif isinstance(value, float):
                value = f"{value:g}"
            parts.append(f"{key}{value}")
        return "_".join(parts)


    @property
    def neural_members(self) -> tuple[tuple[int, int], ...]:
        seeds = (
            self.seed
            if isinstance(self.seed, tuple)
            else (self.seed,)
        )

        return tuple(
            (seed, repeat)
            for seed in seeds
            for repeat in range(self.neural_repeats)
        )


    @property
    def neural_ensemble(self) -> bool:
        return (
            isinstance(self.seed, tuple)
            or self.neural_repeats > 1
        )

    @property
    def validation_monitor_key(self) -> str:
        if self.validation_monitor_space == "physical":
            return f"val_physical_{self.validation_monitor}"

        return f"val_{self.validation_monitor}"

    @property
    def validation_monitor_mode(self) -> Literal["min", "max"]:
        return (
            "max"
            if self.validation_monitor == "tcc"
            else "min"
        )


    def make_dirs(self) -> None:
        for directory in (
            self.exp_dir,
            self.download_dir,
            self.input_dir,
            self.output_dir,
            self.output_clim_dir,
            self.plot_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def save_config(self) -> None:
        config = self.config_dict()
        config["config_hash"] = self.config_hash
        atomic_write_text(
            self.config_path,
            json.dumps(config, indent=4, sort_keys=True, default=str) + "\n",
        )

    def _find_dataset(self, model: str, var: str) -> Path:
        base = self.input_dir / f"{model}_{var}"
        for ext in (".zarr", ".nc"):
            path = base.with_suffix(ext)
            if path.exists():
                return path
        raise FileNotFoundError(f"No dataset found for {base} (.zarr or .nc)")


    @classmethod
    def from_json(cls, path: Path, **overrides) -> "Settings":
        with open(path) as f:
            config = json.load(f)

        config.pop("config_hash", None)
        config.pop("torch_workers", None)  # Runtime setting, no longer scientific.
        if "interpolate_analysis" not in config and "interpolate_analysis" not in overrides:
            raise ValueError("Config must explicitly specify interpolate_analysis; migrate or regenerate it.")

        path_fields = {
            "root_dir",
            "data_root_dir",
            "exp_root_dir",
            "plot_root_dir",
            "profiling_root_dir",
            "orography_path",
        }

        for name in path_fields:
            if config.get(name) is not None:
                config[name] = Path(config[name])

        if "temporal_evolution_encoding" in config:
            config["temporal_evolution_encoding"] = tuple(
                config["temporal_evolution_encoding"]
            )

        if "extra_input_variables" in config:
            config["extra_input_variables"] = tuple(
                config["extra_input_variables"]
            )

        for name in METRIC_SELECTION_FIELDS:
            if isinstance(config.get(name), list):
                config[name] = tuple(config[name])

        if isinstance(config.get("seed"), list):
            config["seed"] = tuple(config["seed"])

        config.update(overrides)
        return cls(**config)


    @classmethod
    def field_names(cls) -> set[str]:
        return {f.name for f in fields(cls)}


    def equals(
        self,
        other: "Settings",
        *,
        ignore: set[str] | None = None,
    ) -> bool:
        return not self.config_differences(
            other,
            ignore=ignore,
        )


    def comparison_key(
        self,
        *,
        ignore: set[str] | None = None,
    ) -> str:
        return json.dumps(self.config_dict(ignore=ignore), sort_keys=True)


    def config_dict(
        self,
        *,
        ignore: set[str] | None = None,
    ) -> dict:
        ignore = ignore or set()

        unknown = ignore - self.field_names()
        if unknown:
            raise ValueError(f"Unknown fields: {unknown}")

        config = asdict(self)

        for key in ignore:
            config.pop(key, None)

        # Round-trip through JSON to normalize tuples, Paths, enums, etc
        return json.loads(
            json.dumps(
                config,
                sort_keys=True,
                default=str,
            )
        )


    def config_differences(
        self,
        other: "Settings",
        *,
        ignore: set[str] | None = None,
    ) -> dict[str, tuple[object, object]]:
        current = self.config_dict(ignore=ignore)
        previous = other.config_dict(ignore=ignore)

        differences = {}

        for key in sorted(current.keys() | previous.keys()):
            old_value = previous.get(key)
            new_value = current.get(key)

            if old_value != new_value:
                differences[key] = (
                    old_value,
                    new_value,
                )

        return differences


    def check_existing_config(
        self,
    ) -> dict[str, tuple[object, object]]:
        if not self.config_path.exists():
            return {}

        previous = Settings.from_json(self.config_path)

        return self.config_differences(
            previous,
            ignore=CONFIG_COMPARE_IGNORE,
        )


    def validate_resolved(self) -> None:
        """Validate settings after experiment-specific fields are resolved"""

        if self.var_fc in self.extra_input_variables:
            raise ValueError(f"extra_input_variables cannot contain var_fc ({self.var_fc!r})")


    @staticmethod
    def validate_metric_selection(
        name: str,
        selection: tuple[str, ...],
        allowed: frozenset[str],
    ) -> None:
        if not isinstance(selection, tuple):
            raise TypeError(f"{name} must be a tuple of metric names")

        if any(not isinstance(metric, str) for metric in selection):
            raise TypeError(f"{name} must contain only metric names (strings)")

        unknown = set(selection) - allowed
        if unknown:
            raise ValueError(f"Unsupported metrics in {name}: {sorted(unknown)}")

        if len(selection) != len(set(selection)):
            raise ValueError(f"{name} cannot contain duplicate metrics")

    def __post_init__(self) -> None:

        # ----------------------------------------------------------
        # Copy mutable fields and normalize enums
        # ----------------------------------------------------------

        # Frozen dataclasses are only shallowly immutable
        for name in (
            "leadtimes",
            "region",
            "loss_kwargs",
            "smaatunet_kwargs",
            "convnext_kwargs",
        ):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))

        object.__setattr__(
            self,
            "leadtime_unit",
            LeadtimeUnit(self.leadtime_unit),
        )

        object.__setattr__(
            self,
            "clim_period",
            ClimPeriod(self.clim_period),
        )

        object.__setattr__(
            self,
            "init_period_dim",
            ClimPeriod(self.init_period_dim),
        )

        if self.separate_training_by_init_period is not None:
            object.__setattr__(
                self,
                "separate_training_by_init_period",
                ClimPeriod(self.separate_training_by_init_period),
            )

        # ----------------------------------------------------------
        # Filesystem paths
        # ----------------------------------------------------------

        if self.root_dir is None:
            missing = [
                name
                for name in (
                    "data_root_dir",
                    "exp_root_dir",
                    "plot_root_dir",
                )
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    "When 'root_dir' is None, the following must be provided: " + ", ".join(f"'{name}'" for name in missing)
                )

        for name in (
            "root_dir",
            "data_root_dir",
            "exp_root_dir",
            "plot_root_dir",
            "profiling_root_dir",
            "orography_path",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Path):
                raise TypeError(f"'{name}' must be a pathlib.Path or None, got {type(value).__name__}")

        # ----------------------------------------------------------
        # Names, input variables and configuration dictionaries
        # ----------------------------------------------------------

        for name in (
            "var_file_fc",
            "var_file_an",
            "var_fc",
            "var_an",
            "model_fc",
            "model_an",
            "region_name",
            "net_name",
            "loss_name",
            "training_norm",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{name}' must be a non-empty string")

        if not isinstance(self.extra_input_variables, tuple):
            raise TypeError("'extra_input_variables' must be a tuple")

        if any(
            not isinstance(var, str) or not var.strip()
            for var in self.extra_input_variables
        ):
            raise ValueError("'extra_input_variables' must contain non-empty strings")

        if len(set(self.extra_input_variables)) != len(self.extra_input_variables):
            raise ValueError("'extra_input_variables' cannot contain duplicates")

        if not isinstance(self.loss_kwargs, dict):
            raise TypeError("'loss_kwargs' must be a dictionary")

        if not isinstance(self.extra_suffix_folder, str):
            raise TypeError("'extra_suffix_folder' must be a string")

        # ----------------------------------------------------------
        # Training, validation and test periods
        # ----------------------------------------------------------

        date_names = (
            "train_start",
            "train_end",
            "val_start",
            "val_end",
            "test_start",
            "test_end",
        )
        dates: dict[str, pd.Timestamp] = {}
        for name in date_names:
            value = getattr(self, name)
            try:
                timestamp = pd.Timestamp(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"'{name}' must be a valid datetime-like value, got {value!r}") from exc
            if pd.isna(timestamp):
                raise ValueError(f"'{name}' cannot be NaT")
            dates[name] = timestamp

        if dates["train_start"] > dates["train_end"]:
            raise ValueError("'train_start' must be before or equal to 'train_end'")
        if dates["val_start"] > dates["val_end"]:
            raise ValueError("'val_start' must be before or equal to 'val_end'")
        if dates["test_start"] > dates["test_end"]:
            raise ValueError("'test_start' must be before or equal to 'test_end'")
        if dates["train_end"] >= dates["val_start"]:
            raise ValueError("Training and validation periods overlap: 'train_end' must be earlier than 'val_start'")
        if dates["val_end"] >= dates["test_start"]:
            raise ValueError("Validation and test periods overlap: 'val_end' must be earlier than 'test_start'")

        # ----------------------------------------------------------
        # Enumerated settings
        # ----------------------------------------------------------

        def check_literal(name: str, literal_type: object) -> None:
            def literal_values(tp: object) -> tuple[object, ...]:
                args = get_args(tp)

                if not args:
                    return (tp,)

                values = []
                for arg in args:
                    values.extend(literal_values(arg))

                return tuple(values)

            value = getattr(self, name)
            allowed = literal_values(literal_type)

            if value not in allowed:
                raise ValueError(f"'{name}' must be one of {allowed}, got {value!r}")

        check_literal("target_mode", TargetMode)
        check_literal("output_realizations", Literal["deterministic", "ensemble"])
        check_literal("split_strategy", SplitStrategy)
        check_literal("normalization", Literal["full", "monthly"])
        check_literal("torch_mask", Literal["target", "input", "both"])
        check_literal("sample_target_mean", Literal["input", "target"])
        check_literal("sample_target_std", Literal["input", "target"])
        check_literal("trainer_precision", TrainerPrecision)

        # ----------------------------------------------------------
        # Leadtimes and seasonal aggregation
        # ----------------------------------------------------------

        if not isinstance(self.lead_period_offset, int):
            raise TypeError("'lead_period_offset' must be an integer")
        if not isinstance(self.leadtimes, list):
            raise TypeError("'leadtimes' must be a list")
        if not self.leadtimes:
            raise ValueError("'leadtimes' cannot be empty")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in self.leadtimes
        ):
            raise TypeError("'leadtimes' must contain integers or floats, excluding bool")
        if any(not math.isfinite(float(value)) for value in self.leadtimes):
            raise ValueError("'leadtimes' must contain only finite values")
        if len(set(self.leadtimes)) != len(self.leadtimes):
            raise ValueError("'leadtimes' cannot contain duplicate values")

        if not isinstance(self.seasonal_window_size, int):
            raise TypeError("'seasonal_window_size' must be an integer")
        if self.seasonal_window_size < 1:
            raise ValueError("'seasonal_window_size' must be at least 1")
        if self.seasonal_window_size > len(self.leadtimes):
            raise ValueError("'seasonal_window_size' cannot exceed the number of 'leadtimes'")

        # ----------------------------------------------------------
        # Neural ensemble and random seeds
        # ----------------------------------------------------------

        if isinstance(self.neural_repeats, bool) or not isinstance(self.neural_repeats, int):
            raise TypeError("'neural_repeats' must be an integer")

        if self.neural_repeats < 1:
            raise ValueError("'neural_repeats' must be at least 1")

        if isinstance(self.seed, tuple):
            if not self.seed:
                raise ValueError("'seed' cannot be an empty tuple")

            if any(
                isinstance(seed, bool) or not isinstance(seed, int)
                for seed in self.seed
            ):
                raise TypeError("'seed' tuple must contain only integers")

            if len(set(self.seed)) != len(self.seed):
                raise ValueError("'seed' values must be unique")

            if any(seed < 0 for seed in self.seed):
                raise ValueError("'seed' values must be non-negative")

        elif isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("'seed' must be an int or tuple of ints")

        elif self.seed < 0:
            raise ValueError("'seed' must be non-negative")

        # ----------------------------------------------------------
        # Spatial domain
        # ----------------------------------------------------------

        if self.region is not None:
            if not isinstance(self.region, dict):
                raise TypeError("'region' must be a dictionary or None")
            allowed_region_keys = {"latitude", "lat", "longitude", "lon"}
            unknown_keys = set(self.region) - allowed_region_keys
            if unknown_keys:
                raise ValueError(f"Unknown 'region' coordinates: {sorted(unknown_keys)}; expected only {sorted(allowed_region_keys)}")
            for coordinate, bounds in self.region.items():
                if (
                    not isinstance(bounds, (tuple, list))
                    or len(bounds) != 2
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        for value in bounds
                    )
                ):
                    raise TypeError(f"'region'[{coordinate!r}] must be a pair of numbers")

                start, end = bounds

                if start == end:
                    raise ValueError(f"'region'[{coordinate!r}] bounds must be different")

                if coordinate in {"latitude", "lat"} and not (
                    -90 <= start <= 90 and -90 <= end <= 90
                ):
                    raise ValueError("Latitude bounds must lie within [-90, 90]")

                if coordinate in {"longitude", "lon"} and not (
                    -360 <= start <= 360 and -360 <= end <= 360
                ):
                    raise ValueError("Longitude bounds must lie within [-360, 360]")

        # ----------------------------------------------------------
        # Normalization availability
        # ----------------------------------------------------------

        if self.normalization == "monthly":
            raise NotImplementedError("Monthly normalization has not yet been migrated")

        # ----------------------------------------------------------
        # Normalization statistics
        # ----------------------------------------------------------

        normalization_fields = (
            "normalization_input_mean",
            "normalization_input_std",
            "normalization_target_mean",
            "normalization_target_std",
        )

        allowed_modes = {"global", "channel", "gridpoint", "sample"}

        for name in normalization_fields:
            value = getattr(self, name)

            if isinstance(value, str):
                if value not in allowed_modes:
                    raise ValueError(f"'{name}': unsupported normalization mode {value!r}")

            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"'{name}' must be a normalization mode or a number")

            elif not math.isfinite(value):
                raise ValueError(f"'{name}' must be finite")

            elif name.endswith("_std") and value <= 0:
                raise ValueError(f"'{name}' must be positive")

        # ----------------------------------------------------------
        # Input encodings and realization representation
        # ----------------------------------------------------------

        offsets = self.temporal_evolution_encoding

        if not isinstance(offsets, tuple):
            raise TypeError("'temporal_evolution_encoding' must be a tuple")

        if any(
            isinstance(offset, bool) or not isinstance(offset, int)
            for offset in offsets
        ):
            raise TypeError("'temporal_evolution_encoding' must contain integers")

        if 0 in offsets:
            raise ValueError("'temporal_evolution_encoding' cannot contain 0: the central forecast is already included")

        if len(offsets) != len(set(offsets)):
            raise ValueError("'temporal_evolution_encoding' cannot contain duplicates")

        if offsets and self.split_strategy == "random":
            raise ValueError("'split_strategy'='random' is incompatible with 'temporal_evolution_encoding'")

        for name in (
            "seasonal_encoding",
            "ensemble_encoding",
            "spatial_encoding",
            "orography_encoding",
            "input_realization_avg",
            "target_realization_avg",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"'{name}' must be a bool")

        if (
            self.output_realizations == "ensemble"
            and self.channel_representation != "realization"
        ):
            raise ValueError("'output_realizations'='ensemble' requires 'channel_representation'='realization'")

        # ----------------------------------------------------------
        # Realization averaging compatibility
        # ----------------------------------------------------------

        if self.input_realization_avg and self.ensemble_encoding:
            raise ValueError("'input_realization_avg' and 'ensemble_encoding' are mutually exclusive")

        if (
            self.input_realization_avg
            and self.target_mode in {
                "residual_realization",
                "anomaly_residual_realization",
            }
        ):
            raise ValueError(
                "'input_realization_avg' requires a deterministic target mode: use 'residual' or 'anomaly_residual'"
            )

        if (
            self.input_realization_avg
            and self.channel_representation == "realization"
        ):
            raise ValueError(
                "'input_realization_avg' is incompatible with 'channel_representation'='realization'; use 'variable'"
            )

        # ----------------------------------------------------------
        # Training parameters
        # ----------------------------------------------------------

        int_fields = (
            "train_subsamples",
            "val_subsamples",
            "batch_size",
            "max_epochs",
            "accumulate_grad_batches",
            "early_stopping_patience",
        )
        for name in int_fields:
            value = getattr(self, name)
            if name in ("train_subsamples", "val_subsamples") and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"'{name}' must be an integer")
            if value <= 0:
                raise ValueError(f"'{name}' must be positive")

        # ----------------------------------------------------------
        # Optimization and numerical settings
        # ----------------------------------------------------------

        if not isinstance(self.interpolate_analysis, bool):
            raise TypeError("'interpolate_analysis' must be a bool")

        for name in ("init_learning_rate", "weight_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"'{name}' must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"'{name}' must be finite")
            if name == "weight_decay":
                if value < 0:
                    raise ValueError("'weight_decay' must be non-negative")
            elif value <= 0:
                raise ValueError(f"'{name}' must be positive")

        if isinstance(self.train_fraction, bool) or not isinstance(self.train_fraction, (int, float)):
            raise TypeError("'train_fraction' must be numeric")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("'train_fraction' must be in (0, 1]")

        if isinstance(self.fill_nan_value, bool) or not isinstance(self.fill_nan_value, (int, float)):
            raise TypeError("'fill_nan_value' must be numeric")
        if not math.isfinite(float(self.fill_nan_value)):
            raise ValueError("'fill_nan_value' must be finite")

        if not isinstance(self.smaatunet_kwargs, dict):
            raise TypeError("'smaatunet_kwargs' must be a dictionary")
        if not isinstance(self.convnext_kwargs, dict):
            raise TypeError("'convnext_kwargs' must be a dictionary")

        # ----------------------------------------------------------
        # Batch grouping
        # ----------------------------------------------------------

        if not isinstance(self.group_batches_by_month, bool):
            raise TypeError("'group_batches_by_month' must be a bool")

        members_per_init = self.group_batches_members_per_init

        if members_per_init is not None:
            if (
                isinstance(members_per_init, bool)
                or not isinstance(members_per_init, int)
            ):
                raise TypeError("'group_batches_members_per_init' must be an integer or None")

            if members_per_init < 2:
                raise ValueError("'group_batches_members_per_init' must be >= 2")

            if self.batch_size % members_per_init != 0:
                raise ValueError("'batch_size' must be divisible by 'group_batches_members_per_init'")

            if self.channel_representation == "realization":
                raise ValueError("'group_batches_members_per_init' requires realizations as samples, not channels")

            if self.input_realization_avg:
                raise ValueError("'group_batches_members_per_init' is incompatible with 'input_realization_avg'=True")

        # ----------------------------------------------------------
        # Ensemble loss compatibility
        # ----------------------------------------------------------

        if self.loss_name in {
            "EmpiricalCRPSLoss",
            "GeoMaskedEnsembleMeanMSELoss",
        }:
            if (
                self.channel_representation != "realization"
                and self.group_batches_members_per_init is None
            ):
                raise ValueError(f"'{self.loss_name}' requires initialization-aware batch grouping or realization-as-channel inputs")

            if (
                self.channel_representation == "realization"
                and self.output_realizations != "ensemble"
            ):
                raise ValueError("'EmpiricalCRPSLoss' requires ensemble outputs when realizations are represented as channels")

            if self.target_mode in {
                "residual_realization",
                "anomaly_residual_realization",
            }:
                if self.channel_representation == "realization":
                    raise ValueError("'EmpiricalCRPSLoss' with realization-specific targets requires realizations as samples")

                if self.target_realization_avg:
                    raise ValueError("'EmpiricalCRPSLoss' with realization-specific targets requires 'target_realization_avg'=False")

            if (
                self.normalization_target_mean == "sample"
                or self.normalization_target_std == "sample"
            ):
                raise ValueError("'EmpiricalCRPSLoss' does not support sample-dependent target normalization")

            if self.torch_mask != "target":
                raise ValueError("'EmpiricalCRPSLoss' requires 'torch_mask'='target'")

        # ----------------------------------------------------------
        # Validation monitoring and metric selection
        # ----------------------------------------------------------

        if self.validation_monitor not in get_args(ValidationMonitor):
            raise ValueError(f"Unsupported 'validation_monitor': {self.validation_monitor!r}")

        if self.validation_monitor_space not in get_args(
            ValidationMonitorSpace
        ):
            raise ValueError(f"Unsupported 'validation_monitor_space': {self.validation_monitor_space!r}")

        if (
            self.validation_monitor_space == "physical"
            and self.validation_monitor not in {
                "rmse",
                "mae",
                "ensemble_rmse",
                "ensemble_crps",
            }
        ):
            raise ValueError("'validation_monitor_space'='physical' requires RMSE, MAE, ensemble RMSE or ensemble CRPS")

        if (
            self.validation_monitor in ENSEMBLE_METRICS
            and self.validation_monitor_space != "physical"
        ):
            raise ValueError("Ensemble validation monitoring requires 'validation_monitor_space'='physical'")

        for name, allowed in (
            ("metrics_train", DETERMINISTIC_METRICS),
            ("metrics_validation", EVALUATION_METRICS),
            ("metrics_validation_physical", PHYSICAL_METRICS),
            ("metrics_test", EVALUATION_METRICS),
        ):
            self.validate_metric_selection(
                name,
                getattr(self, name),
                allowed,
            )

        if self.validation_monitor != "loss":
            name = (
                "metrics_validation_physical"
                if self.validation_monitor_space == "physical"
                else "metrics_validation"
            )

            if self.validation_monitor not in getattr(self, name):
                raise ValueError(f"'validation_monitor'={self.validation_monitor!r} must be included in '{name}'")

        # ----------------------------------------------------------
        # Ensemble validation metrics
        # ----------------------------------------------------------

        if ENSEMBLE_METRICS.intersection(
            self.metrics_validation_physical
        ):
            if self.group_batches_members_per_init is None:
                raise ValueError("Ensemble validation metrics require 'group_batches_members_per_init'")

            if self.channel_representation == "realization":
                raise ValueError("Ensemble validation metrics currently require realizations as samples")

            if self.target_realization_avg and self.target_mode in {
                "residual_realization",
                "anomaly_residual_realization",
            }:
                raise ValueError("Ensemble validation metrics with realization-specific targets require 'target_realization_avg'=False")

from dataclasses import dataclass
from typing import Literal

import os
import torch

from ..profiling import ProfilingMode


@dataclass(frozen=True)
class RuntimeSettings:
    torch_workers: int = 0
    deterministic: bool = False
    cudnn_benchmark: bool = False
    channels_last: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.torch_workers, bool) or not isinstance(self.torch_workers, int):
            raise TypeError("torch_workers must be an integer")
        if self.torch_workers < 0:
            raise ValueError("torch_workers must be non-negative")


@dataclass(frozen=True)
class ExecutionSettings(RuntimeSettings):
    force_retrain: bool = False
    dry_run: bool = False
    profiling_mode: ProfilingMode = "off"
    log_every_n_steps: int = 1
    debug_month_sampler: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.profiling_mode not in ("off", "light", "full"):
            raise ValueError(f"Unsupported profiling mode: {self.profiling_mode!r}")
        if isinstance(self.log_every_n_steps, bool) or not isinstance(self.log_every_n_steps, int):
            raise TypeError("log_every_n_steps must be an integer")
        if self.log_every_n_steps < 1:
            raise ValueError("log_every_n_steps must be positive")


@dataclass(frozen=True)
class InferenceSettings(RuntimeSettings):
    weights: Literal["best", "last"] = "best"
    force_inference: bool = False
    save_normalized_fields: bool = False
    remove_intermediate_predictions: bool = False
    log_monthly: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.weights not in ("best", "last"):
            raise ValueError(f"Unsupported weights: {self.weights!r}")


def configure_runtime(options: RuntimeSettings) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = options.cudnn_benchmark and not options.deterministic
    torch.backends.cudnn.deterministic = options.deterministic
    torch.use_deterministic_algorithms(options.deterministic)


def resolve_accelerator_and_device() -> tuple[str, torch.device]:
    if torch.cuda.is_available():
        return "gpu", torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.device("mps")
    return "cpu", torch.device("cpu")

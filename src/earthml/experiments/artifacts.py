from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..base import Settings, file_lock
from ..neural import NeuralMember, neural_member_suffix


@dataclass(frozen=True)
class ExperimentArtifacts:
    settings: Settings
    exp_name: str
    member: NeuralMember | None = None

    @property
    def exp_dir(self) -> Path:
        return self.settings.exp_dir / self.exp_name

    @property
    def suffix(self) -> str:
        return neural_member_suffix(self.member)

    @property
    def weights_dir(self) -> Path:
        return self.exp_dir / "weights"

    @property
    def checkpoints_dir(self) -> Path:
        return self.exp_dir / "checkpoints"

    @property
    def tensorboard_dir(self) -> Path:
        return (
            self.settings.exp_dir
            / "tensorboard"
            / f"{self.exp_name}{self.suffix}"
        )

    @property
    def weights(self) -> Path:
        return self.weights_dir / f"weights{self.suffix}.ckpt"

    @property
    def last_checkpoint(self) -> Path:
        return self.checkpoints_dir / f"last{self.suffix}.ckpt"

    @property
    def normalize_input(self) -> Path:
        return self.weights_dir / f"normalize_input{self.suffix}.joblib"

    @property
    def normalize_target(self) -> Path:
        return self.weights_dir / f"normalize_target{self.suffix}.joblib"

    @property
    def logs(self) -> Path:
        return self.exp_dir / "logs"

    @property
    def training_recap(self) -> Path:
        return self.logs / f"training_recap{self.suffix}.json"

    @property
    def profiling_dir(self) -> Path:
        s = self.settings
        path = s.profiling_dir / self.exp_name
        return path / "profiling" if s.profiling_root_dir is None else path

    @property
    def lock_path(self) -> Path:
        # Training and inference of the same model use exactly this lock.
        return self.exp_dir / ".locks" / f"task{self.suffix}.lock"

    def lock(self, *, timeout: float | None = None):
        return file_lock(self.lock_path, timeout=timeout)

    @property
    def training_marker(self) -> Path:
        return self.exp_dir / f"training_complete{self.suffix}"

    @property
    def inference_marker(self) -> Path:
        return self.exp_dir / f"inference_complete{self.suffix}"

    def checkpoint(self, weights: Literal["best", "last"]) -> Path:
        if weights == "best":
            return self.weights
        if weights == "last":
            return self.last_checkpoint
        raise ValueError(f"Unsupported weights: {weights!r}")

    def prediction_store(self, partition: Literal["train", "val", "test"]) -> Path:
        return self.exp_dir / f"{partition}_preds{self.suffix}.zarr"

    @property
    def prediction_stores(self) -> tuple[Path, Path, Path]:
        return (
            self.prediction_store("train"),
            self.prediction_store("val"),
            self.prediction_store("test"),
        )

    @property
    def intermediate_prediction_stores(self) -> tuple[Path, ...]:
        return tuple(
            store
            for path in self.prediction_stores
            for store in (
                path,
                normalized_prediction_store(path),
            )
        )

    @property
    def training_artifacts(self) -> tuple[Path, ...]:
        return (self.weights, self.last_checkpoint, self.normalize_input, self.normalize_target)

    def training_is_complete(self) -> bool:
        return self.training_marker.is_file() and all(
            path.is_file() for path in (self.weights, self.normalize_input, self.normalize_target)
        )


def training_marker(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None = None,
) -> Path:
    return ExperimentArtifacts(s, exp_name, member).training_marker


def inference_marker(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None = None,
) -> Path:
    return ExperimentArtifacts(s, exp_name, member).inference_marker


def training_is_complete(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None = None,
) -> bool:
    return ExperimentArtifacts(s, exp_name, member).training_is_complete()


def consolidation_marker(
    s: Settings,
) -> Path:
    return s.exp_dir / "consolidation_complete"


def experiment_stores(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None = None,
) -> tuple[Path, Path, Path]:
    return ExperimentArtifacts(s, exp_name, member).prediction_stores


def normalized_prediction_store(
    path: Path,
) -> Path:
    """Return the normalized counterpart of a physical prediction store"""
    return path.with_name(f"{path.stem}_normalized.zarr")

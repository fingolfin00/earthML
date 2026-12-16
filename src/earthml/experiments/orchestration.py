from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, Literal

from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

from ..base import Settings, ClimPeriod
from ..logging import get_logger
from ..neural import NeuralMember, make_regional_boxes

# ==========================================================
# Ablation configurations
# ==========================================================

def replace_setting(
    s: Settings,
    parameter: str,
    value: Any,
) -> Settings:
    keys = parameter.split(".")

    if not keys or any(not key for key in keys):
        raise ValueError(
            f"Invalid parameter path: {parameter!r}"
        )

    # Top-level Settings field
    if len(keys) == 1:
        if parameter not in Settings.field_names():
            raise KeyError(
                f"Unknown Settings field: {parameter!r}"
            )

        return replace(
            s,
            **{parameter: deepcopy(value)},
        )

    # Nested dictionary field
    parent = keys[0]

    if parent not in Settings.field_names():
        raise KeyError(
            f"Unknown Settings field: {parent!r}"
        )

    nested = deepcopy(getattr(s, parent))
    target = nested

    for key in keys[1:-1]:
        if not isinstance(target, dict) or key not in target:
            raise KeyError(
                f"Unknown nested parameter: {parameter!r}"
            )

        target = target[key]

    final_key = keys[-1]

    if not isinstance(target, dict) or final_key not in target:
        raise KeyError(
            f"Unknown nested parameter: {parameter!r}"
        )

    target[final_key] = deepcopy(value)

    return replace(
        s,
        **{parent: nested},
    )


def format_ablation_value(value: Any) -> str:
    if value is None:
        return "none"

    if isinstance(value, bool):
        return str(value).lower()

    return (
        str(value)
        .replace("/", "_")
        .replace(" ", "_")
        .replace(".", "p")
    )


def generate_ablation_settings(
    base: Settings,
    ablations: Mapping[str, Sequence[Any]],
    mode: Literal["ofat", "grid"] = "ofat",
) -> Iterator[tuple[str, Settings]]:

    if mode == "ofat":
        yield "", base

        for parameter, values in ablations.items():
            for value in values:
                s = replace_setting(
                    base,
                    parameter,
                    value,
                )

                # Avoid duplicating the baseline
                if s.equals(base):
                    continue

                name = (
                    f"{parameter.replace('.', '_')}_"
                    f"{format_ablation_value(value)}"
                )

                yield name, s

    elif mode == "grid":
        parameters = list(ablations)

        for values in product(
            *(ablations[p] for p in parameters)
        ):
            s = base
            name_parts = []

            for parameter, value in zip(
                parameters,
                values,
            ):
                s = replace_setting(
                    s,
                    parameter,
                    value,
                )

                name_parts.append(
                    f"{parameter.replace('.', '_')}_"
                    f"{format_ablation_value(value)}"
                )

            name = "__".join(name_parts)

            yield name, s

    else:
        raise ValueError(
            f"Unsupported ablation mode: {mode!r}"
        )


def finalize_ablation_settings(
    configurations: Iterable[tuple[str, Settings]],
) -> list[tuple[str, Settings]]:
    """Append ablation names to output suffixes and reject path collisions.

    Call once, after generating ablations and adding any manual configurations.
    """
    result = []
    paths = set()

    for name, s in configurations:
        s = replace(
            s,
            extra_suffix_folder=(
                f"{s.extra_suffix_folder}_{name}".strip("_")
                if name
                else s.extra_suffix_folder
            ),
        )

        if s.exp_dir in paths:
            raise ValueError(
                f"Ablation configurations produce duplicate output paths: {s.exp_dir}"
            )

        paths.add(s.exp_dir)
        result.append((name, s))

    return result


# ==========================================================
# Experiment configurations
# ==========================================================

@dataclass(frozen=True)
class ExperimentConfig:
    """Expand a project-specific Settings factory across variables and regions"""

    root: Path
    settings_factory: Callable[[str, str, dict | None], Settings]
    variables: Sequence[str]
    regions: Mapping[str, dict | None]
    ablations: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    ablation_mode: Literal["ofat", "grid"] = "ofat"
    extra_configurations: Callable[[Settings], Iterable[tuple[str, Settings]]] | None = None

    def iter_settings(self) -> Iterator[Settings]:
        logger = get_logger()
        groups = []
        paths = set()

        for region_name, region in self.regions.items():
            for var in self.variables:
                base = self.settings_factory(var, region_name, region)
                configurations = list(generate_ablation_settings(
                    base, self.ablations, mode=self.ablation_mode,
                ))

                if self.extra_configurations is not None:
                    configurations.extend(self.extra_configurations(base))
                configurations = finalize_ablation_settings(configurations)

                for _, s in configurations:
                    if s.exp_dir in paths:
                        raise ValueError(f"Duplicate experiment output path: {s.exp_dir}")
                    paths.add(s.exp_dir)

                groups.append((var, region_name, configurations))

        for var, region_name, configurations in groups:
            total = len(configurations)
            if self.ablations:
                logger.info("Generated %d configurations for variable=%s, region=%s; ablation mode=%s", total, var, region_name, self.ablation_mode)
            for index, (name, s) in enumerate(configurations, start=1):
                logger.print("=" * 80)
                logger.print(f"Variable: {s.var_fc}")
                logger.print(f"Region: {s.region_name}")
                if name:
                    logger.print(f"Ablation: {name}")
                logger.print(f" Configuration {index}/{total}")
                logger.print(f" Output: {s.exp_dir}")
                logger.print("=" * 80)
                yield s


# ==========================================================
# Experiment tasks
# ==========================================================

@dataclass(frozen=True)
class ExperimentSpec:
    leadtime: int | float
    name: str
    region_name: str
    region: dict | None
    init_period: int | None


def experiment_specs(
    s: Settings,
) -> Iterator[ExperimentSpec]:
    """Use exactly the original leadtime / region / month naming convention."""
    region_boxes = (
        make_regional_boxes(
            full_region=s.region,
            lat_size=s.regional_training_lat_size,
            lon_size=s.regional_training_lon_size,
        )
        if s.regional_training else [{s.region_name: s.region}]
    )

    if s.separate_training_by_init_period is None:
        periods = [None]
    elif s.separate_training_by_init_period == ClimPeriod.MONTH:
        periods = list(range(1, 13))
    else:
        raise NotImplementedError("Currently only monthly separate training is supported")

    for lt in s.leadtimes:
        for regional_entry in region_boxes:
            if len(regional_entry) != 1:
                raise ValueError("Each regional entry must contain exactly one region")

            region_name, region = next(iter(regional_entry.items()))

            for period in periods:
                name = f"exp_{lt}_{s.leadtime_unit.value}"

                if period is not None:
                    name += f"_{s.separate_training_by_init_period.value}_{period}"

                if s.regional_training:
                    name += f"_{region_name}"

                yield ExperimentSpec(lt, name, region_name, region, period)


def experiment_members(
    s: Settings,
) -> tuple[NeuralMember | None, ...]:
    return s.neural_members if s.neural_ensemble else (None,)


@dataclass(frozen=True)
class ExperimentTask:
    """
    One independent model fit within a complete scientific configuration.

    The full Settings object is retained for configuration identity and consolidation.
    ExperimentSpec describes the particular dataset partition.
    """
    settings: Settings
    spec: ExperimentSpec
    member: NeuralMember | None


def experiment_tasks(
    configurations: Iterable[Settings],
) -> Iterator[ExperimentTask]:
    """Enumerate tasks in the same order as sequential training.

    This is planning only: no data preparation, training, or filesystem writes.
    """
    for s in configurations:
        members = experiment_members(s)
        for spec in experiment_specs(s):
            for member in members:
                yield ExperimentTask(s, spec, member)

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any, Literal

from ..base import ClimPeriod, Settings
from ..logging import get_logger
from ..neural import NeuralMember, make_regional_boxes

# ==========================================================
# Ablation configurations
# ==========================================================

ABLATION_PARAMETER_ALIASES = {
    "smaatunet_kwargs_base_channels": "width",
    "smaatunet_kwargs_depth": "depth",
    "smaatunet_kwargs_kernels_per_layer": "kpl",
    "smaatunet_kwargs_conv_kernel_size": "ks",
    "smaatunet_kwargs_cbam_kernel_size": "cbamks",
    "smaatunet_kwargs_reduction_ratio": "rr",
    "smaatunet_kwargs_use_cbam": "cbam",
    "smaatunet_kwargs_bilinear": "bilinear",
    "smaatunet_kwargs_use_unet_skip_connections": "skip",
}

AblationConfiguration = (
    tuple[str, Settings]
    | tuple[str, Settings, str | None]
)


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


def ablation_output_suffix(
    base: Settings,
    s: Settings,
) -> str:
    """Describe ablation parameters not represented in the output name"""

    differences = s.config_differences(base)

    represented_fields = s.output_name_fields | {
        "extra_suffix_folder",
    }

    parts = []

    def append_difference(
        parameter: str,
        old_value: Any,
        new_value: Any,
    ) -> None:
        if old_value == new_value:
            return

        if isinstance(old_value, dict) and isinstance(new_value, dict):
            for key in sorted(old_value.keys() | new_value.keys()):
                if key not in new_value:
                    parts.append(
                        f"{parameter}_{key}_removed"
                    )
                    continue

                append_difference(
                    f"{parameter}_{key}",
                    old_value.get(key),
                    new_value[key],
                )

            return

        parameter_name = ABLATION_PARAMETER_ALIASES.get(
            parameter,
            parameter,
        )

        parts.append(
            f"{parameter_name}_{format_ablation_value(new_value)}"
        )

    for parameter, (old_value, new_value) in differences.items():
        if parameter in represented_fields:
            continue

        append_difference(
            parameter,
            old_value,
            new_value,
        )

    return "__".join(parts)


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
                values, strict=False,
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
        raise ValueError(f"Unsupported ablation mode: {mode!r}")


def finalize_ablation_settings(
    base: Settings,
    configurations: Iterable[AblationConfiguration],
) -> list[tuple[str, Settings]]:
    """Finalize ablation output names and reject path collisions."""

    result = []
    paths = set()

    for configuration in configurations:
        if len(configuration) == 2:
            name, s = configuration
            output_suffix = None
        else:
            name, s, output_suffix = configuration

        # Exclude the primary forecast variable from auxiliary inputs
        if s.var_fc in s.extra_input_variables:
            s = replace(
                s,
                extra_input_variables=tuple(
                    var
                    for var in s.extra_input_variables
                    if var != s.var_fc
                ),
            )

        s.validate_resolved()

        # Resolve automatic or explicit output suffix
        if output_suffix is None:
            suffix = ablation_output_suffix(
                base,
                s,
            )
        else:
            if not isinstance(output_suffix, str):
                raise TypeError(
                    "Explicit output suffix must be a string."
                )

            if output_suffix and not re.fullmatch(
                r"[a-zA-Z0-9_-]+",
                output_suffix,
            ):
                raise ValueError(
                    f"Invalid explicit output suffix: {output_suffix!r}"
                )

            suffix = output_suffix

        s = replace(
            s,
            extra_suffix_folder="_".join(
                filter(
                    None,
                    (
                        s.extra_suffix_folder,
                        suffix,
                    ),
                )
            ),
        )

        # Validate filesystem component length
        if len(s.output_name.encode("utf-8")) > 255:
            raise ValueError(
                "Experiment output name exceeds 255 bytes: "
                f"{s.output_name}. "
                "Consider specifying a shorter explicit output_suffix."
            )

        # Reject duplicate output paths
        if s.exp_dir in paths:
            raise ValueError(
                "Ablation configurations produce duplicate "
                f"output paths: {s.exp_dir}"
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
    extra_configurations: Callable[[Settings], Iterable[AblationConfiguration]] | None = None

    def iter_settings(
        self,
        *,
        verbose: bool = False,
    ) -> Iterator[Settings]:

        logger = get_logger()
        groups = []
        paths = set()

        for region_name, region in self.regions.items():
            for var in self.variables:
                base = self.settings_factory(
                    var,
                    region_name,
                    region,
                )

                configurations: list[AblationConfiguration] = list(
                    generate_ablation_settings(
                        base,
                        self.ablations,
                        mode=self.ablation_mode,
                    )
                )

                if self.extra_configurations is not None:
                    configurations.extend(
                        self.extra_configurations(base)
                    )

                configurations = finalize_ablation_settings(
                    base,
                    configurations,
                )

                for _, s in configurations:
                    if s.exp_dir in paths:
                        raise ValueError(
                            f"Duplicate experiment output path: {s.exp_dir}"
                        )

                    paths.add(s.exp_dir)

                groups.append(
                    (var, region_name, configurations)
                )

        for var, region_name, configurations in groups:
            total = len(configurations)

            if verbose:
                logger.info(
                    "Generated %d configurations for "
                    "variable=%s, region=%s; ablation mode=%s",
                    total,
                    var,
                    region_name,
                    self.ablation_mode,
                )

            for index, (name, s) in enumerate(
                configurations,
                start=1,
            ):
                if verbose:
                    logger.info(
                        "Configuration %d/%d | "
                        "variable=%s | region=%s | ablation=%s | output=%s",
                        index,
                        total,
                        s.var_fc,
                        s.region_name,
                        name or "baseline",
                        s.exp_dir,
                    )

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

# ==========================================================
# Task grouping and selection (scheduler independent)
# ==========================================================

ParallelDimension = Literal[
    "configuration", "variable", "region", "leadtime",
    "init_period", "regional_subdivision", "neural_member",
]
TaskKey = tuple[str, NeuralMember | None]
TaskSelection = frozenset[TaskKey]


def validate_task_selection(
    specs: Sequence[ExperimentSpec],
    members: Sequence[NeuralMember | None],
    task_keys: TaskSelection | None,
) -> None:
    """Reject empty, unknown or ambiguous task identities before execution"""
    available = [(spec.name, member) for spec in specs for member in members]
    if not available:
        raise ValueError("No experiments selected")

    if len(set(available)) != len(available):
        raise ValueError("Duplicate task identities in scientific configuration")

    if task_keys is not None:
        if not task_keys:
            raise ValueError("Empty task selection")
        unknown = set(task_keys).difference(available)
        if unknown:
            raise ValueError(f"Unknown task identities: {unknown!r}")


@dataclass(frozen=True)
class ExperimentTaskGroup:
    index: int # one-based, independent of scheduler
    key: tuple[object, ...]
    tasks: tuple[ExperimentTask, ...]

    def iter_configurations(self) -> Iterator[tuple[Settings, TaskSelection]]:
        """Collect selected tasks by configuration, keeping dataset reuse"""
        grouped: dict[Path, tuple[Settings, set[TaskKey]]] = {}

        for task in self.tasks:
            path = task.settings.exp_dir.resolve()
            if path not in grouped:
                grouped[path] = (task.settings, set())
            s, keys = grouped[path]
            if s is not task.settings and not s.equals(task.settings):
                raise ValueError(f"Conflicting configurations at {path}")
            key = (task.spec.name, task.member)
            if key in keys:
                raise ValueError(f"Duplicate task: {path}, {key}")
            keys.add(key)

        for s, keys in grouped.values():
            yield s, frozenset(keys)


def experiment_task_groups(
    configurations: Iterable[Settings],
    parallel_by: Sequence[ParallelDimension] = (),
) -> tuple[ExperimentTaskGroup, ...]:
    """
    Partition every task exactly once; preserve first-occurrence order.

    An empty dimension sequence creates one group with all tasks. Groups
    deliberately retain complete Settings objects, including all leadtimes.
    Membership never depends on completion markers or GPU availability.
    """
    dimensions = tuple(parallel_by)
    allowed = {
        "configuration",
        "variable",
        "region",
        "leadtime",
        "init_period",
        "regional_subdivision",
        "neural_member",
    }

    if len(set(dimensions)) != len(dimensions) or not set(dimensions) <= allowed:
        raise ValueError(f"Invalid parallel dimensions: {dimensions!r}")

    groups: dict[tuple[object, ...], list[ExperimentTask]] = {}
    seen_paths: set[Path] = set()
    for s in configurations:
        path = s.exp_dir.resolve()
        if path in seen_paths:
            raise ValueError(f"Duplicate configuration output path: {path}")

        seen_paths.add(path)
        specs = list(experiment_specs(s))
        members = experiment_members(s)
        validate_task_selection(specs, members, None)

        for spec in specs:
            for member in members:
                task = ExperimentTask(s, spec, member)
                values = {
                    "configuration": str(path),
                    "variable": s.var_fc,
                    "region": s.region_name,
                    "leadtime": (s.leadtime_unit.value, spec.leadtime),
                    "init_period": spec.init_period,
                    "regional_subdivision": spec.region_name if s.regional_training else None,
                    "neural_member": member,
                }
                key = tuple(values[dimension] for dimension in dimensions)
                groups.setdefault(key, []).append(task)

    if not groups:
        raise ValueError("No experiment tasks generated")

    return tuple(
        ExperimentTaskGroup(index, key, tuple(tasks))
        for index, (key, tasks) in enumerate(groups.items(), start=1)
    )


def select_task_group(
    groups: Sequence[ExperimentTaskGroup],
    index: int | None = None,
) -> ExperimentTaskGroup:
    """Require explicit selection when multiple groups exist"""
    if index is None:
        if len(groups) != 1:
            raise ValueError("Multiple task groups: select a one-based group index")
        index = 1

    if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= len(groups):
        raise ValueError(f"Task group index {index!r} outside 1..{len(groups)}")

    return groups[index - 1]

from dataclasses import dataclass

from earthml.base import Settings

from .artifacts import (
    ExperimentArtifacts,
    training_is_complete,
)
from .concurrency import (
    configuration_scope,
    validate_uninitialized_configuration,
)
from .execution import InferenceSettings
from .inference import (
    consolidation_is_complete,
    intermediate_predictions_exist,
    standard_inference_complete,
)
from .orchestration import (
    TaskSelection,
    experiment_members,
    experiment_specs,
    validate_task_selection,
)

# ==========================================================
# Completion state
# ==========================================================

@dataclass(frozen=True)
class ExperimentCompletion:
    tasks: TaskSelection

    training_pending: TaskSelection
    inference_pending: TaskSelection
    inference_blocked: TaskSelection

    consolidated: bool
    cleanup_pending: bool

    @property
    def consolidation_pending(self) -> bool:
        return not self.consolidated or self.cleanup_pending

# ==========================================================
# Completion inspection
# ==========================================================

def inspect_completion(
    s: Settings,
    *,
    options: InferenceSettings | None = None,
    timeout: float | None = 0,
) -> ExperimentCompletion:
    """
    Inspect the current artifacts of one scientific configuration.

    Does not initialize experiments, load datasets, train models,
    generate predictions or remove artifacts.

    Force-execution flags and cross-stage dependencies are handled
    by the workflow planner, not by this function.

    Existing configurations are inspected under an exclusive lease
    to obtain a consistent snapshot.
    """

    if options is None:
        options = InferenceSettings()

    specs = list(experiment_specs(s))
    members = experiment_members(s)

    validate_task_selection(specs, members, None)

    tasks = frozenset(
        (spec.name, member)
        for spec in specs
        for member in members
    )

    # ------------------------------------------------------
    # New configuration
    # ------------------------------------------------------

    if not s.config_path.is_file():
        validate_uninitialized_configuration(s)

        return ExperimentCompletion(
            tasks=tasks,
            training_pending=tasks,
            inference_pending=tasks,
            inference_blocked=tasks,
            consolidated=False,
            cleanup_pending=False,
        )

    # ------------------------------------------------------
    # Existing configuration
    # ------------------------------------------------------

    with configuration_scope(
        s,
        exclusive=True,
        timeout=timeout,
    ):
        consolidated = consolidation_is_complete(
            s,
            options,
        )

        training_pending = set()
        inference_pending = set()
        inference_blocked = set()

        for name, member in tasks:
            key = (name, member)

            artifacts = ExperimentArtifacts(
                s,
                name,
                member,
            )

            trained = training_is_complete(
                s,
                name,
                member,
            )

            if not trained:
                training_pending.add(key)

            # Inference requires completed training and the
            # checkpoint selected by the inference options.
            if (
                not trained
                or not artifacts.checkpoint(options.weights).is_file()
            ):
                inference_blocked.add(key)
                inference_pending.add(key)
                continue

            # Valid consolidated predictions can replace
            # intermediate prediction stores.
            if consolidated:
                continue

            if not standard_inference_complete(
                s,
                name,
                member,
                options,
            ):
                inference_pending.add(key)

        cleanup_pending = (
            options.remove_intermediate_predictions
            and intermediate_predictions_exist(s)
        )

        return ExperimentCompletion(
            tasks=tasks,
            training_pending=frozenset(training_pending),
            inference_pending=frozenset(inference_pending),
            inference_blocked=frozenset(inference_blocked),
            consolidated=consolidated,
            cleanup_pending=cleanup_pending,
        )

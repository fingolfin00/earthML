from typing import Any
from pathlib import Path

from .settings import Settings


def _matches_filter(actual: Any, expected: Any) -> bool:
    if expected is None:
        return True

    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _matches_filter(actual[key], value)
            for key, value in expected.items()
        )

    if isinstance(expected, (set, frozenset)):
        return actual in expected

    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        return tuple(actual) == tuple(expected)

    return actual == expected


def get_experiment_configs(
    experiments_root: str | Path,
    **filters: Any,
) -> list[Settings]:
    unknown = set(filters) - Settings.field_names()
    if unknown:
        raise ValueError(f"Unknown Settings fields: {unknown}")

    config_paths = sorted(Path(experiments_root).rglob("config.json"))

    matching_settings: list[Settings] = []

    for config_path in config_paths:
        s = Settings.from_json(
            config_path,
            root_dir=config_path.parent.parent.parent,
            exp_root_dir=config_path.parent.parent,
        )

        if all(
            _matches_filter(getattr(s, name), expected)
            for name, expected in filters.items()
        ):
            matching_settings.append(s)

    return matching_settings

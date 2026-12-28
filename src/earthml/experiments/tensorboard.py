from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ==========================================================
# TensorBoard scalar histories
# ==========================================================

def read_tensorboard_scalars(
    path: str | Path,
    *,
    tags: Sequence[str] | None = None,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Read scalar histories from a TensorBoard log directory.

    Parameters
    ----------
    path
        TensorBoard log directory or individual event file.
    tags
        Scalar tags to retrieve. If None, retrieve all tags.
    drop_duplicates
        Keep the most recent event for each metric and global step.

    Returns
    -------
    pd.DataFrame
        Scalar histories in long format, with columns for metric,
        step, epoch, wall time and value.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"TensorBoard path does not exist: {path}"
        )

    # Disable reservoir sampling
    accumulator = EventAccumulator(
        str(path),
        size_guidance={"scalars": 0},
    )

    accumulator.Reload()

    available_tags = accumulator.Tags()["scalars"]

    selected_tags = (
        list(available_tags)
        if tags is None
        else [
            tag
            for tag in dict.fromkeys(tags)
            if tag in available_tags
        ]
    )

    # Retrieve the epoch mapping
    epoch_events = (
        accumulator.Scalars("epoch")
        if "epoch" in available_tags
        else []
    )

    epoch_by_step = {
        event.step: event.value
        for event in sorted(
            epoch_events,
            key=lambda event: event.wall_time,
        )
    }

    # ----------------------------------------------------------
    # Retrieve scalar histories
    # ----------------------------------------------------------

    frames = []

    columns = [
        "metric",
        "step",
        "epoch",
        "wall_time",
        "value",
    ]

    for tag in selected_tags:

        events = accumulator.Scalars(tag)

        if not events:
            continue

        frames.append(
            pd.DataFrame(
                {
                    "metric": tag,
                    "step": [
                        event.step
                        for event in events
                    ],
                    "epoch": [
                        epoch_by_step.get(
                            event.step,
                            float("nan"),
                        )
                        for event in events
                    ],
                    "wall_time": [
                        event.wall_time
                        for event in events
                    ],
                    "value": [
                        event.value
                        for event in events
                    ],
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=columns)

    scalars = pd.concat(
        frames,
        ignore_index=True,
    )

    # ----------------------------------------------------------
    # Handle overlapping events
    # ----------------------------------------------------------

    if drop_duplicates:
        scalars = (
            scalars
            .sort_values("wall_time")
            .drop_duplicates(
                subset=["metric", "step"],
                keep="last",
            )
        )

    return (
        scalars
        .sort_values(
            ["metric", "step", "wall_time"]
        )
        .reset_index(drop=True)
    )

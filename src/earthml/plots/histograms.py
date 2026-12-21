from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from .defaults import METRIC_NAMES, MODEL_COLORS
from .utils import convert_to_da_list, get_variable_name

# ==========================================================
# Rank histograms
# ==========================================================

def plot_rank_histogram(
    das: Sequence[xr.DataArray | xr.Dataset],
    *,
    var: str,
    metric: str,
    models: str | Sequence[str],
    start_period: str | int,
    out_file: Path,
    time_range: tuple[str, str],
    rank_dim: str = "rank",
    plot_title: bool = True,
    plot_labels: bool = True,
    variable_name_type: Literal["short", "long"] = "long",
    title_size: float | None = None,
    label_size: float | None = None,
    tick_size: float | None = None,
    dpi: int = 200,
    figsize: tuple[float, float] = (8, 4.8),
) -> None:
    """Plot ensemble rank counts summed over all non-rank dimensions.

    Histograms for multiple models are overlaid on the same axes.
    Counts are not normalized to relative frequencies.
    """

    # ----------------------------------------------------------
    # Inputs
    # ----------------------------------------------------------

    model_list = [models] if isinstance(models, str) else list(models)

    if len(model_list) != len(das):
        raise ValueError(
            "Select the same number of models and DataArrays. "
            f"Got {len(model_list)} models and {len(das)} DataArrays."
        )

    plot_das = convert_to_da_list(das, var)

    for da, model in zip(plot_das, model_list, strict=True):
        if da is None:
            raise ValueError(f"No rank histogram DataArray for model {model!r}.")

        if rank_dim not in da.dims:
            print(f"Skipping rank histogram: no {rank_dim!r} in {da.dims}")
            return

    # ----------------------------------------------------------
    # Rank histograms
    # ----------------------------------------------------------

    fig, ax = plt.subplots(figsize=figsize)

    try:
        for da, model in zip(plot_das, model_list, strict=True):
            if da is None:
                continue

            reduce_dims = [dim for dim in da.dims if dim != rank_dim]

            if reduce_dims:
                da = da.sum(
                    dim=reduce_dims,
                    skipna=True,
                )

            with ProgressBar():
                da = da.compute()

            ax.bar(
                da[rank_dim].values,
                da.values,
                width=0.8,
                color=MODEL_COLORS.get(model),
                alpha=0.6,
                label=model,
            )

        # ----------------------------------------------------------
        # Title and axes
        # ----------------------------------------------------------

        if plot_title:
            start_time = datetime.strptime(time_range[0], "%Y-%m-%d").strftime("%Y")
            end_time = datetime.strptime(time_range[1], "%Y-%m-%d").strftime("%Y")

            variable_name = get_variable_name(var, variable_name_type)
            metric_name = METRIC_NAMES[metric]

            ax.set_title(
                f"{variable_name} \u00b7 {metric_name} \u00b7 "
                f"{start_time}-{end_time} \u00b7 start month={start_period}",
                fontsize=title_size,
            )

        if plot_labels:
            ax.set_xlabel(rank_dim, fontsize=label_size)
            ax.set_ylabel("count", fontsize=label_size)

        ax.tick_params(axis="both", labelsize=tick_size)
        ax.grid(True, alpha=0.3)

        if model_list:
            ax.legend()

        # ----------------------------------------------------------
        # Save
        # ----------------------------------------------------------

        out_file.parent.mkdir(parents=True, exist_ok=True)

        fig.tight_layout()

        fig.savefig(
            out_file,
            dpi=dpi,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

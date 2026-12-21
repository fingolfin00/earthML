from typing import Literal

from ..metrics.definitions import ImprovementUnit

ImprovementRepresentation = (
    ImprovementUnit | Literal["improved_percentage"]
)

PlotMode = Literal[
    "maps",
    "profiles",
    "timeseries",
    "histograms",
    "scalar_diff_scatter",
    "all",
]

FieldModel = Literal[
    "an",
    "fc",
    "clim-fc",
    "mlfc",
]

from dataclasses import fields as dc_fields
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.highlighter import ReprHighlighter
from rich.table import Table as RichTable


class Table:
    """Helper class to create rich Tables from multinested dicts and configs."""

    def __init__(
        self,
        data: Any,
        title: str | None = None,
        params_name: str | None = None,
        twocols: bool = False,
        nested_rows: bool = False,
        max_depth: int = 4,
    ) -> None:
        # Accept ExperimentConfig (dataclass) or dict
        if not isinstance(data, dict) and not is_dataclass(data):
            raise TypeError(
                f"Table expects dict or dataclass; got {type(data).__name__}"
            )

        data = self._to_pretty(
            data,
            max_depth=max_depth,
        )

        if len(data.keys()) == 1:
            assert isinstance(next(iter(data.values())), dict)  # there must be data
            data_name = next(iter(data.keys()))
            data = data[data_name]  # promote first inner dict to actual data
            title = data_name if title is None else title

        has_inner_dicts = self._has_inner_dicts(data)

        highlighter = ReprHighlighter()
        params_name = "params" if params_name is None else params_name

        if nested_rows and has_inner_dicts:
            self.table = RichTable(
                title=title,
                show_header=True,
            )

            self.table.add_column(
                "Section",
                style="magenta",
                no_wrap=True,
            )
            self.table.add_column(
                params_name,
                style="cyan",
                no_wrap=True,
            )
            self.table.add_column(
                "Value",
                justify="right",
            )

            sections = list(data.items())

            for section_index, (section, values) in enumerate(sections):
                if not isinstance(values, dict):
                    self.table.add_row(
                        str(section),
                        "",
                        highlighter(str(values)),
                    )
                    continue

                if section_index > 0:
                    self.table.add_section()

                for metric_index, (metric, value) in enumerate(values.items()):
                    section_label = (
                        str(section)
                        if metric_index == 0
                        else ""
                    )

                    self.table.add_row(
                        section_label,
                        str(metric),
                        highlighter(str(value)),
                    )

            return

        rich_params = {
            "title": title,
            "show_header": bool(has_inner_dicts and title and not twocols),
        }
        self.table = RichTable(**rich_params)

        rowheads = self._get_rowheads(data)  # check only first inner level

        if has_inner_dicts and rowheads and not twocols:
            self.table.add_column(params_name, style="magenta")
            for k in data.keys():
                self.table.add_column(str(k), style="cyan")

            row = {}
            for r in rowheads:
                row[r] = []
                for v in data.values():
                    if isinstance(v, dict):
                        # Align by key instead of by positional index because
                        # sibling dicts can have different lengths/orders.
                        row[r].append(highlighter(str(v[r])) if r in v else "")
                    else:
                        row[r].append("")

            for r in rowheads:
                self.table.add_row(str(r), *row[r])
        else:
            self.table.add_column(title or "config", style="magenta")
            self.table.add_column("", style="cyan")
            for k, v in data.items():
                self.table.add_row(str(k), highlighter(str(v)))

    @staticmethod
    def _callable_label(fn: Any) -> str:
        try:
            name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)
            mod = getattr(fn, "__module__", None)
            return f"{mod}.{name}" if mod else str(name)
        except Exception:
            return repr(fn)

    @classmethod
    def _to_pretty(
        cls,
        obj: Any,
        *,
        max_depth: int,
        _depth: int = 0,
    ) -> Any:
        """Convert arbitrary objects into a compact display-friendly structure."""
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj

        if isinstance(obj, Path):
            return str(obj)

        if isinstance(obj, torch.Tensor):
            if obj.numel() <= 10:
                return obj.detach().cpu().tolist()

            obj_cpu = obj.detach().cpu()

            return {
                "shape": tuple(obj.shape),
                "dtype": str(obj.dtype),
                "min": obj_cpu.min().item(),
                "max": obj_cpu.max().item(),
            }

        if isinstance(obj, np.ndarray):
            if obj.size <= 10:
                return obj.tolist()

            return {
                "shape": obj.shape,
                "dtype": str(obj.dtype),
                "min": obj.min().item(),
                "max": obj.max().item(),
            }

        if _depth >= max_depth:
            return repr(obj)

        if is_dataclass(obj):
            return {
                f.name: cls._to_pretty(
                    getattr(obj, f.name),
                    max_depth=max_depth,
                    _depth=_depth + 1,
                )
                for f in dc_fields(obj)
            }

        if isinstance(obj, dict):
            return {
                str(k): cls._to_pretty(
                    v,
                    max_depth=max_depth,
                    _depth=_depth + 1,
                )
                for k, v in obj.items()
            }

        if isinstance(obj, (list, tuple, set)):
            return [
                cls._to_pretty(
                    v,
                    max_depth=max_depth,
                    _depth=_depth + 1,
                )
                for v in obj
            ]

        if callable(obj):
            return cls._callable_label(obj)

        for attr in ("model_dump", "dict"):
            if hasattr(obj, attr) and callable(getattr(obj, attr)):
                try:
                    return cls._to_pretty(
                        getattr(obj, attr)(),
                        max_depth=max_depth,
                        _depth=_depth + 1,
                    )
                except Exception:
                    continue

        return repr(obj)

    def _has_inner_dicts(self, d: dict) -> bool:
        for v in d.values():
            if isinstance(v, dict) or (
                isinstance(v, (list, tuple))
                and any(
                    isinstance(i, dict) and self._has_inner_dicts(i)
                    for i in v
                )
            ):
                return True

        return False

    def _get_rowheads(
        self,
        d: dict,
        recursive: bool = False,
    ) -> list:
        rowheads = []
        for v in d.values():
            if isinstance(v, dict):
                rowheads.extend(map(str, v.keys()))
                if recursive:
                    rowheads.extend(self._get_rowheads(v, recursive))
        return list(dict.fromkeys(rowheads))

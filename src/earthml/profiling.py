from typing import Any, Literal
from collections.abc import Mapping, Sequence

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import csv
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import psutil

import torch
from lightning.pytorch import Callback
from rich.table import Table

from .logging import get_execution_id, get_logger

# ==========================================================
# Configuration and helpers
# ==========================================================

ProfilingMode = Literal["off", "light", "full"]

_GIB = 1024**3

_RESOURCE_FIELDS = (
    "timestamp", "elapsed_s", "epoch", "process_tree_rss_gib",
    "cpu_cores", "process_count", "gpu_utilization_pct",
    "gpu_memory_utilization_pct", "gpu_used_gib", "gpu_total_gib",
    "gpu_power_w", "gpu_temperature_c",
)

_EPOCH_FIELDS = (
    "epoch", "epoch_s", "train_s", "validation_s", "batches",
    "samples", "samples_per_s", "batches_per_s", "optimizer_steps",
    "resource_samples", "mean_cpu_cores", "peak_sampled_tree_rss_gib",
    "mean_gpu_utilization_pct", "mean_gpu_memory_utilization_pct",
    "peak_sampled_gpu_used_gib", "gpu_total_gib",
    "cuda_peak_allocated_gib", "cuda_peak_reserved_gib",
    "mps_peak_observed_allocated_gib", "mps_peak_observed_driver_gib",
    "profiled_batches",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stat(rows: Sequence[Mapping[str, Any]], key: str, fn: Any) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return float(fn(values)) if values else None


def _batch_size(batch: Any) -> int | None:
    """Use the first batched tensor (EarthML batches start with inputs)."""
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.ndim else None
    if isinstance(batch, Mapping):
        items = batch.values()
    elif isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        items = batch
    else:
        return None
    if items is not None:
        for item in items:
            size = _batch_size(item)
            if size is not None:
                return size
    return None


def _format(value: Any, suffix: str = "", digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def _cuda_selector(device: torch.device) -> str | None:
    """Resolve logical CUDA index to the physical GPU for nvidia-smi.

    Prefer UUID; PCI ordering and numeric CUDA masks need not match SMI
    indices unless CUDA_DEVICE_ORDER=PCI_BUS_ID. Never guess in that case.
    MIG is intentionally unsupported for device-wide utilization sampling.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = visible.split(",") if visible is not None else None
    token = tokens[index].strip() if tokens is not None and index < len(tokens) else None
    if token and token.startswith("MIG-"):
        return None

    props = torch.cuda.get_device_properties(index)
    uuid = getattr(props, "uuid", None)
    if uuid is not None:
        uuid = str(uuid)
        if uuid.startswith("GPU-"):
            return uuid
        if len(uuid) == 36 and uuid.count("-") == 4:
            return "GPU-" + uuid

    if token and token.startswith("GPU-"):
        return token

    pci_bus_id = getattr(props, "pci_bus_id", None)
    if isinstance(pci_bus_id, str) and ":" in pci_bus_id:
        return pci_bus_id

    if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        if token is not None and token.isdigit():
            return token
        if tokens is None:
            return str(index)

    # Do not assume the single visible device is physical GPU 0
    return None

# ==========================================================
# Resource sampling
# ==========================================================

class _ResourceSampler:
    """Background sampler, active only after a training batch has started.

    RSS sums include shared pages; CPU usage is process-tree CPU seconds per
    wall second (one fully occupied logical CPU = 1.0). Short-lived processes
    may be missed. GPU statistics are device-wide, not per-process.
    """

    def __init__(self, *, interval: float, fit_start: float, gpu_selector: str | None):
        self.interval = interval
        self.fit_start = fit_start
        self.gpu_selector = gpu_selector
        self.smi = shutil.which("nvidia-smi") if gpu_selector else None
        self.rows: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._previous_cpu: dict[tuple[int, float], float] = {}
        self._previous_time: float | None = None
        self.errors: set[str] = set()
        self._smi_failed = False

    def _process_stats(self, now: float) -> dict[str, Any]:
        if psutil is None:
            return {}

        root = psutil.Process(os.getpid())
        processes = [root, *root.children(recursive=True)]
        rss = 0
        cpu: dict[tuple[int, float], float] = {}

        for process in processes:
            try:
                with process.oneshot():
                    identity = (process.pid, process.create_time())
                    times = process.cpu_times()
                    memory = process.memory_info().rss
                cpu[identity] = times.user + times.system
                rss += memory
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        cores = None
        if self._previous_time is not None and now > self._previous_time:
            delta = sum(max(0.0, value - self._previous_cpu[key])
                        for key, value in cpu.items() if key in self._previous_cpu)
            cores = delta / (now - self._previous_time)

        self._previous_cpu = cpu
        self._previous_time = now

        return {
            "process_tree_rss_gib": rss / _GIB, "cpu_cores": cores,
            "process_count": len(cpu),
        }

    def _gpu_stats(self) -> dict[str, Any]:
        if not self.smi or self._smi_failed:
            return {}

        fields = (
            "utilization.gpu,"
            "utilization.memory,"
            "memory.used,"
            "memory.total,"
            "power.draw,"
            "temperature.gpu"
        )

        try:
            result = subprocess.run(
                [
                    self.smi,
                    "-i",
                    self.gpu_selector,
                    f"--query-gpu={fields}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )

            lines = result.stdout.strip().splitlines()
            if len(lines) != 1:
                raise ValueError("expected exactly one GPU")

            values = next(csv.reader(lines))
            if len(values) != 6:
                raise ValueError("unexpected nvidia-smi result")

            def number(value: str) -> float | None:
                try:
                    return float(value.strip())
                except ValueError:
                    return None

            util, mem_util, used, total, power, temp = map(number, values)

            return {
                "gpu_utilization_pct": util,
                "gpu_memory_utilization_pct": mem_util,
                "gpu_used_gib": used / 1024 if used is not None else None,
                "gpu_total_gib": total / 1024 if total is not None else None,
                "gpu_power_w": power,
                "gpu_temperature_c": temp,
            }

        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            StopIteration,
        ) as exc:
            self.errors.add(f"GPU resource sampling unavailable: {exc}")
            self._smi_failed = True
            return {}

    def _run(self, epoch: int) -> None:
        while not self._stop.is_set():
            now = time.perf_counter()
            row = {
                "timestamp": _timestamp(),
                "elapsed_s": now - self.fit_start,
                "epoch": epoch,
            }

            try:
                row.update(self._process_stats(now))
            except Exception as exc:
                self.errors.add(f"CPU/RAM resource sampling unavailable: {exc}")

            row.update(self._gpu_stats())

            self.rows.append(row)
            self._stop.wait(max(0.0, self.interval - (time.perf_counter() - now)))

    def start(self, epoch: int) -> None:
        if self._thread is not None:
            return

        self._previous_cpu.clear()
        self._previous_time = None
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(epoch,),
            name="earthml-resource-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None

    def drain(self) -> list[dict[str, Any]]:
        self.stop()
        rows, self.rows = self.rows, []
        return rows

# ==========================================================
# Lightning training profiler
# ==========================================================

class TrainingProfiler(Callback):
    """Optional production or diagnostic profiling of a Lightning fit.

    Parameters
    ----------
    mode : 'off', 'light', or 'full'
        Light records epoch timings and resource samples. Full additionally
        traces a limited number of training batches, after warm-up batches.
    directory : path
        Destination for CSV, JSON, and optional trace files.
    suffix : str
        Optional neural-member suffix, e.g. '_seed42_repeat1'.
    sample_interval : float
        Seconds between resource samples (default 2).
    full_skip_batches, full_active_batches : int
        Skip the first few batches of the first observed epoch, then trace a
        bounded window. The trace ends before validation or at epoch end.
    synchronize_boundaries : bool
        Synchronize CUDA/MPS at train/validation boundaries only, for accurate
        elapsed timing. Set False to measure host-observed timings instead.

    Notes
    -----
    Train throughput counts actual samples (including the last short batch),
    excludes validation, and includes data loading and training loop overhead.
    Epoch timing includes validation and callback overhead up to this callback.
    GPU utilization is sampled, not an operator-level efficiency measurement.
    CUDA peak counters are reset at the beginning of each observed epoch.
    MPS has observed memory samples, not exact allocator high-water marks.
    No training hyperparameters, model weights, RNG state or loss are changed.
    """

    def __init__(
        self,
        mode: ProfilingMode = "light",
        directory: str | Path = "profiling",
        *,
        suffix: str = "",
        sample_interval: float = 2.0,
        full_skip_batches: int = 3,
        full_active_batches: int = 5,
        synchronize_boundaries: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("off", "light", "full"):
            raise ValueError(f"Unsupported profiling mode: {mode!r}")
        if sample_interval <= 0 or full_skip_batches < 0 or full_active_batches < 1:
            raise ValueError("Invalid profiling interval or batch window")
        if any(c in suffix for c in ("/", "\\")):
            raise ValueError("Profiling suffix must not contain path separators")

        self.mode = mode
        self.directory = Path(directory)
        self.suffix = suffix
        self.sample_interval = sample_interval
        self.full_skip_batches = full_skip_batches
        self.full_active_batches = full_active_batches
        self.synchronize_boundaries = synchronize_boundaries
        self._active = False
        self._sampler: _ResourceSampler | None = None
        self._profiler: Any = None
        self._trace_attempted = False
        self._trace_batches = 0
        self._epoch_open = False
        self._rows: list[dict[str, Any]] = []
        self._warnings: set[str] = set()
        self._failed_files: set[Path] = set()

    def _warn(self, message: str) -> None:
        if message not in self._warnings:
            self._warnings.add(message)
            get_logger().warning("Profiling: %s", message)

    def _path(self, name: str, extension: str) -> Path:
        return self.directory / f"{name}{self.suffix}_{self._file_id}.{extension}"

    def _append_csv(
        self,
        name: str,
        fields: Sequence[str],
        rows: Sequence[Mapping[str, Any]],
    ) -> None:
        if not rows:
            return

        path = self._path(name, "csv")
        if path in self._failed_files:
            return
        try:
            header = not path.exists() or path.stat().st_size == 0
            with path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                if header:
                    writer.writeheader()
                writer.writerows(rows)

        except OSError as exc:
            self._failed_files.add(path)
            self._warn(f"cannot write {path}: {exc}")

    def _sync(self) -> None:
        if not self.synchronize_boundaries:
            return

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        elif self._device.type == "mps":
            torch.mps.synchronize()

    def _observe_mps(self) -> None:
        if self._device.type != "mps":
            return

        now = time.perf_counter()
        self._last_mps_sample = now

        try:
            allocated = torch.mps.current_allocated_memory() / _GIB
            driver = torch.mps.driver_allocated_memory() / _GIB
            self._mps_allocated = max(self._mps_allocated or 0.0, allocated)
            self._mps_driver = max(self._mps_driver or 0.0, driver)
        except (AttributeError, RuntimeError) as exc:
            self._warn(f"MPS memory sampling unavailable: {exc}")

    def on_fit_start(
        self,
        trainer: Any,
        pl_module: Any,
    ) -> None:
        if self.mode == "off":
            return

        if trainer.world_size != 1:
            if trainer.is_global_zero:
                self._warn("single-device profiling only; disabled for distributed fit")
            return

        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._warn(f"cannot create output directory: {exc}")
            return

        self._execution_id = get_execution_id()
        self._file_id = self._execution_id

        # A second fit in the same process/directory must not append to an earlier fit's CSV or overwrite its summary
        fit_number = 1
        while any(self.directory.glob(f"*{self.suffix}_{self._file_id}.*")):
            fit_number += 1
            self._file_id = f"{self._execution_id}_fit{fit_number}"

        self._device = torch.device(trainer.strategy.root_device)
        self._fit_start = time.perf_counter()
        self._started_at = _timestamp()
        self._rows.clear()
        self._warnings.clear()
        self._failed_files.clear()
        self._trace_attempted = False
        self._trace_batches = 0
        selector = None
        self._device_name = str(self._device)
        self._device_total_gib = None
        self._mps_recommended_gib = None
        self._precision = str(trainer.precision)
        self._accumulate_grad_batches = trainer.accumulate_grad_batches
        self._torch_threads = torch.get_num_threads()
        self._torch_interop_threads = torch.get_num_interop_threads()

        if self._device.type == "cuda":
            try:
                properties = torch.cuda.get_device_properties(self._device)
                self._device_name = properties.name
                self._device_total_gib = properties.total_memory / _GIB
                selector = _cuda_selector(self._device)
            except (RuntimeError, ValueError, AttributeError) as exc:
                self._warn(f"cannot resolve physical CUDA device: {exc}")
            if selector is None:
                self._warn("physical GPU identity unavailable; skipping device-wide SMI sampling")
            elif not shutil.which("nvidia-smi"):
                self._warn("nvidia-smi unavailable; skipping device-wide GPU sampling")
        elif self._device.type == "mps":
            try:
                self._mps_recommended_gib = torch.mps.recommended_max_memory() / _GIB
            except (AttributeError, RuntimeError):
                pass

        if psutil is None:
            self._warn("psutil not installed; CPU/RAM samples disabled")

        self._sampler = _ResourceSampler(
            interval=self.sample_interval,
            fit_start=self._fit_start,
            gpu_selector=selector,
        )
        self._active = True

        get_logger().info(
            "Training profiling: %s (%s); output: %s",
            self.mode,
            self._device,
            self.directory,
        )

    def on_train_epoch_start(
        self,
        trainer: Any,
        pl_module: Any,
    ) -> None:
        if not self._active:
            return

        self._sync()
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)

        self._epoch_open = True
        self._epoch = int(trainer.current_epoch) + 1
        self._epoch_start = self._segment_start = time.perf_counter()
        self._train_s = self._validation_s = 0.0
        self._validation_start: float | None = None
        self._batches = self._samples = 0
        self._samples_known = True
        self._step_start = int(trainer.global_step)
        self._epoch_trace_batches = 0
        self._mps_allocated = self._mps_driver = None
        self._last_mps_sample = 0.0
        self._observe_mps()

    def _start_trace(self) -> None:
        self._trace_attempted = True
        profiler = None

        try:
            activities = [torch.profiler.ProfilerActivity.CPU]
            supported = torch.profiler.supported_activities()
            if self._device.type == "cuda" and torch.profiler.ProfilerActivity.CUDA in supported:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            elif self._device.type != "cpu":
                self._warn("full trace records CPU activity only for this accelerator/build")
            profiler = torch.profiler.profile(activities=activities)
            profiler.start()
            self._profiler = profiler
        except Exception as exc:
            self._warn(f"cannot start operator trace: {exc}")
            if profiler is not None:
                try:
                    profiler.stop()
                except Exception:
                    pass

    def _stop_trace(self) -> None:
        profiler, self._profiler = self._profiler, None
        if profiler is None:
            return

        try:
            profiler.stop()
            trace_path = self._path("trace", "json")
            profiler.export_chrome_trace(str(trace_path))
            averages = profiler.key_averages()
            table = averages.table(sort_by="self_cpu_time_total", row_limit=40)
            if self._device.type == "cuda":
                try:
                    table += "\n\n" + averages.table(sort_by="self_device_time_total", row_limit=40)
                except (AttributeError, ValueError):
                    pass

            self._path("operators", "txt").write_text(table + "\n", encoding="utf-8")
            get_logger().info(
                "Training operator trace saved: %s (%d batches)",
                trace_path,
                self._trace_batches,
            )

        except Exception as exc:
            self._warn(f"cannot finalize operator trace: {exc}")

    def on_train_batch_start(
        self,
        trainer: Any,
        pl_module: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if not self._active or not self._epoch_open:
            return

        # First batch has been fetched; ordinary DataLoader workers already exist
        if self._sampler is not None:
            self._sampler.start(self._epoch)

        if self.mode == "full" and not self._trace_attempted and batch_idx >= self.full_skip_batches:
            self._start_trace()

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if not self._active or not self._epoch_open:
            return

        self._batches += 1
        size = _batch_size(batch)

        if size is None:
            self._samples_known = False
        else:
            self._samples += size

        if self._device.type == "mps" and time.perf_counter() - self._last_mps_sample >= self.sample_interval:
            self._observe_mps()

        if self._profiler is not None:
            self._trace_batches += 1
            self._epoch_trace_batches += 1

            try:
                self._profiler.step()
            except Exception as exc:
                self._warn(f"operator trace step failed: {exc}")
                self._stop_trace()

            if self._trace_batches >= self.full_active_batches:
                self._stop_trace()

        # Stop before the normal end-of-epoch validation iterator can create DataLoader workers. Avoid leaving our thread alive across epochs
        if self._sampler is not None and batch_idx + 1 >= trainer.num_training_batches:
            self._sampler.stop()

    def on_validation_start(
        self,
        trainer: Any,
        pl_module: Any,
    ) -> None:
        if not self._active or not self._epoch_open or trainer.sanity_checking:
            return

        self._sync()
        self._observe_mps()
        self._stop_trace()

        if self._sampler is not None:
            self._sampler.stop()

        now = time.perf_counter()
        self._train_s += now - self._segment_start
        self._validation_start = now

    def on_validation_end(
        self,
        trainer: Any,
        pl_module: Any,
    ) -> None:
        if not self._active or not self._epoch_open or self._validation_start is None:
            return

        self._sync()
        now = time.perf_counter()

        self._validation_s += now - self._validation_start
        self._validation_start = None
        self._segment_start = now

    def _resource_rows(self) -> list[dict[str, Any]]:
        if self._sampler is None:
            return []

        rows = self._sampler.drain()
        for warning in sorted(self._sampler.errors):
            self._warn(warning)

        self._append_csv("resources", _RESOURCE_FIELDS, rows)

        return rows

    def on_train_epoch_end(
        self,
        trainer: Any,
        pl_module: Any,
    ) -> None:
        if not self._active or not self._epoch_open:
            return

        self._sync()
        now = time.perf_counter()
        self._train_s += now - self._segment_start
        self._observe_mps()

        cuda_allocated = cuda_reserved = None
        if self._device.type == "cuda":
            cuda_allocated = torch.cuda.max_memory_allocated(self._device) / _GIB
            cuda_reserved = torch.cuda.max_memory_reserved(self._device) / _GIB

        self._stop_trace()
        resources = self._resource_rows()
        samples = self._samples if self._samples_known else None

        row = {
            "epoch": self._epoch,
            "epoch_s": now - self._epoch_start,
            "train_s": self._train_s,
            "validation_s": self._validation_s,
            "batches": self._batches,
            "samples": samples,
            "samples_per_s": samples / self._train_s if samples is not None and self._train_s > 0 else None,
            "batches_per_s": self._batches / self._train_s if self._train_s > 0 else None,
            "optimizer_steps": int(trainer.global_step) - self._step_start,
            "resource_samples": len(resources),
            "mean_cpu_cores": _stat(resources, "cpu_cores", mean),
            "peak_sampled_tree_rss_gib": _stat(resources, "process_tree_rss_gib", max),
            "mean_gpu_utilization_pct": _stat(resources, "gpu_utilization_pct", mean),
            "mean_gpu_memory_utilization_pct": _stat(resources, "gpu_memory_utilization_pct", mean),
            "peak_sampled_gpu_used_gib": _stat(resources, "gpu_used_gib", max),
            "gpu_total_gib": self._device_total_gib,
            "cuda_peak_allocated_gib": cuda_allocated, "cuda_peak_reserved_gib": cuda_reserved,
            "mps_peak_observed_allocated_gib": self._mps_allocated,
            "mps_peak_observed_driver_gib": self._mps_driver,
            "profiled_batches": self._epoch_trace_batches,
        }

        self._epoch_open = False
        self._rows.append(row)
        self._append_csv("epochs", _EPOCH_FIELDS, [row])

        get_logger().info(
            "Epoch %d performance: %.2f s total | %.2f s train | %.2f s val | %s | GPU util %s | accelerator allocated %s | RAM RSS %s | CPU %s",
            row["epoch"], row["epoch_s"], row["train_s"], row["validation_s"],
            _format(row["samples_per_s"], " samples/s"),
            _format(row["mean_gpu_utilization_pct"], "%", 1),
            _format(cuda_allocated if cuda_allocated is not None else self._mps_allocated, " GiB"),
            _format(row["peak_sampled_tree_rss_gib"], " GiB"),
            _format(row["mean_cpu_cores"], " cores", 1),
        )
        self._write_summary("running")

    def _write_summary(self, status: str, error: BaseException | None = None) -> None:
        # Exclude first observed epoch (also for resumed training) and traced epochs
        steady = [row for row in self._rows[1:] if row["profiled_batches"] == 0]
        total_samples = sum(row["samples"] for row in steady) if steady and all(
            row["samples"] is not None for row in steady) else None

        total_train_s = sum(row["train_s"] for row in steady)
        summary = {
            "schema_version": 1,
            "execution_id": self._execution_id,
            "fit_id": self._file_id,
            "status": status,
            "mode": self.mode,
            "suffix": self.suffix,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "device": str(self._device),
            "device_name": self._device_name,
            "cuda_total_memory_gib": self._device_total_gib,
            "mps_recommended_memory_gib": self._mps_recommended_gib,
            "torch_version": str(torch.__version__),
            "precision": self._precision,
            "accumulate_grad_batches": self._accumulate_grad_batches,
            "torch_num_threads": self._torch_threads,
            "torch_num_interop_threads": self._torch_interop_threads,
            "lsf_cpu_slots": os.environ.get("LSB_DJOB_NUMPROC"),
            "started_at": self._started_at,
            "updated_at": _timestamp(),
            "fit_elapsed_s": time.perf_counter() - self._fit_start,
            "sample_interval_s": self.sample_interval,
            "synchronize_boundaries": self.synchronize_boundaries,
            "completed_epochs": len(self._rows),
            "steady_state_epochs": len(steady),
            "steady_state_samples_per_s": total_samples / total_train_s
                if total_samples is not None and total_train_s > 0 else None,
            "steady_state_median_epoch_s": _stat(steady, "epoch_s", median),
            "peak_sampled_tree_rss_gib": _stat(self._rows, "peak_sampled_tree_rss_gib", max),
            "cuda_peak_allocated_gib": _stat(self._rows, "cuda_peak_allocated_gib", max),
            "cuda_peak_reserved_gib": _stat(self._rows, "cuda_peak_reserved_gib", max),
            "mps_peak_observed_allocated_gib": _stat(self._rows, "mps_peak_observed_allocated_gib", max),
            "mps_peak_observed_driver_gib": _stat(self._rows, "mps_peak_observed_driver_gib", max),
            "trace_batches": self._trace_batches, "warnings": sorted(self._warnings),
            "error": f"{type(error).__name__}: {error}" if error is not None else None,
            "epochs": self._rows,
        }

        path = self._path("summary", "json")
        if path in self._failed_files:
            return

        temporary = path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(path)
        except (OSError, ValueError) as exc:
            self._failed_files.add(path)
            self._warn(f"cannot write {path}: {exc}")

    def _finish(
        self,
        status: str,
        error: BaseException | None = None,
    ) -> None:
        if not self._active:
            return

        self._active = False
        self._stop_trace()
        self._resource_rows()
        self._write_summary(status, error)

        steady = [row for row in self._rows[1:] if row["profiled_batches"] == 0]
        total_s = sum(row["train_s"] for row in steady)
        throughput = (
            sum(row["samples"] for row in steady) / total_s
            if steady and total_s > 0 and all(row["samples"] is not None for row in steady)
            else None
        )

        table = Table(title="Training performance summary")
        table.add_column("Metric")
        table.add_column("Value", justify="right")

        for label, value in (
            ("Status", status),
            ("Mode", self.mode),
            ("Device", str(self._device)),
            ("Fit elapsed", _format(time.perf_counter() - self._fit_start, " s")),
            ("Completed epochs", str(len(self._rows))),
            ("Steady-state epochs", str(len(steady))),
            ("Steady-state throughput", _format(throughput, " samples/s")),
            ("Median steady-state epoch", _format(_stat(steady, "epoch_s", median), " s")),
            ("Peak sampled process-tree RSS", _format(_stat(self._rows, "peak_sampled_tree_rss_gib", max), " GiB")),
            ("CUDA peak allocated", _format(_stat(self._rows, "cuda_peak_allocated_gib", max), " GiB")),
            ("CUDA peak reserved", _format(_stat(self._rows, "cuda_peak_reserved_gib", max), " GiB")),
            ("MPS peak observed allocated", _format(_stat(self._rows, "mps_peak_observed_allocated_gib", max), " GiB")),
            ("MPS peak observed driver", _format(_stat(self._rows, "mps_peak_observed_driver_gib", max), " GiB")),
        ):
            table.add_row(label, value)

        get_logger().print(table)

    def on_fit_end(
        self,
        trainer: Any,
        pl_module: Any,
    ) -> None:
        self._finish("completed")

    def on_exception(
        self,
        trainer: Any,
        pl_module: Any,
        exception: BaseException,
    ) -> None:
        self._finish("interrupted" if isinstance(exception, KeyboardInterrupt) else "failed", exception)

    def teardown(
        self,
        trainer: Any,
        pl_module: Any,
        stage: str,
    ) -> None:
        if self._active:
            self._finish("incomplete")

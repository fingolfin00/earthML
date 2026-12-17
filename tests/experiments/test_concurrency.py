from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import multiprocessing as mp
import os
import tempfile
import unittest

from earthml.base import Settings
from earthml.base.persistence import atomic_write_text, file_lock
from earthml.experiments.artifacts import ExperimentArtifacts
from earthml.experiments.concurrency import configuration_scope
from earthml.experiments import runner, inference


@dataclass
class FakeSettings:
    exp_dir: Path
    identity: str = "baseline"
    regional_training: bool = False
    separate_training_by_init_period: object = None
    orography_encoding: bool = False
    orography_path: Path | None = None
    sample_target_mean: str = "input"
    sample_target_std: str = "input"
    interpolate_analysis: bool = False

    @property
    def output_dir(self):
        return self.exp_dir / "output"

    @property
    def config_path(self):
        return self.exp_dir / "config.json"

    def make_dirs(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_config(self):
        with (self.exp_dir / "save_count").open("a") as f:
            f.write("save\n")
        atomic_write_text(self.config_path, json.dumps({"identity": self.identity}))

    def check_existing_config(self):
        if not self.config_path.exists():
            return {}
        old = json.loads(self.config_path.read_text())["identity"]
        return {} if old == self.identity else {"identity": (old, self.identity)}


class DummyDataset:
    def __init__(self):
        self.input_ds = SimpleNamespace(close=lambda: None)
        self.target_ds = SimpleNamespace(close=lambda: None)
        self.transform_x = self.transform_y = None


def initialize_worker(s, barrier):
    with configuration_scope(s, initialize=True):
        assert s.config_path.is_file()
        barrier.wait(timeout=45)


def hold_lock(path, shared, entered, release):
    with file_lock(path, shared=shared):
        entered.set()
        if not release.wait(60):
            raise TimeoutError("test release was not signalled")


def hold_config(s, exclusive, entered, release):
    with configuration_scope(s, exclusive=exclusive):
        entered.set()
        if not release.wait(60):
            raise TimeoutError("test release was not signalled")


def hold_task(s, exp_name, entered, release):
    with configuration_scope(s):
        with ExperimentArtifacts(s, exp_name).lock():
            entered.set()
            if not release.wait(60):
                raise TimeoutError("test release was not signalled")


def duplicate_worker(s, barrier):
    a = ExperimentArtifacts(s, "exp_12_hours")

    def make_data(**kwargs):
        # Both processes have passed the first completion check.
        barrier.wait(timeout=45)
        return {
            "train": DummyDataset(), "val": None, "test": DummyDataset(),
            "x_clim": None, "y_clim": None, "source_initialization_times": {},
        }

    def process(**kwargs):
        assert not a.training_marker.exists(), "Duplicate model execution"
        with (s.exp_dir / "runs").open("a") as f:
            f.write("run\n")
        atomic_write_text(a.training_marker, "")

    with configuration_scope(s):
        with (
            patch.object(runner, "resolve_accelerator_and_device", return_value=("cpu", "cpu")),
            patch.object(runner, "dataset_kwargs_from_settings", return_value={}),
            patch.object(runner, "experiment_members", return_value=(None,)),
            patch.object(runner, "experiment_specs", return_value=iter([
                SimpleNamespace(name="exp_12_hours", leadtime=12, region_name="World",
                                region=None, init_period=None),
            ])),
            patch.object(runner, "XarrayDataset", DummyDataset),
            patch.object(runner, "make_leadtime_datasets", side_effect=make_data),
        ):
            runner.run_experiments(
                s,
                is_complete=lambda name, member: a.training_marker.exists(),
                process=process,
            )


def retraining_worker(s, entered, release):
    a = ExperimentArtifacts(s, "exp_12_hours")
    with configuration_scope(s):
        with a.lock():
            a.training_marker.unlink(missing_ok=True)
            entered.set()
            if not release.wait(60):
                raise TimeoutError("test release was not signalled")
            for path in a.training_artifacts:
                atomic_write_text(path, "training artifact")
            atomic_write_text(a.training_marker, "")


def inference_wait_worker(s, started, checked):
    spec = SimpleNamespace(name="exp_12_hours", leadtime=12,
                           region_name="World", region=None, init_period=None)
    original_ready = inference.training_is_complete

    def ready(*args):
        checked.set()
        return original_ready(*args)

    def unexpected_data(**kwargs):
        raise AssertionError("Completed inference should not load data")

    with (
        patch.object(inference, "configure_runtime"),
        patch.object(inference, "logging_scope", return_value=nullcontext()),
        patch.object(inference, "experiment_specs", return_value=[spec]),
        patch.object(inference, "experiment_members", return_value=(None,)),
        patch.object(inference, "training_is_complete", side_effect=ready),
        patch.object(inference, "standard_inference_complete", return_value=True),
        patch.object(runner, "resolve_accelerator_and_device", return_value=("cpu", "cpu")),
        patch.object(runner, "dataset_kwargs_from_settings", return_value={}),
        patch.object(runner, "experiment_specs", return_value=[spec]),
        patch.object(runner, "experiment_members", return_value=(None,)),
        patch.object(runner, "make_leadtime_datasets", side_effect=unexpected_data),
    ):
        started.set()
        inference.infer_standard_setting(s, consolidate=False,
                                         task_keys=frozenset({(spec.name, None)}))


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ctx = mp.get_context(os.environ.get("EARTHML_TEST_START_METHOD", "spawn"))
        self.children = []
        self.addCleanup(self.stop_children)

    def spawn(self, function, *args):
        process = self.ctx.Process(target=function, args=args)
        process.start()
        self.children.append(process)
        return process

    def stop_children(self):
        for process in self.children:
            if process.is_alive():
                process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)

    def finish(self, *processes):
        for process in processes:
            process.join(90)
            self.assertEqual(process.exitcode, 0)

    def settings(self):
        return FakeSettings(self.root / "experiment")

    def test_installed_settings_round_trip(self):
        if Settings is object:
            self.skipTest("Full EarthML package not available in isolated harness")
        s = Settings(root_dir=self.root)
        with configuration_scope(s, initialize=True):
            self.assertTrue(s.config_path.is_file())
            saved = Settings.from_json(s.config_path)
            self.assertEqual(s.config_hash, saved.config_hash)
            self.assertFalse(s.check_existing_config())

    def test_atomic_text_and_failure(self):
        path = self.root / "config.json"
        atomic_write_text(path, '{"value": 1}')
        with patch("earthml.base.persistence.os.replace", side_effect=OSError("test")):
            with self.assertRaises(OSError):
                atomic_write_text(path, '{"value": 2}')
        self.assertEqual(json.loads(path.read_text()), {"value": 1})
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        atomic_write_text(path, '{"value": 3}')
        self.assertEqual(json.loads(path.read_text()), {"value": 3})

    def test_first_configuration_written_once_and_shared(self):
        s = self.settings()
        barrier = self.ctx.Barrier(2)
        a = self.spawn(initialize_worker, s, barrier)
        b = self.spawn(initialize_worker, s, barrier)
        self.finish(a, b)
        self.assertEqual((s.exp_dir / "save_count").read_text(), "save\n")

    def test_config_immutable_and_missing_config_orphans_rejected(self):
        s = self.settings()
        with configuration_scope(s, initialize=True):
            pass
        before = s.config_path.read_bytes()
        s.identity = "different"
        with self.assertRaises(RuntimeError):
            with configuration_scope(s, initialize=True):
                pass
        self.assertEqual(s.config_path.read_bytes(), before)
        s.config_path.unlink()
        (s.exp_dir / "exp_12_hours").mkdir()
        with self.assertRaises(RuntimeError):
            with configuration_scope(s, initialize=True):
                pass
        self.assertFalse(s.config_path.exists())

    def test_independent_tasks_overlap_and_same_task_excluded(self):
        s = self.settings()
        with configuration_scope(s, initialize=True):
            pass
        a_enter, b_enter = self.ctx.Event(), self.ctx.Event()
        release = self.ctx.Event()
        a = self.spawn(hold_task, s, "exp_12_hours", a_enter, release)
        self.assertTrue(a_enter.wait(60))
        b = self.spawn(hold_task, s, "exp_24_hours", b_enter, release)
        self.assertTrue(b_enter.wait(60))
        with self.assertRaises(TimeoutError):
            with ExperimentArtifacts(s, "exp_12_hours").lock(timeout=0):
                pass
        release.set()
        self.finish(a, b)
        with ExperimentArtifacts(s, "exp_12_hours").lock(timeout=0):
            pass

    def test_duplicate_runner_callback_skipped_under_lock(self):
        s = self.settings()
        with configuration_scope(s, initialize=True):
            pass
        barrier = self.ctx.Barrier(2)
        a = self.spawn(duplicate_worker, s, barrier)
        b = self.spawn(duplicate_worker, s, barrier)
        self.finish(a, b)
        self.assertEqual((s.exp_dir / "runs").read_text(), "run\n")

    def test_inference_waits_for_active_training_before_reading_marker(self):
        s = self.settings()
        with configuration_scope(s, initialize=True):
            pass
        a = ExperimentArtifacts(s, "exp_12_hours")
        atomic_write_text(a.training_marker, "old marker")
        entered, release = self.ctx.Event(), self.ctx.Event()
        started, checked = self.ctx.Event(), self.ctx.Event()
        writer = self.spawn(retraining_worker, s, entered, release)
        self.assertTrue(entered.wait(60))
        self.assertFalse(a.training_marker.exists())
        reader = self.spawn(inference_wait_worker, s, started, checked)
        self.assertTrue(started.wait(60))
        try:
            self.assertFalse(checked.wait(0.5))
        finally:
            release.set()
        self.assertTrue(checked.wait(60))
        self.finish(writer, reader)
        self.assertTrue(a.training_is_complete())

    def test_reused_datasets_reset_between_members(self):
        s = self.settings()
        calls = []

        def process(**kwargs):
            ds = kwargs["train_dataset"]
            self.assertIsNone(ds.transform_x)
            self.assertIsNone(ds.transform_y)
            ds.transform_x = ds.transform_y = object()
            calls.append(kwargs["member"])

        with configuration_scope(s, initialize=True):
            with (
                patch.object(runner, "resolve_accelerator_and_device", return_value=("cpu", "cpu")),
                patch.object(runner, "dataset_kwargs_from_settings", return_value={}),
                patch.object(runner, "experiment_members", return_value=((41, 1), (42, 1))),
                patch.object(runner, "experiment_specs", return_value=iter([
                    SimpleNamespace(name="exp_12_hours", leadtime=12, region_name="World",
                                    region=None, init_period=None),
                ])),
                patch.object(runner, "XarrayDataset", DummyDataset),
                patch.object(runner, "make_leadtime_datasets", return_value={
                    "train": DummyDataset(), "val": None, "test": DummyDataset(),
                    "x_clim": None, "y_clim": None, "source_initialization_times": {},
                }) as make_data,
            ):
                runner.run_experiments(s, is_complete=lambda name, member: False, process=process)
                self.assertEqual(make_data.call_count, 1)

        self.assertEqual(calls, [(41, 1), (42, 1)])

    def test_consolidation_excludes_task_leases(self):
        s = self.settings()
        with configuration_scope(s, initialize=True):
            pass
        shared_enter, exclusive_enter = self.ctx.Event(), self.ctx.Event()
        shared_release, exclusive_release = self.ctx.Event(), self.ctx.Event()
        a = self.spawn(hold_config, s, False, shared_enter, shared_release)
        self.assertTrue(shared_enter.wait(60))
        b = self.spawn(hold_config, s, True, exclusive_enter, exclusive_release)
        self.assertFalse(exclusive_enter.wait(0.3))
        shared_release.set()
        self.assertTrue(exclusive_enter.wait(60))
        with self.assertRaises(TimeoutError):
            with file_lock(s.exp_dir / ".locks" / "configuration.lock", shared=True, timeout=0):
                pass
        exclusive_release.set()
        self.finish(a, b)

    def test_process_death_releases_lock(self):
        path = self.root / "test.lock"
        entered, release = self.ctx.Event(), self.ctx.Event()
        child = self.spawn(hold_lock, path, False, entered, release)
        self.assertTrue(entered.wait(60))
        child.kill()
        child.join(10)
        self.assertFalse(child.is_alive())
        self.assertTrue(path.exists())
        with file_lock(path, timeout=2):
            pass

    def test_nested_lock_rejected_without_releasing_outer(self):
        path = self.root / "test.lock"
        with file_lock(path):
            alias = self.root / "alias.lock"
            alias.symlink_to(path)
            with self.assertRaises(RuntimeError):
                with file_lock(alias, timeout=0):
                    pass
            entered, release = self.ctx.Event(), self.ctx.Event()
            child = self.spawn(hold_lock, path, False, entered, release)
            self.assertFalse(entered.wait(0.5))
        self.assertTrue(entered.wait(60))
        release.set()
        self.finish(child)

    def test_exception_releases_lock(self):
        path = self.root / "test.lock"
        with self.assertRaises(ValueError):
            with file_lock(path):
                raise ValueError("test")
        with file_lock(path, timeout=0):
            pass


if __name__ == "__main__":
    unittest.main(verbosity=2)

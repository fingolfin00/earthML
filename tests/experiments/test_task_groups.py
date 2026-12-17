from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from earthml.base import ClimPeriod
from earthml.base.persistence import file_lock
from earthml.experiments import orchestration, runner, inference, training
from earthml.experiments.artifacts import ExperimentArtifacts
from earthml.experiments.execution import ExecutionSettings, InferenceSettings


@dataclass(frozen=True)
class FakeSettings:
    exp_dir: Path
    var_fc: str = "t2m"
    region_name: str = "World"
    region: dict | None = None
    leadtimes: tuple[int | float, ...] = (12, 24, 36)
    leadtime_unit: object = None
    separate_training_by_init_period: object = None
    regional_training: bool = False
    regional_training_lat_size: int = 30
    regional_training_lon_size: int = 30
    neural_ensemble: bool = True
    neural_members: tuple = ((41, 1), (42, 1))
    orography_encoding: bool = False
    orography_path: Path | None = None
    sample_target_mean: str = "input"
    sample_target_std: str = "input"
    interpolate_analysis: bool = False
    train_subsamples: int | None = None
    config_hash: str = "test-hash"

    @property
    def output_name(self):
        return self.exp_dir.name

    def check_existing_config(self):
        return {}


class DummyDataset:
    def __init__(self):
        self.input_ds = SimpleNamespace(close=lambda: None)
        self.target_ds = SimpleNamespace(close=lambda: None)
        self.transform_x = self.transform_y = None


def make_data(**kwargs):
    return {
        "train": DummyDataset(), "val": None, "test": DummyDataset(),
        "x_clim": None, "y_clim": None, "source_initialization_times": {},
    }


class TaskGroupsTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = FakeSettings(self.root / "a", leadtime_unit=SimpleNamespace(value="hours"))
        self.b = replace(self.a, exp_dir=self.root / "b", var_fc="mslp")

    def test_partition_and_order(self):
        groups = orchestration.experiment_task_groups([self.a, self.b], ("configuration", "leadtime"))
        self.assertEqual(len(groups), 6)
        self.assertEqual([g.index for g in groups], list(range(1, 7)))
        self.assertTrue(all(len(g.tasks) == 2 for g in groups))
        self.assertEqual([task for g in groups for task in g.tasks], list(orchestration.experiment_tasks([self.a, self.b])))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_group_across_configurations(self):
        groups = orchestration.experiment_task_groups([self.a, self.b], ("leadtime",))
        self.assertEqual(len(groups), 3)
        selected = list(groups[1].iter_configurations())
        self.assertEqual(len(selected), 2)
        self.assertIs(selected[0][0], self.a)
        self.assertIs(selected[1][0], self.b)
        self.assertEqual(selected[0][0].leadtimes, (12, 24, 36))
        self.assertEqual(selected[0][0].config_hash, "test-hash")
        self.assertEqual(selected[0][1], frozenset({("exp_24_hours", (41, 1)), ("exp_24_hours", (42, 1))}))

    def test_sequential(self):
        groups = orchestration.experiment_task_groups([self.a, self.b])
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0].tasks), 12)
        self.assertIs(orchestration.select_task_group(groups), groups[0])
        self.assertEqual(len(list(groups[0].iter_configurations())), 2)

    def test_all_dimensions(self):
        s = replace(self.a, separate_training_by_init_period=ClimPeriod.MONTH, regional_training=True)
        with patch.object(orchestration, "make_regional_boxes", return_value=[{"west": None}, {"east": None}]):
            groups = orchestration.experiment_task_groups([s], ("configuration", "leadtime", "init_period", "regional_subdivision", "neural_member"))
            self.assertEqual(len(groups), 3 * 12 * 2 * 2)
            self.assertTrue(all(len(g.tasks) == 1 for g in groups))
        for dimension in ("variable", "region"):
            with self.subTest(dimension=dimension):
                b = replace(self.b, region_name="ConUS")
                self.assertEqual(len(orchestration.experiment_task_groups([self.a, b], (dimension,))), 2)

    def test_leadtime_units_and_fractional_values(self):
        a = replace(self.a, leadtimes=(1, 1.5))
        b = replace(self.b, leadtimes=(1, 1.5), leadtime_unit=SimpleNamespace(value="months"))
        groups = orchestration.experiment_task_groups([a, b], ("leadtime",))
        self.assertEqual(len(groups), 4)
        self.assertEqual(groups[1].key, (("hours", 1.5),))
        self.assertEqual(groups[3].tasks[0].spec.name, "exp_1.5_months")

    def test_invalid_plans(self):
        for dims in (("unknown",), ("leadtime", "leadtime")):
            with self.assertRaises(ValueError):
                orchestration.experiment_task_groups([self.a], dims)
        with self.assertRaises(ValueError):
            orchestration.experiment_task_groups([])
        with self.assertRaises(ValueError):
            orchestration.experiment_task_groups([self.a, self.a])
        with self.assertRaises(ValueError):
            orchestration.experiment_task_groups([replace(self.a, leadtimes=(12, 12))])
        groups = orchestration.experiment_task_groups([self.a], ("leadtime",))
        for index in (None, 0, 4, -1, True):
            with self.assertRaises(ValueError):
                orchestration.select_task_group(groups, index)

    def test_runner_filters_before_loading_and_reuses_data(self):
        keys = frozenset({("exp_24_hours", (41, 1)), ("exp_24_hours", (42, 1)), ("exp_36_hours", (42, 1))})
        calls, checked = [], []
        def process(**kwargs):
            self.assertIs(kwargs["s"], self.a)
            dataset = kwargs["train_dataset"]
            self.assertIsNone(dataset.transform_x)
            dataset.transform_x = object()
            calls.append((kwargs["exp_name"], kwargs["member"], kwargs["exp_ratio"]))
        def complete(name, member):
            # Both preliminary and final checks must hold the task lock.
            with self.assertRaises(RuntimeError):
                with ExperimentArtifacts(self.a, name, member).lock(timeout=0):
                    pass
            checked.append((name, member))
            return False
        with (
            file_lock(self.a.exp_dir / ".locks" / "configuration.lock", shared=True),
            patch.object(runner, "resolve_accelerator_and_device", return_value=("cpu", "cpu")),
            patch.object(runner, "dataset_kwargs_from_settings", return_value={}),
            patch.object(runner, "XarrayDataset", DummyDataset),
            patch.object(runner, "make_leadtime_datasets", side_effect=make_data) as load,
        ):
            runner.run_experiments(self.a, task_keys=keys, is_complete=complete, process=process)
            self.assertEqual([c.kwargs["leadtime"] for c in load.call_args_list], [24, 36])
        self.assertEqual(set(checked), keys)
        self.assertEqual(calls, [("exp_24_hours", (41, 1), (2, 3)), ("exp_24_hours", (42, 1), (2, 3)), ("exp_36_hours", (42, 1), (3, 3))])

    def test_runner_completed_and_invalid_selections_do_not_load(self):
        def complete(name, member):
            with self.assertRaises(RuntimeError):
                with ExperimentArtifacts(self.a, name, member).lock(timeout=0):
                    pass
            return True

        with (
            file_lock(self.a.exp_dir / ".locks" / "configuration.lock", shared=True),
            patch.object(runner, "resolve_accelerator_and_device", return_value=("cpu", "cpu")),
            patch.object(runner, "dataset_kwargs_from_settings", return_value={}),
            patch.object(runner, "make_leadtime_datasets") as load,
        ):
            runner.run_experiments(self.a, task_keys=frozenset({("exp_12_hours", (41, 1))}), is_complete=complete, process=lambda **kw: self.fail("unexpected processing"))
            for keys in (frozenset(), frozenset({("exp_99_hours", None)})):
                with self.assertRaises(ValueError):
                    runner.run_experiments(self.a, task_keys=keys, is_complete=lambda *a: False, process=lambda **kw: self.fail("unexpected processing"))
            load.assert_not_called()

    def test_training_passes_selection_and_dry_run_does_not_write(self):
        keys = frozenset({("exp_24_hours", (41, 1))})
        training.train(self.a, execution=ExecutionSettings(dry_run=True), task_keys=keys)
        self.assertEqual(list(self.root.iterdir()), [])
        with (
            patch.object(training, "configure_runtime"),
            patch.object(training, "logging_scope", return_value=nullcontext()),
            patch.object(training, "configuration_scope", return_value=nullcontext()),
            patch.object(training, "run_experiments") as dispatch,
        ):
            training.train(self.a, task_keys=keys)
            self.assertIs(dispatch.call_args.args[0], self.a)
            self.assertEqual(dispatch.call_args.kwargs["task_keys"], keys)

    def test_inference_validation_only_selected_and_no_consolidation(self):
        keys = frozenset({("exp_24_hours", (41, 1))})
        with self.assertRaises(ValueError):
            inference.infer_standard_setting(self.a, task_keys=keys)

        def ready(s, name, member):
            # Inference readiness must be read while the task is locked.
            with self.assertRaises(RuntimeError):
                with ExperimentArtifacts(s, name, member).lock(timeout=0):
                    pass
            return True

        with (
            patch.object(inference, "configure_runtime"),
            patch.object(inference, "logging_scope", return_value=nullcontext()),
            patch.object(inference, "configuration_scope", return_value=file_lock(self.a.exp_dir / ".locks" / "configuration.lock", shared=True)),
            patch.object(inference, "training_is_complete", side_effect=ready) as check,
            patch.object(inference, "standard_checkpoint", return_value=SimpleNamespace(is_file=lambda: True)),
            patch.object(inference, "standard_inference_complete", return_value=True) as complete,
            patch.object(runner, "resolve_accelerator_and_device", return_value=("cpu", "cpu")),
            patch.object(runner, "dataset_kwargs_from_settings", return_value={}),
            patch.object(runner, "make_leadtime_datasets") as load,
            patch.object(inference, "consolidate_setting") as combine,
        ):
            inference.infer_standard_setting(self.a, task_keys=keys, consolidate=False)
            check.assert_called_once_with(self.a, "exp_24_hours", (41, 1))
            complete.assert_called_once()
            load.assert_not_called()
            combine.assert_not_called()

    def test_force_inference_still_validates_training_before_loading(self):
        keys = frozenset({("exp_24_hours", (41, 1))})
        with (
            patch.object(inference, "configure_runtime"),
            patch.object(inference, "logging_scope", return_value=nullcontext()),
            patch.object(inference, "configuration_scope", return_value=file_lock(self.a.exp_dir / ".locks" / "configuration.lock", shared=True)),
            patch.object(inference, "training_is_complete", return_value=False) as ready,
            patch.object(runner, "resolve_accelerator_and_device", return_value=("cpu", "cpu")),
            patch.object(runner, "dataset_kwargs_from_settings", return_value={}),
            patch.object(runner, "make_leadtime_datasets") as load,
        ):
            with self.assertRaisesRegex(RuntimeError, "Training is incomplete"):
                inference.infer_standard_setting(
                    self.a, task_keys=keys, consolidate=False,
                    options=InferenceSettings(force_inference=True),
                )
            ready.assert_called_once_with(self.a, "exp_24_hours", (41, 1))
            load.assert_not_called()


if __name__ == "__main__":
    main(verbosity=2)

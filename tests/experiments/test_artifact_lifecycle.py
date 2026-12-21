from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

from earthml.base.persistence import atomic_write_text, file_lock
from earthml.experiments import inference, training
from earthml.experiments.artifacts import (
    ExperimentArtifacts, consolidation_marker, normalized_prediction_store,
)
from earthml.experiments.execution import ExecutionSettings, InferenceSettings


class ArtifactLifecycleTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = SimpleNamespace(
            exp_dir=self.root / "experiment",
            output_dir=self.root / "experiment" / "output",
            profiling_dir=self.root / "profiling", profiling_root_dir=None,
            output_name="experiment", config_hash="test-config", interpolate_analysis=False,
            normalization="full", normalization_input_mean="channel",
            normalization_input_std="channel", normalization_target_mean="0",
            normalization_target_std="channel", sample_target_mean="input",
            sample_target_std="input", seed=42, neural_members=((42, 0),),
            target_mode="residual", loss_name="GeoMaskedMSELoss", net_name="SmaAt_UNet",
            init_learning_rate=0.001, weight_decay=0.0, batch_size=2,
            accumulate_grad_batches=1, max_epochs=2, early_stopping_patience=1,
            trainer_precision="32-true", seasonal_encoding=False,
            temporal_evolution_encoding=(), train_fraction=0.8,
            split_strategy="explicit", shuffle_train_batch=True,
            train_subsamples=None, val_subsamples=None,
        )
        self.a = ExperimentArtifacts(self.s, "exp_12_hours")
        self.lease = self.s.exp_dir / ".locks" / "configuration.lock"
        self.s.output_dir.mkdir(parents=True)
        self.dataset = Mock()
        # Only coordinate access is required by the mocked training/inference code.
        class TargetDS(dict):
            pass
        target = TargetDS(latitude=SimpleNamespace(values=[0.0]))
        target.earthml = SimpleNamespace(guessed_dims=SimpleNamespace(latitude="latitude"))
        self.dataset.target_ds = target

    def write_training_artifacts(self):
        for path in self.a.training_artifacts:
            atomic_write_text(path, f"original {path.name}")

    def run_train(self, *, force=False, fail_load=False):
        """Run the actual training control flow with a mocked Lightning fit."""
        a, s = self.a, self.s
        dm = Mock(train_dataset=self.dataset, val_dataset=None)
        trainer = Mock(
            current_epoch=1,
            early_stopping_callback=SimpleNamespace(
                best_score=0.1,
                stopped_epoch=0,
            ),
        )
        loaded = (object(), object())

        def fit_normalizer(dataset, *, dim, filepath):
            atomic_write_text(filepath, f"fresh {dim}")
            return object()

        def load_normalizer(path):
            if fail_load:
                raise ValueError("corrupt normalizer")
            return loaded[0 if path == a.normalize_input else 1]

        def fit_model(model, *, datamodule, ckpt_path):
            if ckpt_path is None:
                self.assertFalse(a.weights.exists(), "Old best checkpoint survived fresh start")
                self.assertFalse(a.last_checkpoint.exists(), "Old resume checkpoint survived fresh start")
                self.assertEqual(a.normalize_input.read_text(), "fresh x")
                self.assertEqual(a.normalize_target.read_text(), "fresh y")
            else:
                self.assertEqual(ckpt_path, str(a.last_checkpoint))
                self.assertIs(datamodule.train_dataset.transform_x, loaded[0])
                self.assertIs(datamodule.train_dataset.transform_y, loaded[1])
            atomic_write_text(a.weights, "new best")
            atomic_write_text(a.last_checkpoint, "new last")

        trainer.fit.side_effect = fit_model
        with (
            file_lock(self.lease, shared=True), a.lock(),
            patch.object(training, "logging_scope", return_value=nullcontext()),
            patch.object(training.L, "seed_everything"),
            patch.object(training, "TensorBoardLogger"),
            patch.object(training.torch, "as_tensor"),
            patch.object(training, "make_net_kwargs", return_value={}),
            patch.object(training, "build_net"),
            patch.object(training, "SplitDataModule", return_value=dm),
            patch.object(training, "Normalize") as normalize,
            patch.object(training, "training_recap", return_value=SimpleNamespace(full={})),
            patch.object(training, "print_training_recap"),
            patch.object(training, "TrainingProfiler"),
            patch.object(training, "init_callbacks", return_value=[]),
            patch.object(training.L, "Trainer", return_value=trainer),
        ):
            normalize.return_value.fit.side_effect = fit_normalizer
            normalize.load.side_effect = load_normalizer
            self.normalize = normalize
            self.trainer = trainer
            training._core_train(
                s=s, exp_name=a.exp_name, region_name="World", exp_ratio=(1, 1),
                train_dataset=self.dataset, val_dataset=None, test_dataset=self.dataset,
                x_clim=None, y_clim=None, source_initialization_times={},
                execution=ExecutionSettings(force_retrain=force),
                device=SimpleNamespace(type="cpu"), accelerator="cpu", leadtime=12,
            )

    def test_resume_keeps_exact_fitted_normalizers(self):
        self.write_training_artifacts()
        a = self.a
        paths = (a.normalize_input, a.normalize_target)
        before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
        atomic_write_text(a.inference_marker, "old")
        atomic_write_text(consolidation_marker(self.s), "old")
        self.run_train()
        self.normalize.assert_not_called()
        self.assertEqual([c.args[0] for c in self.normalize.load.call_args_list], list(paths))
        self.assertEqual([(p.read_bytes(), p.stat().st_mtime_ns) for p in paths], before)
        self.assertEqual(self.trainer.fit.call_args.kwargs["ckpt_path"], str(a.last_checkpoint))
        self.assertTrue(a.training_is_complete())
        self.assertFalse(a.inference_marker.exists())
        self.assertFalse(consolidation_marker(self.s).exists())

    def test_missing_normalizer_fails_without_refit(self):
        self.write_training_artifacts()
        self.a.normalize_target.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Cannot resume training"):
            self.run_train()
        self.normalize.assert_not_called()
        self.normalize.load.assert_not_called()
        self.trainer.fit.assert_not_called()
        self.assertTrue(self.a.last_checkpoint.is_file())
        self.assertFalse(self.a.training_marker.exists())
        self.assertFalse(self.a.normalize_target.exists())

    def test_corrupt_normalizer_fails_without_refit(self):
        self.write_training_artifacts()
        with self.assertRaisesRegex(ValueError, "corrupt normalizer"):
            self.run_train(fail_load=True)
        self.normalize.assert_not_called()
        self.trainer.fit.assert_not_called()
        self.assertFalse(self.a.training_marker.exists())

    def test_fresh_fit_discards_orphaned_best_checkpoint(self):
        atomic_write_text(self.a.weights, "orphaned best")
        self.run_train()
        self.normalize.load.assert_not_called()
        self.assertEqual(self.normalize.return_value.fit.call_count, 2)
        self.assertIsNone(self.trainer.fit.call_args.kwargs["ckpt_path"])
        self.assertTrue(self.a.training_is_complete())

    def test_force_retrain_refits_normalizers(self):
        self.write_training_artifacts()
        self.run_train(force=True)
        self.normalize.load.assert_not_called()
        self.assertEqual(self.normalize.return_value.fit.call_count, 2)
        self.assertIsNone(self.trainer.fit.call_args.kwargs["ckpt_path"])
        self.assertTrue(self.a.training_is_complete())

    def write_inference_artifacts(self, *, normalized=False):
        self.write_training_artifacts()
        atomic_write_text(self.a.training_marker, "")
        for path in self.a.prediction_stores:
            path.mkdir(parents=True, exist_ok=True)
            if normalized:
                normalized_prediction_store(path).mkdir(parents=True, exist_ok=True)
        options = InferenceSettings(save_normalized_fields=normalized)
        atomic_write_text(self.a.inference_marker, inference._standard_signature(
            self.s, self.a.exp_name, self.a.member, options,
        ))
        return options

    def test_physical_completion_detects_legacy_normalized_store(self):
        options = self.write_inference_artifacts()
        self.assertTrue(inference.standard_inference_complete(self.s, self.a.exp_name, None, options))
        normalized_prediction_store(self.a.prediction_store("test")).mkdir()
        self.assertFalse(inference.standard_inference_complete(self.s, self.a.exp_name, None, options))

    def test_physical_overwrite_removes_only_task_normalized_outputs(self):
        self.write_inference_artifacts(normalized=True)
        combined = self.s.output_dir / "test_normalized.zarr"
        combined.mkdir()
        # Stop just after invalidation/cleanup, before any expensive model work.
        # A failed overwrite must not leave the old marker valid.
        atomic_write_text(consolidation_marker(self.s), "old")
        with (
            file_lock(self.lease, shared=True), self.a.lock(),
            patch.object(inference, "logging_scope", return_value=nullcontext()),
            patch.object(inference, "load_normalizers", side_effect=ValueError("stop before model")),
        ):
            with self.assertRaisesRegex(ValueError, "stop before model"):
                inference._core_inference(
                    options=InferenceSettings(save_normalized_fields=False),
                    s=self.s, exp_name=self.a.exp_name, region_name="World", exp_ratio=(1, 1),
                    train_dataset=self.dataset, val_dataset=None, test_dataset=self.dataset,
                    x_clim=None, y_clim=None, source_initialization_times={},
                    device=SimpleNamespace(type="cpu"), accelerator="cpu", leadtime=12, member=None,
                )
        self.assertTrue(combined.is_dir(), "Task writer modified a combined store")
        self.assertFalse(self.a.inference_marker.exists())
        self.assertFalse(consolidation_marker(self.s).exists())
        for path in self.a.prediction_stores:
            self.assertTrue(path.is_dir(), "Physical prediction store removed by normalized cleanup")
            self.assertFalse(normalized_prediction_store(path).exists())

    def test_consolidation_cleans_normalized_only_after_validation(self):
        options = self.write_inference_artifacts()
        combined = [self.s.output_dir / f"{p}_normalized.zarr" for p in ("train", "val", "test")]
        for path in combined:
            path.mkdir()
        spec = SimpleNamespace(name=self.a.exp_name)
        def mock_consolidate_predictions(
            *,
            s,
            data_type,
            pred_records,
            output_suffix="corrected",
        ):
            path = s.output_dir / f"{data_type}_{output_suffix}.zarr"
            path.mkdir(parents=True, exist_ok=True)
        def consolidate():
            with (
                patch.object(inference, "logging_scope", return_value=nullcontext()),
                patch.object(inference, "configuration_scope", side_effect=lambda *a, **k: file_lock(self.lease)),
                patch.object(inference, "experiment_specs", return_value=[spec]),
                patch.object(inference, "experiment_members", return_value=(None,)),
                patch.object(inference, "prediction_records", return_value={"train": [(12, None, None, None, self.a.prediction_store("train"))]}),
                patch.object(inference, "consolidate_predictions", side_effect=mock_consolidate_predictions),
            ):
                inference.consolidate_setting(self.s, options=options)
        self.a.inference_marker.unlink()
        with self.assertRaisesRegex(RuntimeError, "Inference incomplete"):
            consolidate()
        self.assertTrue(all(path.is_dir() for path in combined))
        atomic_write_text(self.a.inference_marker, inference._standard_signature(self.s, self.a.exp_name, None, options))
        consolidate()
        self.assertFalse(any(path.exists() for path in combined))
        self.assertTrue((self.s.output_dir / "train_corrected.zarr").is_dir())
        self.assertTrue(consolidation_marker(self.s).is_file())
        self.assertFalse(any(path.exists() for path in combined))
        self.assertTrue(consolidation_marker(self.s).is_file())

    def test_normalized_cleanup_does_not_follow_symlink(self):
        target = self.root / "shared.zarr"
        target.mkdir()
        (target / "chunk").write_text("keep")
        link = normalized_prediction_store(self.a.prediction_store("test"))
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target, target_is_directory=True)
        with file_lock(self.lease, shared=True), self.a.lock():
            inference._remove_prediction_store(link)
        self.assertFalse(link.is_symlink())
        self.assertEqual((target / "chunk").read_text(), "keep")


if __name__ == "__main__":
    main(verbosity=2)

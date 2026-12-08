"""CPU checks for the snapshot builder; no model loading or new evaluation."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("tsgr_snapshot_builder", Path(__file__).with_name("build_snapshot.py"))
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class SnapshotBuilderTests(unittest.TestCase):
    def test_mode_labels_and_run_key(self):
        self.assertEqual(builder.parse_run_key("c-42"), ("c", 42))
        self.assertEqual(builder.parse_run_key("presft_control-43"), ("presft_control", 43))
        self.assertEqual(builder.parse_run_key("bge")[0], "bge")
        self.assertIn("重排", builder.mode_display("vrm_joint_reranked")[0])

    def test_training_summary_uses_best_step_and_last(self):
        history = [
            {"step": 1, "epoch": 1, "loss": 10.0},
            {"step": 2, "epoch": 1, "loss": 4.0},
            {"step": 3, "epoch": 2, "loss": 5.0, "validation_recall_at_50": .2},
        ]
        summary = builder.training_summary(history)
        self.assertEqual(summary["best_step"], 2)
        self.assertEqual(summary["best_loss"], 4.0)
        self.assertEqual(summary["last_loss"], 5.0)
        self.assertEqual(summary["steps"], 3)
        self.assertEqual(summary["validation_points"], 1)
        self.assertAlmostEqual(summary["decline_pct"], .6)

    def test_recall_bins_are_disjoint_and_complete(self):
        values = [0, 0, .01, .05, .06, .5, .75, .999, 1, 1]
        bins = builder.recall_bins(values)
        self.assertEqual(sum(bin["count"] for bin in bins), len(values))
        self.assertEqual(bins[0]["count"], 2)
        self.assertEqual(bins[-1]["count"], 2)

    def test_build_combines_runs_and_reports_without_parquet(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            model = project / "runs/lite/models/c-42"
            write(model / "manifest.json", {"mode": "c", "seed": 42, "config": {"output": "runs/lite", "microbatch": 128, "effective_batch": 256}})
            write(model / "checkpoint.json", {"step": 2, "hashes": {"backbone.pt": "abc"}})
            write(model / "training.json", [
                {"step": 1, "epoch": 1, "loss": 10.0},
                {"step": 2, "epoch": 1, "loss": 4.0, "validation_recall_at_50": .2},
            ])
            report = project / "runs/lite/reports/test/abc123"
            write(report / "manifest.json", {"config": {"output": "runs/lite", "beams": [128, 256, 1000]}, "split": "test"})
            write(report / "metrics.json", {
                "split": "test", "requests": 8, "coverage": {"requests": 10, "positive_requests": 8},
                "runs": {"c-42": {"metrics": {"HR@1000": .5, "Recall@50": .2}, "candidate_mean": 1000}},
                "summary": {}, "paired_comparisons": {"b-a": {"HR@1000": {"difference_pp": 1.0, "user_clustered_95ci_pp": [.2, 1.8]}}},
            })
            snapshot, overview = builder.build(project, with_distributions=False)
            self.assertEqual(len(snapshot["runs"]), 1)
            self.assertEqual(snapshot["runs"][0]["id"], "lite/c-42")
            self.assertEqual(snapshot["runs"][0]["summary"]["best_step"], 2)
            self.assertEqual(len(snapshot["reports"]), 1)
            self.assertEqual(snapshot["reports"][0]["id"], "lite/test/abc123")
            self.assertEqual(overview["recommended"]["test"], "lite/test/abc123")
            self.assertEqual(overview["best_test"]["run_id"], "lite/c-42")
            self.assertEqual(snapshot["runs"][0]["latest_metrics"]["test"]["metrics"]["HR@1000"], .5)

    def test_smoke_artifacts_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            smoke_model = project / "runs/smoke/models/a-42"
            write(smoke_model / "manifest.json", {"mode": "a", "seed": 42, "config": {"output": "runs/smoke"}})
            write(smoke_model / "training.json", [{"step": 1, "epoch": 1, "loss": 1.0}])
            smoke_report = project / "runs/smoke/reports/validation/abc"
            write(smoke_report / "manifest.json", {"config": {"output": "runs/smoke"}, "split": "validation"})
            write(smoke_report / "metrics.json", {
                "split": "validation", "requests": 1,
                "runs": {"a-42": {"metrics": {"HR@1000": .1}}},
                "summary": {}, "paired_comparisons": {},
            })
            snapshot, overview = builder.build(project, with_distributions=False)
            self.assertEqual(snapshot["runs"], [])
            self.assertEqual(snapshot["reports"], [])
            self.assertEqual(overview["counts"]["runs"], 0)

    def test_live_logs_are_parsed_as_in_progress_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            log = project / "runs/lite/logs/behavior_labels/validation/b_weighted-42.log"
            log.parent.mkdir(parents=True)
            log.write_text(
                "b_weighted seed=42 step=10/100 loss=4.0\n"
                "noise line\n"
                "b_weighted seed=42 step=20/100 loss=3.0\n",
                encoding="utf-8",
            )
            snapshot, overview = builder.build(project, with_distributions=False)
            live = next(run for run in snapshot["runs"] if run["id"] == "lite/b_weighted-42")
            self.assertTrue(live["is_live"])
            self.assertEqual(live["summary"]["steps"], 20)
            self.assertEqual(live["summary"]["logged_points"], 2)
            self.assertEqual(live["live"]["total_steps"], 100)
            self.assertAlmostEqual(live["live"]["progress"], .2)
            self.assertEqual(overview["counts"]["live_runs"], 1)
            self.assertEqual(overview["latest_training"]["run_id"], "lite/b_weighted-42")
            self.assertTrue(overview["latest_training"]["is_live"])

    def test_saved_run_supersedes_live_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            model = project / "runs/lite/models/b_weighted-42"
            write(model / "manifest.json", {"mode": "b_weighted", "seed": 42, "config": {"output": "runs/lite"}})
            write(model / "training.json", [{"step": 10, "epoch": 1, "loss": 4.0}])
            log = project / "runs/lite/logs/behavior_labels/validation/b_weighted-42.log"
            log.parent.mkdir(parents=True)
            log.write_text("b_weighted seed=42 step=10/100 loss=4.0\n", encoding="utf-8")
            snapshot, overview = builder.build(project, with_distributions=False)
            matched = [run for run in snapshot["runs"] if run["id"] == "lite/b_weighted-42"]
            self.assertEqual(len(matched), 1)
            self.assertFalse(matched[0]["is_live"])
            self.assertEqual(overview["counts"]["live_runs"], 0)

    def test_build_adds_report_only_baselines_as_synthetic_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            report = project / "runs/lite/reports/test/abc123"
            write(report / "manifest.json", {"config": {"output": "runs/lite"}, "split": "test"})
            write(report / "metrics.json", {
                "split": "test", "requests": 1,
                "runs": {"bge": {"metrics": {"HR@1000": .6}}},
                "summary": {}, "paired_comparisons": {},
            })
            snapshot, _ = builder.build(project, with_distributions=False)
            synthetic = next(run for run in snapshot["runs"] if run["id"] == "lite/bge")
            self.assertTrue(synthetic["synthetic"])
            self.assertEqual(synthetic["history"], [])
            self.assertEqual(synthetic["latest_metrics"]["test"]["metrics"]["HR@1000"], .6)


if __name__ == "__main__":
    unittest.main()

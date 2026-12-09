"""Regression checks for experiment integrity; runnable with stdlib unittest, without MuJoCo."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import run_demo

from tt.config import REPO, load_config
from tt.evaluation import describe, experiment_metadata, summarize_rallies, timing_stats, wilson_interval, write_json
from tt.metrics import juggle_metrics


SPEC = importlib.util.spec_from_file_location("rally_evaluator", REPO / "scripts" / "two_robot_rally.py")
evaluator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluator)


def trial(seed=0, hits=0, fault="missed", **extra):
    """A minimal rally-trial record with neutral statistics; keyword arguments override fields."""
    result = dict(seed=seed, hits=hits, fault=fault, by="A", error=None, wall=2.0, sim_time=1.0,
                  bounce_dists=[], hit_z=[], hit_y=[], tilts=[], speeds=[], solve_times=[], planning_times=[],
                  solve_log=[], peak_tau=[0.2] * 7, joint_margins=[0.1] * 7, saturated=False)
    result.update(extra)
    return result


class StatisticsTests(unittest.TestCase):
    """Rally statistics: empty / failed trials, confidence intervals, strict JSON."""
    def test_zero_hits_has_missing_metrics_instead_of_nan_or_reduction_error(self):
        result = summarize_rallies([trial()], 4, 3, 0.02, 0.01)
        self.assertEqual(result["observed_hits"]["mean"], 0)
        self.assertIsNone(result["hit_height_m"]["mean"])
        self.assertEqual(result["solver_time_s"]["count"], 0)
        self.assertIsNone(result["solver_time_s"]["over_budget_fraction"])

    def test_errors_stay_in_success_denominator_without_invented_hit_counts(self):
        runs = [trial(0, 4, "max hits"), dict(seed=1, hits=None, fault="error", error="worker failed")]
        result = summarize_rallies(runs, 4, 3, 0.02, 0.01)
        self.assertEqual(result["reached_target"]["fraction"], 0.5)
        self.assertEqual(result["observed_hits"]["mean"], 4)
        self.assertEqual(result["errors"], 1)

    def test_all_errors_still_produce_a_report(self):
        result = summarize_rallies([dict(seed=0, hits=None, fault="error", error="no runtime")], 4, 3, 0.02, 0.01)
        self.assertIsNone(result["observed_hits"]["mean"])
        self.assertIsNone(result["peak_tau_fraction"])
        self.assertIn("n/a", evaluator.markdown(result, dict(config_path="x", timing_note="diagnostic"), "test"))

    def test_wilson_known_boundary_cases_and_no_trials(self):
        self.assertAlmostEqual(wilson_interval(0, 10)[1], 0.2775327999, places=8)
        self.assertAlmostEqual(wilson_interval(10, 10)[0], 0.7224672001, places=8)
        self.assertIsNone(wilson_interval(0, 0))
        with self.assertRaises(ValueError):
            wilson_interval(11, 10)

    def test_cap_is_not_a_physical_failure_and_target_can_precede_cap(self):
        result = summarize_rallies([trial(0, 4, "max hits"), trial(1, 3, "net")], 4, 3, 0.02, 0.01)
        self.assertEqual(result["reached_target"]["count"], 2)
        self.assertEqual(result["reached_cap"]["count"], 1)
        self.assertEqual(result["endings"], {"max hits": 1, "net": 1})

    def test_duplicate_seeds_and_invalid_target_rejected(self):
        for runs, cap, target in (([trial(), trial()], 4, 3), ([trial()], 4, 5), ([], 4, 3)):
            with self.assertRaises(ValueError):
                summarize_rallies(runs, cap, target, 0.02, 0.01)

    def test_timing_budget_and_nonfinite_samples(self):
        result = timing_stats([0.01, 0.02, 0.03, np.nan], 0.02)
        self.assertEqual(result["over_budget"], 1)
        self.assertEqual(result["missing"], 1)
        self.assertAlmostEqual(result["over_budget_fraction"], 1 / 3)
        with self.assertRaises(ValueError):
            timing_stats([], 0)

    def test_json_is_strict_and_numpy_values_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "result.json"
            write_json(path, dict(x=np.array([1.0, np.nan, np.inf]), ok=np.bool_(True)))
            result = json.loads(path.read_text(), parse_constant=lambda x: self.fail(f"nonstandard JSON: {x}"))
            self.assertEqual(result, dict(x=[1.0, None, None], ok=True))
            self.assertEqual(len(list(path.parent.iterdir())), 1)

    def test_empty_plot_is_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.png"
            evaluator.plot([trial()], 4, path)
            self.assertGreater(path.stat().st_size, 1000)


class ConfigurationAndMetricsTests(unittest.TestCase):
    """Config inheritance and juggling-metric bookkeeping without physics."""
    def test_relative_inheritance_and_independent_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base.yaml").write_text("section:\n  a: 1\n  b: 2\n")
            (root / "child.yaml").write_text("extends: base.yaml\nsection:\n  b: 3\n")
            cfg = load_config(root / "child.yaml")
            self.assertEqual(cfg, dict(section=dict(a=1, b=3)))
            cfg["section"]["a"] = 99
            self.assertEqual(load_config(root / "child.yaml")["section"]["a"], 1)

    def test_cycle_and_non_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.yaml").write_text("extends: b.yaml\n")
            (root / "b.yaml").write_text("extends: a.yaml\n")
            with self.assertRaisesRegex(ValueError, "inheritance cycle"):
                load_config(root / "a.yaml")
            for text in ("", "[1, 2]", "extends: []", "extends: ''"):
                (root / "bad.yaml").write_text(text)
                with self.assertRaises(ValueError):
                    load_config(root / "bad.yaml")

    def test_all_repository_configs_resolve(self):
        for path in (REPO / "config").glob("*.yaml"):
            with self.subTest(path=path):
                self.assertIsInstance(load_config(path), dict)

    def test_juggling_with_unplanned_impact_has_unknown_timing(self):
        cfg = load_config()
        run = NS(logs=dict(t=np.array([0.0, 0.5, 1.0]), ball_p=np.zeros((3, 3)),
                           tau=np.zeros((3, 7)), sat=np.zeros(3, dtype=bool)),
                 events=[NS(t=0.2, pos=np.zeros(3))], plans=[NS(t=0.8, t_hit=1.0)],
                 failure="dropped", z_impact=1.0, seed=0, tau_max=np.ones(7))
        result = juggle_metrics(run, cfg)
        self.assertTrue(np.isnan(result["timing"][0]))
        run.plans = []
        self.assertTrue(np.isnan(juggle_metrics(run, cfg)["timing"][0]))
        run.events = []
        self.assertEqual(juggle_metrics(run, cfg)["bounces"], 0)

    def test_fingerprint_changes_with_parameters_source_assets_and_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assets").mkdir()
            asset = root / "assets" / "scene.xml"
            asset.write_text("<mujoco/>")
            cfg = dict(a=1)
            first = experiment_metadata(cfg, root / "x.yaml", root, 4)
            same = experiment_metadata(cfg, root / "x.yaml", root, 4)
            self.assertEqual(first["fingerprint"], same["fingerprint"])
            for other in (experiment_metadata(dict(a=2), root / "x.yaml", root, 4),
                          experiment_metadata(cfg, root / "x.yaml", root, 5),
                          experiment_metadata(cfg, root / "x.yaml", root, 4, workers=2)):
                self.assertNotEqual(first["fingerprint"], other["fingerprint"])
            asset.write_text("<mujoco model='changed'/>")
            self.assertNotEqual(first["fingerprint"], experiment_metadata(cfg, root / "x.yaml", root, 4)["fingerprint"])


class WorkerAndCommandTests(unittest.TestCase):
    """Launcher (run_demo.py) and rally worker behaviour, with physics mocked out."""
    def test_launcher_explains_missing_dependencies(self):
        error = io.StringIO()
        with patch.object(run_demo, "find_spec", return_value=None), redirect_stderr(error):
            self.assertEqual(run_demo.main(["rally", "--no-open"]), 2)
        self.assertIn("requirements-demo.txt", error.getvalue())
        self.assertIn("mujoco", error.getvalue())

    def test_launcher_runs_each_demo_in_its_own_process(self):
        done = NS(returncode=0)
        with patch.object(run_demo, "find_spec", return_value=object()), \
                patch.object(run_demo.subprocess, "run", return_value=done) as run:
            self.assertEqual(run_demo.main(["--no-open", "--max-hits", "2"]), 0)
        commands = [c.args[0] for c in run.call_args_list]
        self.assertEqual(len(commands), len(run_demo.DEMOS))                 # default = all demos
        for cmd, demo in zip(commands, run_demo.DEMOS.values()):
            self.assertEqual(cmd[0], sys.executable)
            self.assertTrue(Path(cmd[1]).is_absolute() and cmd[1].endswith(demo.script))
            self.assertIn("--max-hits", cmd)                                  # extra options are passed through
            self.assertEqual(cmd[-2], "--video")                              # every demo writes a video

    def test_launcher_viewer_replaces_video(self):
        with patch.object(run_demo, "find_spec", return_value=object()), \
                patch.object(run_demo.subprocess, "run", return_value=NS(returncode=0)) as run:
            run_demo.main(["juggle", "--viewer"])
        self.assertNotIn("--video", run.call_args.args[0])

    def test_worker_no_hits_and_npz_logs(self):
        cfg = load_config(REPO / "config" / "demo_rally.yaml")
        logs = dict(t=np.array([0.0, 0.01]))
        for who in "AB":
            logs.update({f"q_{who}": np.zeros((2, 7)), f"tau_{who}": np.zeros((2, 7)),
                         f"sat_{who}": np.zeros(2, dtype=bool)})
        run = NS(logs=logs, hits=[], bounces=[], shots=dict(A=[], B=[]), solve_times=dict(A=[], B=[]),
                 planning_times=[(0.0, 0.001)], solve_logs={}, tau_max=np.ones(7), q_lo=-np.ones(7), q_hi=np.ones(7),
                 fault="missed", fault_by="A", spin_downgrades={})
        module = ModuleType("tt.rally2")
        module.run_rally = lambda *a: run
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"tt.rally2": module}):
            log_path = Path(tmp) / "signals.npz"
            result = evaluator.rally((cfg, 7, 4, log_path))
            self.assertIsNone(result["error"])
            self.assertEqual(result["hits"], 0)
            self.assertEqual(result["solve_times"], [])
            with np.load(log_path, allow_pickle=False) as archive:
                self.assertEqual(archive["hit_pos"].shape, (0, 3))
                self.assertEqual(archive["planning_ticks"].shape, (1, 2))

    def test_worker_exception_is_not_a_missed_ball(self):
        module = ModuleType("tt.rally2")
        module.run_rally = lambda *a: (_ for _ in ()).throw(RuntimeError("solver unavailable"))
        with patch.dict(sys.modules, {"tt.rally2": module}):
            result = evaluator.rally(({}, 5, 4, None))
        self.assertEqual(result["fault"], "error")
        self.assertIsNone(result["hits"])
        self.assertIn("solver unavailable", result["error"])

    def test_cli_writes_artifacts_threshold_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--rallies", "2", "--workers", "1", "--max-hits", "4", "--target-hits", "3",
                    "--output-dir", tmp, "--tag", "test", "--min-success-rate", "0.8"]
            with patch.object(evaluator, "rally", side_effect=lambda job: trial(job[1], 4, "max hits") if job[1] == 0
                              else trial(job[1])), patch.object(evaluator, "plot"), redirect_stdout(io.StringIO()):
                self.assertEqual(evaluator.main(args), 1)
            output = json.loads((Path(tmp) / "test_evaluation.json").read_text())
            self.assertEqual(output["summary"]["reached_target"]["fraction"], 0.5)
            self.assertEqual(len((Path(tmp) / "test_trials.csv").read_text().splitlines()), 3)
            with patch.object(evaluator, "rally") as worker, patch.object(evaluator, "plot"), redirect_stdout(io.StringIO()):
                self.assertEqual(evaluator.main([*args, "--resume"]), 1)
                worker.assert_not_called()
            output = json.loads((Path(tmp) / "test_evaluation.json").read_text())
            self.assertEqual(output["metadata"]["workers_used_for_new_trials"], 0)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                evaluator.main([*args, "--resume", "--max-hits", "5"])
            self.assertEqual(exc.exception.code, 2)

    def test_invalid_cli_counts_and_tags_fail_before_physics(self):
        for flags in (["--rallies", "0"], ["--max-hits", "-1"], ["--tag", "../escape"],
                      ["--seed-start", "-1"], ["--min-success-rate", "nan"], ["--skip-stats"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                evaluator.main(flags)
            self.assertEqual(exc.exception.code, 2)

    def test_resume_retries_execution_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--rallies", "1", "--max-hits", "4", "--workers", "1", "--output-dir", tmp]
            bad = dict(seed=0, hits=None, fault="error", by=None, error="temporary solver error", wall=0.1)
            with patch.object(evaluator, "rally", return_value=bad), patch.object(evaluator, "plot"), redirect_stdout(io.StringIO()):
                self.assertEqual(evaluator.main(args), 1)
            with patch.object(evaluator, "rally", return_value=trial(0, 4, "max hits")) as worker, \
                    patch.object(evaluator, "plot"), redirect_stdout(io.StringIO()):
                self.assertEqual(evaluator.main([*args, "--resume"]), 0)
                worker.assert_called_once()


if __name__ == "__main__":
    unittest.main()

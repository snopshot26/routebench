import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from routebench import UCB, load, simulate, summarize


class RouterTests(unittest.TestCase):
    def test_repeatable(self):
        data = load("examples/support.json")
        a = list(simulate(*data, 200, 26))
        self.assertEqual(a, list(simulate(*data, 200, 26)))
        self.assertEqual(len(a), 800)
        seen = {}
        for r in a:
            k = (r["turn"], r["tool"])
            self.assertEqual(seen.setdefault(k, r["success"]), r["success"])
            self.assertGreaterEqual(r["regret"], 0)

    def test_independent_contexts(self):
        model = UCB(["a", "b"])
        self.assertEqual(model.choose("X"), "a")
        model.observe("X", "a", 1)
        self.assertEqual(model.choose("X"), "b")
        self.assertEqual(model.choose("Y"), "a")

    def test_cost_changes_optimum(self):
        rows = list(simulate({"a": 0.1, "b": 0.4}, {"x": {"a": 0.9, "b": 1}}, 50, 11))
        self.assertEqual(summarize(rows)["cheapest"]["regret"], 0)
        self.assertGreater(summarize(rows)["random"]["regret"], 0)

    def test_specialization(self):
        data = load("examples/support.json")
        results = summarize(simulate(*data, 3000, 26))
        self.assertLess(results["task-ucb"]["regret"], results["global-ucb"]["regret"])

    def test_boundary(self):
        for r in simulate({"tool": 1}, {"task": {"tool": 0}}, 1, 2):
            self.assertEqual((r["reward"], r["regret"]), (-1, 0))
        with self.assertRaises(ValueError):
            list(simulate(*load("examples/support.json"), 0, 1))

    def test_task_means_from_one_pass(self):
        data = load("examples/support.json")
        rows = list(simulate(*data, 100, 26))
        detailed = summarize(iter(rows), by_task=True)
        for policy, overall in summarize(rows).items():
            tasks = detailed[policy].pop("tasks")
            self.assertEqual(detailed[policy], overall)
            self.assertEqual(set(tasks), set(data[1]))
            for task, metrics in tasks.items():
                subset = [
                    r for r in rows if r["task"] == task and r["policy"] == policy
                ]
                self.assertIs(type(metrics["count"]), int)
                expected = {"count": len(subset), **summarize(subset)[policy]}
                self.assertEqual(metrics, expected)

    def test_invalid_rounds_leave_no_trace(self):
        command = [sys.executable, "routebench.py", "examples/support.json"]
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.csv"
            result = subprocess.run(
                [*command, "--rounds", "0", "--trace", trace, "--by-task"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("At least one round required", result.stderr)
            self.assertFalse(trace.exists())

    def test_duplicate_cost_leaves_no_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            scenario = Path(tmp) / "scenario.json"
            trace = Path(tmp) / "trace.csv"
            scenario.write_text(
                '{"cost":{"plain":0,"plain":1},"success":{"simple":{"plain":1}}}'
            )
            result = subprocess.run(
                [sys.executable, "routebench.py", scenario, "--trace", trace],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("Duplicate scenario key 'plain'", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertFalse(trace.exists())

    def test_by_task_cli_preserves_summary_and_trace(self):
        command = [sys.executable, "routebench.py", "examples/support.json", "--trace"]
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "plain.csv"
            detailed = Path(tmp) / "detailed.csv"
            baseline = subprocess.check_output([*command, plain], text=True)
            self.assertEqual(baseline, Path("examples/summary.json").read_text())
            output = subprocess.check_output([*command, detailed, "--by-task"])
            report = json.loads(output)
            self.assertEqual(plain.read_bytes(), detailed.read_bytes())
            for metrics in report.values():
                tasks = metrics.pop("tasks")
                self.assertEqual(sum(t["count"] for t in tasks.values()), 3000)
            self.assertEqual(report, json.loads(baseline))

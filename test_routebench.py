import unittest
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

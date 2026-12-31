"""Protocol and negative-control tests. Python standard library only."""
import json
import unittest

from summary import ROOT, rows, validate_device
from v37.protocol import CASES, FEW, GOALS, STATES


class PublicTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((ROOT / "protocol.json").read_text(encoding="utf8"))
        self.trials = rows("device.csv")

    def test_goal_split(self):
        targets = {task["goal"] for task in CASES}
        self.assertTrue(targets.isdisjoint(GOALS))
        self.assertEqual(set(GOALS) | targets, set(STATES))
        self.assertTrue(targets.isdisjoint(FEW))

    def test_reachability_with_missed_taps(self):
        for trial in CASES + self.plan["failures"]:
            frontier = {trial["start"]}
            for i in range(trial["budget"] - 1):
                if i != trial["drop"]:
                    frontier = {s ^ (1 << k) for s in frontier for k in range(5)} & set(STATES)
            self.assertIn(trial["goal"], frontier)

    def test_device_counts(self):
        self.assertEqual(validate_device(self.plan, self.trials), (48, 33, 2))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            validate_device(self.plan, self.trials + self.trials[:1])

    def test_missing(self):
        with self.assertRaises(ValueError):
            validate_device(self.plan, self.trials[:-1])

    def test_invalid_budget(self):
        self.trials[0]["steps"] = "99"
        with self.assertRaises(ValueError):
            validate_device(self.plan, self.trials)

    def test_omitted_overlap(self):
        row = next(x for x in self.trials if x["main"] == x["regression"] == "1")
        row["regression"] = "0"
        with self.assertRaises(ValueError):
            validate_device(self.plan, self.trials)

    def test_ablation(self):
        table = rows("ablation.csv")
        self.assertEqual(len(table), 18)
        self.assertEqual(len({(r["phase"], r["branch"], r["variant"]) for r in table}), 18)
        for r in table:
            self.assertEqual(int(r["per_app_n"]), 216)
            for k in ("files_pass", "contacts_pass", "prior_files_lost"):
                self.assertIn(int(r[k]), range(217))


if __name__ == "__main__":
    unittest.main()

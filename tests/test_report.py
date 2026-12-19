"""Regression checks using only the published trial archive, NumPy and the standard library."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from pushwm import evaluate as ev
from pushwm import report as stats


class TestReport(unittest.TestCase):
    def test_published_results(self):
        result = stats.report()
        self.assertEqual(result["verified_executions"], 37950)
        self.assertEqual(result["completed_models"], 23)
        groups = result["groups"]
        fresh, val = groups["fresh"], groups["val"]
        self.assertEqual(fresh["verified_executions"] + val["verified_executions"], 37950)
        self.assertEqual((fresh["sources"], fresh["tasks"]), (500, 500))
        self.assertEqual((val["sources"], val["tasks"]), (20, 50))
        self.assertEqual(val["variants_per_source"], [1, 6])
        expected = {
            "R": (1235, 91), "R15": (1257, 82), "RP15": (4057, 306),
            "AP15": (4177, 289), "Event": (4189, 291), "Point": (4177, 291),
            "NoV": (3863, 269), "Rolling": (4110, 284), "PushWM": (4197, 295),
        }
        for i, domain in enumerate((fresh, val)):
            all_fits = domain["across_train_seeds"]
            self.assertEqual(set(all_fits["paired"]), set(stats.CONTRASTS))
            for name, row in all_fits["methods"].items():
                self.assertEqual(row["success_count"], expected[name][i])
                fits = 1 if name in stats.SHARED else 3
                self.assertEqual(row["executions"], domain["runs_per_model"] * fits)
                self.assertEqual(row["sample_sd"]["success"] is None, fits == 1)

        counts = [fresh["by_train_seed"][s]["methods"]["PushWM"]["success_count"]
                  for s in ("17", "29", "41")]
        self.assertEqual(counts, [1395, 1413, 1389])
        paired = fresh["by_train_seed"]["17"]["paired"]["PushWM-R"]
        np.testing.assert_allclose(paired["success"]["ci95"], [.08265, 199/1500], atol=1e-10)
        self.assertAlmostEqual(paired["success"]["delta"], 160/1500)
        aggregate = fresh["across_train_seeds"]["paired"]
        self.assertAlmostEqual(aggregate["PushWM-R"]["success"]["sample_sd"],
                               np.std(counts, ddof=1)/1500)
        np.testing.assert_allclose(aggregate["PushWM-AP15"]["success"]["ci95"], [-1/4500, 42/4500])
        np.testing.assert_allclose(val["across_train_seeds"]["paired"]["PushWM-R"]["success"]["ci95"],
                                   [-.025927895981087558, .12244897959183665])

    def test_directory_and_receipts(self):
        # One synthetic smoke task, with a shared control and two fitted models.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            summary = dict(suite="smoke", methods=["R", "PushWM"], train_seeds=[29, 41],
                           plan_seeds=[17], reference_sha256={"heldout": "0"*64}, groups={})
            for train, method in ev.assignments(summary["methods"], summary["train_seeds"]):
                key = f"{train}/{method}"
                directory = root / key / "heldout-17"
                directory.mkdir(parents=True)
                predictor, visual, target = ev.METHODS[method]
                cfg = dict(ev.SEARCH, predictor=predictor, method=method, train_seed=train,
                           seed=17, split="heldout", initial_target=target, reference_sha256="0"*64,
                           prior_sha256="1"*64 if visual else None)
                protocol = json.dumps(cfg).encode()
                (directory / "protocol.json").write_bytes(protocol)
                hit = method != "R"
                row = dict(task_id=301000000, source=301000000, method=method, seed=17, split="heldout",
                           protocol_sha256=sha256(protocol).hexdigest(), success=hit,
                           block_success=True, steps=15 if hit else 50, position=19 if hit else 20,
                           block_distance=10, angle_deg=12., ms_per_decision=1.)
                data = (json.dumps(row) + "\n").encode()
                (directory / "results.jsonl").write_bytes(data)
                receipt = dict(sha256=sha256(data).hexdigest(), count=1)
                (directory / "verified.json").write_text(json.dumps(receipt), encoding="utf8")
                summary["groups"][key] = {"smoke": ev.summarize([row])}
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            result = stats.report(root)
            self.assertEqual(result["verified_executions"], 3)
            smoke = result["groups"]["smoke"]["across_train_seeds"]
            self.assertEqual(smoke["methods"]["R"]["executions"], 1)
            self.assertEqual(smoke["methods"]["PushWM"]["success_by15_count"], 2)
            self.assertIsNone(smoke["paired"]["PushWM-R"]["success"]["ci95"])
            self.assertEqual(smoke["paired"]["PushWM-R"]["paired_counts"]["left_only"], 2)
            (directory / "results.jsonl").write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "receipt"):
                stats.report(root)

    def test_stopping_and_pairing(self):
        data = {}
        row = dict(task_id=1, source=3, seed=17, success=False, steps=50, position=20,
                   block_distance=5, angle_deg=19, ms_per_decision=1.)
        for change in (dict(steps=45), dict(success=True), dict(source=2), dict(seed=42),
                       dict(angle_deg=np.nan), dict(block_distance=21)):
            with self.assertRaises(ValueError):
                stats.add_trial(data, dict(row, **change), {1: 3}, [17])
        stats.add_trial(data, row, {1: 3}, [17])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            stats.add_trial(data, row, {1: 3}, [17])


if __name__ == "__main__":
    unittest.main()

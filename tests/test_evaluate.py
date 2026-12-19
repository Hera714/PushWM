"""Small offline checks for task selection, timing, proposal injection and replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from contact import cp_val, ground_eval as cem
from pushwm import evaluate as ev


class CountingSim:
    """Advance ten pixels per control, so that only the fifth decision can succeed."""
    @staticmethod
    def state(t):
        return np.array([10*t, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    def reset(self, requested, seed):
        self.t = 0
        return np.zeros((4, 4, 3), np.uint8), self.state(0)

    def step(self, action):
        self.t += 1
        return np.full((4, 4, 3), self.t, np.uint8), self.state(self.t)

    def rollout_fast(self, requested, actions, seed):
        return np.stack([self.state(i) for i in range(len(actions)+1)])


class StubScorer:
    def __init__(self):
        self._cached = {}
        self.horizons = []

    def prepare(self, obs, prop, goal, target):
        if prop.shape != target.shape or target.shape[1] != 4:
            raise ValueError("Expected pusher-only proprioception")
        return SimpleNamespace(current=obs, target=goal)

    def score_prepared(self, context, actions):
        self.horizons.append(actions.shape[2])
        return ((actions - np.float32(.12))**2).sum(axis=(2, 3, 4))


def proposal(obs, goal, prop, target, eps):
    return np.full_like(eps, .12)


class TestEvaluate(unittest.TestCase):
    def test_tasks(self):
        ordinary = ev.fresh_inputs("heldout")
        shifted = ev.fresh_inputs("shift")
        for tasks, start in ((ordinary, 301000000), (shifted, 402000000)):
            self.assertEqual([t["task_id"] for t in tasks], list(range(start, start+250)))
            self.assertTrue(all(t["seed"] == t["source"] == t["task_id"] for t in tasks))
        windows = cp_val._draw()
        self.assertEqual(len(windows), 50)
        self.assertEqual(len({source for source, _ in windows}), 20)
        self.assertTrue(all(0 <= i <= cp_val.LENGTHS[source]-26 for source, i in windows))

    def test_grid(self):
        smoke = ev.parse_args([])
        self.assertEqual(smoke.plan_seeds, [17])
        self.assertEqual(smoke.methods, ["R", "PushWM"])
        full = ev.parse_args("--suite full --methods all --train-seeds 17 29 41".split())
        pairs = list(ev.assignments(full.methods, full.train_seeds))
        self.assertEqual(len(set(pairs)), 23)
        self.assertEqual(len(pairs)*550*len(full.plan_seeds), 37950)
        self.assertEqual([s for s, m in pairs if m == "R15"], [17])
        self.assertEqual([s for s, m in pairs if m == "PushWM"], [17, 29, 41])

    def test_joint_success(self):
        goal = np.zeros(7)
        state = np.zeros(7)
        state[4] = 2*np.pi - np.deg2rad(19)
        self.assertTrue(cem.metrics(state, goal)["success"])
        state[0], state[2] = 12, 16
        self.assertFalse(cem.metrics(state, goal)["success"])
        self.assertTrue(cem.metrics(state, goal)["block_success"])
        state[4] = np.deg2rad(21)
        self.assertFalse(cem.metrics(state, goal)["block_success"])

    def test_trace_replay_and_detector(self):
        sim = CountingSim()
        tasks = [ev.reference(sim, t) for t in ev.fresh_inputs("heldout", 2)]
        with TemporaryDirectory() as tmp:
            for method in ("R", "PushWM"):
                visual = method == "PushWM"
                scorer = StubScorer()
                config = dict(ev.SEARCH, initial_target=visual, seed=17, method=method)
                out = Path(tmp)/method
                records = ev.run_shard(out, scorer, [sim, CountingSim()], tasks, config,
                                       proposal if visual else None)
                self.assertEqual(ev.summarize(records)["success_count"], 2)
                self.assertEqual(ev.summarize(records)["steps_mean"], 25)
                expected = [3, 2, 1, 3, 3] if visual else [3]*5
                self.assertEqual(scorer.horizons, np.repeat(expected, 3).tolist())
                for task, row in zip(tasks, records):
                    path = out/row["trace"]
                    with np.load(path) as trace:
                        first = trace["plans"][0, 0]
                    injected = np.full((8, 3, 2), .12, np.float32) if visual else None
                    if visual:
                        np.testing.assert_array_equal(first[8:], injected)
                        with self.assertRaises(ValueError):
                            ev.verify_trace(sim, task, row, path, config, injected+.1)
                    with self.assertRaises(ValueError):
                        ev.verify_trace(sim, task, dict(row, success=False), path, config, injected)
                    with self.assertRaises(ValueError):
                        ev.verify_trace(sim, task, dict(row, trace_sha256=""), path, config, injected)


if __name__ == "__main__":
    unittest.main()

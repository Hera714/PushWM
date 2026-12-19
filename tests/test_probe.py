"""Check the published trajectory arrays and the independent readout protocol."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from pushwm import probe as p


ROWS = Path(__file__).resolve().parents[1]/"results/readout"


class ProbeTests(unittest.TestCase):
    def test_reproduce_paired_readouts(self):
        summary = p.aggregate(ROWS)
        self.assertEqual(set(summary), {"heldout", "shift", "val", "simulation"})
        for split, counts, errors, change, interval in [
            ("simulation", (500, 500, 746), [20.66, 16.86, 16.62], -.238, [-.305, -.170]),
            ("val", (50, 20, 37), [19.94, 20.48, 20.18], -.309, [-.624, -.037]),
        ]:
            group = summary[split]
            self.assertEqual((group["tasks"], group["sources"], group["reliable"]), counts)
            got = [group["methods"][m]["linear_block_px"]["mean"] for m in p.MODELS]
            np.testing.assert_allclose(got, errors, rtol=0, atol=.005)
            delta = group["C_minus_A_linear_block_px"]
            self.assertEqual(set(delta["by_seed"]), {"17", "29", "41"})
            self.assertAlmostEqual(delta["mean"], change, places=3)
            np.testing.assert_allclose(delta["ci95"], interval, rtol=0, atol=.0005)

    def test_replay_labels_and_unobserved_targets(self):
        with np.load(ROWS/"17/val.npz", allow_pickle=False) as f:
            data = dict(f)
        report = p.summarize(data)
        self.assertEqual(report["intervals"], 250)
        self.assertEqual(report["reliable"], 37)
        self.assertEqual(report["results"]["R"]["mlp"]["pooled"]["all"]["point_n"], 37)
        with self.assertRaises(ValueError):
            p.summarize(dict(data, C_linear=data["real_linear"]))
        with self.assertRaises(AssertionError):
            p.summarize(dict(data, mask=~data["mask"]))

    def test_tied_contact_scores_share_a_threshold(self):
        labels = np.array([True, False, True, False])
        scores = np.ones(4)
        self.assertEqual(p.probe._ap(labels, scores), .5)
        self.assertIsNone(p.probe._ap(labels[:1], scores[:1]))

    def test_matched_controls_required_for_seed_average(self):
        with np.load(ROWS/"17/val.npz", allow_pickle=False) as f:
            data = dict(f)
        with self.assertRaises(AssertionError):
            p._group({17: data, 29: dict(data, actions=data["actions"][::-1])})

    def test_frozen_training_recipe(self):
        with patch.object(p.probe, "fit") as fit:
            p.main(["fit", "--root", "test", "--device", "cpu"])
        args = fit.call_args.args[0]
        self.assertEqual(args.cache, Path("test/cache/sim.pt"))
        self.assertEqual(args.out, Path("test/retrained/probes.pt"))
        self.assertEqual((args.seed, args.epochs, args.batch, args.lr), (17, 20, 128, 3e-4))
        self.assertEqual((args.pca_dim, args.calibration, args.hidden), (32, 512, 128))


if __name__ == "__main__":
    unittest.main()

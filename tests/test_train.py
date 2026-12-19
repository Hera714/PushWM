"""CPU checks for the frozen training recipe. No dataset or network access."""
from pathlib import Path
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import numpy as np
import torch

from contact import ground_data as gd, ground_train as gt, ground_twins
from pushwm import train


class RecipeTests(unittest.TestCase):
    def test_reproduces_minibatches_for_all_training_seeds(self):
        # Byte digests of (sample indices, crop offsets) in the archived runs.
        expected = {
            17: "b407f5e40b1d371614933d464bdbfa24bfa4e3de12bb0cf5fb9c9d9c46a06c49",
            29: "8bcb6dc8313821bd8d344cb5720376020b0eb005eacb44b20c922dd5983e613e",
            41: "f6b7b1926186537a1f71d65e39f02f781ad131c6ab7899cf1556f1376c34a324",
        }
        spec = train.sizes(False)
        sim = {"meta": {"train_windows": spec.train}}
        raw = {"meta": {"train_windows": spec.raw_train*4}}
        for seed, digest in expected.items():
            for name in train.ARMS:
                cfg = train._recipe(name, seed, Path(), Path(), Path(), "cpu", False)
                ids, starts, ns = gt._schedule(sim, raw, cfg)
                self.assertEqual(ns, 6)
                self.assertEqual(ids.shape, (1000, 8))
                self.assertEqual(gt._hash(ids, starts), digest)
        self.assertEqual(3*(spec.train + spec.twins), 57_675)
        self.assertEqual(spec.train + spec.demo, 25_113)
        self.assertLess(spec.train + spec.dev, train.START)

    def test_paired_branch_preserves_release_and_sum(self):
        for i in [*range(8), 6_000, 6_399]:
            a = gd.training_actions(i)
            b, _, _ = ground_twins.perturb(a, i)
            np.testing.assert_array_equal(a[-5:], b[-5:])
            np.testing.assert_allclose(a.astype(float).sum(0), b.astype(float).sum(0), atol=1.e-6)
            self.assertFalse(np.array_equal(a, b))
        with self.assertRaises(ValueError):
            gd.sample(gd.VAL_START, twin=True)
        with self.assertRaises(ValueError):
            train.sample_demo(gd.VAL_START)

    def test_motion_features_and_goal_mask(self):
        def branch(n):
            return {"meta": {"manifest_sha256": str(n)},
                    "z": torch.zeros(n, 6, 196, 384), "p": torch.ones(n, 6, 4),
                    "a": torch.arange(5.).reshape(1, 5, 1).expand(n, -1, 2)}
        demo = {"meta": {"manifests": ["3", "1"]},
                "center": torch.zeros(196, 384), "scale": torch.zeros(384, 8),
                "x": torch.zeros(2, 784), "p": torch.zeros(2, 12),
                "a": torch.tensor([10., 11.]).reshape(2, 1, 1).expand(-1, 3, 2)}
        with patch.object(train, "_segments", lambda d: (d["p"], d["a"])):
            x, p, a = train._proposal_examples((branch(3), branch(1)), demo)
        self.assertEqual(x.shape, (12, 784))
        self.assertFalse(p[:, 6:8].any())  # goal velocities
        self.assertTrue((p[0, 10:12] == -1.).all())  # goal - initial velocities
        self.assertEqual(a[:, 0, 0].tolist(), [0., 0., 0., 2., 2., 2., 10., 11., 10., 0., 2., 11.])

    def test_mixed_batch_never_labels_recorded_actions(self):
        def cache(value):
            d = torch.full((3, 6), value)
            return dict(z=d, action=d, proprio=d, point=d, contact=d, mask=d)
        (z, p, a), labels = gt._batch(cache(1), cache(2), torch.zeros(8, dtype=torch.long),
                                       torch.zeros(8, dtype=torch.long), 6, 3, "cpu")
        for field in (z, p, a):
            self.assertTrue((field[:6] == 1).all() and (field[6:] == 2).all())
        for label in labels:
            self.assertEqual(label.shape, (6, 3))
            self.assertTrue((label == 1).all())

    def test_point_loss_excludes_ambiguous_contacts(self):
        event = torch.tensor([[1., 1., 0.]])
        valid = torch.tensor([[True, False, False]])
        target = torch.full((1, 3, 2), float("nan"))
        target[0, 0] = 1.
        pred = torch.zeros_like(target, requires_grad=True)
        logit = torch.zeros_like(event, requires_grad=True)
        ce, loss = gt._aux_losses(logit, pred, (event, valid, target))
        self.assertEqual(loss.item(), .5)
        (ce+loss).backward()
        self.assertTrue((logit.grad != 0).all())
        self.assertTrue((pred.grad[valid] != 0).all())
        self.assertTrue((pred.grad[~valid] == 0).all())
        self.assertEqual(gt._aux_losses(logit, pred, (event, valid & False, target))[1].item(), 0.)

    def test_visual_auxiliary_feedback(self):
        path = torch.randn(2, 4, 5, 394, requires_grad=True)
        c, point = gt._auxiliary(gt.ContactHead(), path)
        (c.square().mean()+point.square().mean()).backward()
        self.assertTrue((path.grad[..., 384:] == 0).all())
        self.assertGreater(float(path.grad[:, 1:, :, :384].norm()), 0.)


class LabelsTest(unittest.TestCase):
    def test_only_reliable_first_collision_supplies_a_point(self):
        # A rotated cap. World position (200, 310) is local position (10, 0).
        block = Obj(position=(200., 300.), angle=np.pi/2,
                    world_to_local=lambda p: (p[1]-300., 200.-p[0]))
        agent, space = Obj(position=(214., 310.)), Obj(static_body=object())
        log = gd._Log(Obj(agent=agent, block=block))

        def collide(body):
            point = Obj(point_a=(200., 310.), point_b=(199., 310.))
            pair = (Obj(body=body), Obj(body=agent))
            log.post_solve(Obj(shapes=pair, contact_point_set=Obj(points=[point]),
                               is_first_contact=True), space, None)

        for t in range(1, gd.SUBSTEPS+1):
            if t in (50, 51):  # ongoing interval across a segment boundary
                collide(block)
            elif t == 104:
                collide(block)
                collide(block)
            elif t == 207:
                collide(space.static_body)
            log.after_step()
        row = log.labels()
        np.testing.assert_array_equal(row["contact"], [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(row["point_mask"], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(row["point"][0], [10, 0])
        np.testing.assert_array_equal(row["point"][1:], 0.)

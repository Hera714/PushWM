"""Final-frame DINO-WM cost with a shared observation cache for all CEM generations."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import dino_baseline as dino
from . import ground_train, official


@dataclass
class _Prepared:
    owner: object
    current: torch.Tensor
    prop: torch.Tensor
    target: torch.Tensor
    target_prop: torch.Tensor


class GroundScorer:
    """Use 'R' for the published checkpoint or the path to a head-free .pt.

    prepare() handles one batch of observations. score_prepared() can then
    score multiple generations of [B, M, H, 5, 2] relative controls.
    """
    def __init__(self, checkpoint="R", root="work", device="cuda", batch=32):
        root = Path(root)
        dino._source(root)
        self.device = torch.device(device)
        if batch < 1:
            raise ValueError("Use a positive inference batch size")
        self.batch = batch
        if str(checkpoint) == "R":
            self.model = dino._model(device, history_frames=ground_train.HIST)
            official._load_official(self.model, root/"weights/pusht_official_e909f0ce.pth")
        else:
            self.model = ground_train.load_model(checkpoint, device=device, root=root)
        self.model.eval()
        self.vision = dino._Vision(root, device)
        self._cached = {}

    @torch.inference_mode()
    def prepare(self, obs_rgb, prop, goal_rgb, goal_prop):
        obs, goal = np.asarray(obs_rgb), np.asarray(goal_rgb)
        if (obs.ndim != 4 or not len(obs) or obs.shape[1:] != (224, 224, 3)
                or obs.shape != goal.shape or obs.dtype != np.uint8 or goal.dtype != np.uint8):
            raise ValueError("Expected paired [B,224,224,3] uint8 RGB batches")
        b = len(obs)
        p = torch.as_tensor(np.stack((prop, goal_prop)), dtype=torch.float32, device="cpu")
        if p.shape != (2, b, 4) or not torch.isfinite(p).all():
            raise ValueError("Expected two finite [B,4] proprio batches")
        p = dino._normalize(p, torch.zeros(1, 2))[0].to(self.device)
        # Keep a private copy of the RGBs. Callers often mutate a rolling
        # observation buffer in-place. Proprioception is always refreshed.
        missing = [(key, rgb) for key, rgb in (("obs", obs), ("goal", goal))
                   if key not in self._cached or not np.array_equal(rgb, self._cached[key][0])]
        if missing:
            packed = np.concatenate([rgb for _, rgb in missing], axis=0)
            features = torch.cat([self.vision(packed[i:i+64]) for i in range(0, len(packed), 64)])
            for (key, rgb), z in zip(missing, features.split(b)):
                self._cached[key] = (rgb.copy(), z)
        target_prop = self.model.encode_proprio(p[1, :, None])[:, 0]
        return _Prepared(self, self._cached["obs"][1], p[0], self._cached["goal"][1], target_prop)

    @torch.inference_mode()
    def score_prepared(self, ctx, actions):
        if ctx.owner is not self:
            raise ValueError("Prepared tensors belong to a different model")
        batch = self.batch
        a = np.ascontiguousarray(actions, dtype=np.float32)
        if (a.ndim != 5 or a.shape[0] != len(ctx.current) or a.shape[-2:] != (5, 2)
                or min(a.shape) < 1 or not np.isfinite(a).all()):
            raise ValueError("Expected finite relative actions [B,M,H,5,2]")
        b, m, h = a.shape[:3]
        controls = dino._normalize(torch.zeros(1, 4), torch.from_numpy(a))[1]
        controls = controls.reshape(b*m, h, 10).to(self.device)
        rows = torch.arange(b*m, device=self.device) // m
        scores = []
        for i in range(0, b*m, batch):
            index = rows[i:i+batch]
            x, p = ctx.current[index], ctx.prop[index]
            action = controls[i:i+batch]
            initial = {"visual": x[:, None], "proprio": p[:, None]}
            pred, _ = self.model.rollout(initial, action)
            v, aux = pred["visual"][:, -1].float(), pred["proprio"][:, -1].float()
            visual_loss = (v - ctx.target[index]).square().mean((-2, -1))
            proprio_loss = (aux - ctx.target_prop[index]).square().mean(-1)
            scores.append(visual_loss + proprio_loss)
        result = torch.cat(scores).reshape(b, m).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Non-finite DINO-WM scores")
        return result

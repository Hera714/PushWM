"""Reproduce DINO-WM's Push-T validation draw and observation normalization."""
from hashlib import sha256
from io import BytesIO
import random

import numpy as np


N, DRAW_SEED, ID_BASE = 50, 99, 600_000_000
# Exact seq_lengths.pkl values, pinned by digest. No unpickling is needed.
LENGTHS = (104, 111, 161, 114, 150, 94, 86, 122, 92, 126, 76,
           112, 167, 118, 167, 134, 98, 80, 133, 114, 155)
FILES = {
    "seq_lengths.pkl": "ed0218e14c639d254f318419e314799cc063499e6984cd4c080555a004fba40f",
    "states.pth": "7ef3ab74983415802e342642e41bf6429b927d3fff7a54db15da74745dd2fcb0",
    "velocities.pth": "b1e4694152206f34931cc5015dfefb4456608c42d9f6a7f2688d20f2fc90d59b",
    "rel_actions.pth": "c5e04761f261db6f96b2d16db35e5f1d7e42b8d2c507994713c98343d0f685dc",
}
UPSTREAM = {
    "datasets/pusht_dset.py": "7e630c07f34f83ed06d6ccd558d189679ab7869a4cd817ad0199d151ffe939e7",
}
# Frozen pre-simulation float32 tensors. Include the action normalization
# round trip because it changes some controls at floating-point precision.
TENSORS = {
    "requested": "f7c7e9eb2e88c5ca04addb22217b0d8c45190dfad87bf7d19ccac219966bde2d",
    "actions": "9e3c1785c304444e1052388b1a2441a2df1ffb5bdfdc7084759c03a08ea00d6a",
}


def _draw():
    """plan.py: PlanWorkspace.sample_traj_segment_from_dset, traj_len=26."""
    rng = random.Random(DRAW_SEED)
    windows = []
    for _ in range(N):
        limit = -1
        while limit < 0:
            episode = rng.randint(0, len(LENGTHS) - 1)
            limit = LENGTHS[episode] - 26
        windows.append((episode, rng.randint(0, limit)))
    return windows


def _keys(i, episode, offset):
    return dict(split="val", task_id=ID_BASE+i, seed=DRAW_SEED*i+1, index=i,
                episode=episode, source=episode, offset=offset, variant=0)


def _check_inputs(rows):
    for k, expected in TENSORS.items():
        values = np.stack([t[k] for t in rows])
        if values.dtype != np.float32 or sha256(values.tobytes()).hexdigest() != expected:
            raise ValueError(f"Validation tensor mismatch: {k}")


def _sample(read):
    """Use only the pinned val dataset. No simulation-dependent selection."""
    import torch

    def checked(name):
        data = read(name)
        if sha256(data).hexdigest() != FILES[name]:
            raise ValueError(f"Unexpected pusht_noise/val/{name}")
        return data

    def tensor(name):
        return torch.load(BytesIO(checked(name)), map_location="cpu", weights_only=True).float()

    checked("seq_lengths.pkl")
    states = torch.cat((tensor("states.pth"), tensor("velocities.pth")), dim=-1)
    mean = torch.tensor([-0.0087, 0.0068], dtype=torch.float32)
    std = torch.tensor([0.2019, 0.2002], dtype=torch.float32)
    actions = (tensor("rel_actions.pth") / 100.0 - mean) / std
    windows = _draw()
    # plan.py: stack the sampled normalized windows and denormalize before rollout.
    controls = torch.stack([actions[e, t:t+25] for e, t in windows]) * std + mean
    rows = [dict(**_keys(i, e, t), requested=states[e, t].numpy().copy(),
                 actions=controls[i].numpy().copy()) for i, (e, t) in enumerate(windows)]
    _check_inputs(rows)
    return rows


def validation_tasks(root):
    source = root/"repo/external/dino_wm"
    for name, expected in UPSTREAM.items():
        if sha256((source/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Expected upstream DINO-WM 0a9492f source: {name}")
    directory = root/"repo/data/pusht_noise/val"
    return _sample(lambda name: (directory/name).read_bytes())

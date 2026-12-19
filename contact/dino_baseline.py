"""DINOv2 image encoding, grouped raw-video cache and DINO-WM construction."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn


SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
K, SKIP = 5, 5
PATCHES, WIDTH, AUX = 196, 384, 10
VERSION = "dino_wm-0a9492f-hist1-v1"


def _source(root):
    path = str(Path(root) / "repo/external/dino_wm")
    if path not in sys.path:
        sys.path.insert(0, path)


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _save(path, data, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(data, f)
    with path.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


class _Vision:
    def __init__(self, root, device):
        from datasets.img_transforms import default_transform
        from torchvision.transforms import Resize

        weights = Path(root) / "weights/hub/checkpoints/dinov2_vits14_pretrain.pth"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA:
            raise ValueError("Unexpected DINOv2 weights")
        net = torch.hub.load(str(Path(root) / "repo/external/dinov2"),
                             "dinov2_vits14", source="local", pretrained=False)
        net.load_state_dict(_load(weights), strict=True)
        self.net = net.requires_grad_(False).eval().to(device)
        self.device = device
        self.transform = default_transform(224)
        # VWorldModel converts the decoder's stride-16 grid to ViT-S/14.
        self.resize = Resize((224 // 16) * net.patch_size)

    @torch.inference_mode()
    def __call__(self, rgb):
        x = torch.as_tensor(rgb, device=self.device)
        if x.ndim != 4 or x.size(-1) != 3 or x.dtype != torch.uint8:
            raise ValueError("Expected uint8 NHWC RGB images")
        x = self.resize(self.transform(x.permute(0, 3, 1, 2).float() / 255.))
        z = self.net.forward_features(x)["x_norm_patchtokens"]
        if z.shape[1:] != (PATCHES, WIDTH):
            raise ValueError(f"Unexpected DINOv2 features {z.shape}")
        return z


def _normalize(proprio, action):
    # Input actions are in env.step units. Only on-disk rel_actions need /100.
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD

    return ((proprio - PROPRIO_MEAN) / PROPRIO_STD,
            (action - ACTION_MEAN) / ACTION_STD)


@torch.inference_mode()
def cache(args):
    from decord import VideoReader

    start_time = time.monotonic()
    base = args.root / "repo/data/pusht_noise/train"
    xy = _load(base / "states.pth")[..., :2].float()
    velocity = _load(base / "velocities.pth").float()
    action = _load(base / "rel_actions.pth").float() / 100.
    prop, action = _normalize(torch.cat([xy, velocity], -1), action)
    vision = _Vision(args.root, args.device)
    rng = np.random.default_rng(args.seed)
    episodes = args.train_count + args.val_count
    n = episodes * args.windows
    z = torch.empty((n * (K + 1), PATCHES, WIDTH), dtype=torch.float16)
    windows = []
    pending = []
    offset = 0

    def flush():
        nonlocal offset
        for x in torch.cat(pending).split(args.batch):
            z[offset:offset + len(x)].copy_(vision(x).half().cpu())
            offset += len(x)
        pending.clear()

    # Every consecutive 101 episodes share a source state. Reserve groups
    # 80:100 for development, 100:185 for transfer, never cross boundaries.
    assert len(prop) == 185*101
    init = xy[:, 0].reshape(185, 101, 2)
    assert torch.equal(init, init[:, :1].expand_as(init))
    def schedule():
        for first, last, count in ((0, 80, args.train_count), (80, 100, args.val_count)):
            # Short smoke runs do not consume the 800-episode RNG stream.
            # Reuse the first validation video of the full training cache.
            if first == 80 and (args.train_count, args.val_count) == (4, 1):
                yield 8156
                return
            indexes = np.array([rng.permutation(101) + g*101 for g in range(first, last)])
            stop = len(windows) + count * args.windows
            for episode in indexes.T.flat:
                if len(windows) == stop:
                    break
                yield int(episode)
            if len(windows) != stop:
                raise ValueError("Insufficient episodes")
    if args.start_id:
        raise ValueError("Use start-id zero for grouped splits")
    for idx in schedule():
        reader = VideoReader(str(base / f"obses/episode_{idx:03d}.mp4"), num_threads=1)
        # The last observation is at t+25. No action at t+25 is used.
        available = min(len(reader), prop.size(1), action.size(1) + 1) - K * SKIP
        if available < args.windows:
            continue
        starts = sorted(rng.choice(available, args.windows, replace=False).tolist())
        times = [t + j * SKIP for t in starts for j in range(K + 1)]
        frames = reader.get_batch(times)
        if not isinstance(frames, torch.Tensor):
            frames = torch.from_numpy(frames.asnumpy())
        pending.append(frames)
        windows.extend((idx, t) for t in starts)
        if len(pending) * args.windows * (K + 1) >= args.batch:
            flush()
        if len(windows) == n:
            break
        if len(windows) % (64 * args.windows) == 0:
            print(f"cached {len(windows)}/{n} windows", flush=True)
    if len(windows) != n:
        raise ValueError(f"Only found {len(windows)} of {n} windows")
    if pending:
        flush()
    if offset != len(z):
        raise RuntimeError("Feature/window count mismatch")
    ids, t = torch.tensor(windows).T
    p = prop[ids[:, None], t[:, None] + torch.arange(K + 1) * SKIP]
    a = action[ids[:, None], t[:, None] + torch.arange(K * SKIP)].reshape(n, K, SKIP * 2)
    if not all(torch.isfinite(v).all() for v in (p, a)) or not all(
            torch.isfinite(v).all() for v in z.split(128)):
        raise ValueError("Non-finite cache")
    split = args.train_count * args.windows
    meta = dict(version=VERSION, encoder_sha256=SHA, dataset="pusht_noise/train",
                train_windows=split, dev_windows=n-split, windows_per_episode=args.windows,
                frameskip=SKIP, seed=args.seed, cache_dtype="float16",
                extraction_seconds=time.monotonic()-start_time)
    _save(args.out, dict(meta=meta, windows=windows, z=z.reshape(n, K+1, PATCHES, WIDTH),
                         proprio=p, action=a), {**meta, "episode_start_pairs": windows})
    print(json.dumps(meta), flush=True)


class _CachedEncoder(nn.Identity):
    # Skip VWorldModel's RGB resizing. Inputs here are already patch tokens.
    name, emb_dim = "cached", WIDTH


@contextmanager
def _mask_device(device):
    """Only redirect the pinned upstream constructor's mask.to('cuda') on CPU."""
    dev = torch.device(device)
    if dev.type == "cuda":
        with torch.cuda.device(device):
            yield
        return
    if dev.type != "cpu":
        raise ValueError(f"Unsupported DINO-WM device {device}")
    from models import vit
    from unittest.mock import patch
    digest = hashlib.sha256(Path(vit.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != "60c77bdb03f3b2d565bfdb1695c9c193a802236763d33a03e79ed382b51f0670":
        raise RuntimeError("Recheck the attention mask for this upstream ViT version")
    make_mask = vit.generate_mask_matrix

    class CpuMask:
        def __init__(self, patches, frames):
            self.tensor = make_mask(patches, frames)
            causal = torch.ones(frames, frames).tril()
            expected = causal.repeat_interleave(patches, 0).repeat_interleave(patches, 1)
            torch.testing.assert_close(self.tensor, expected[None, None], atol=0, rtol=0)

        def to(self, target):
            if target != "cuda":
                raise RuntimeError("Unexpected upstream mask conversion")
            return self.tensor

    with patch.object(vit, "generate_mask_matrix", CpuMask):
        yield


def _model(device, history_frames=3):
    from models.proprio import ProprioceptiveEmbedding
    from models.vit import ViTPredictor
    from models.visual_world_model import VWorldModel

    with _mask_device(device):
        model = VWorldModel(
            image_size=224, num_hist=history_frames, num_pred=1,
            encoder=_CachedEncoder(), decoder=None,
            proprio_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=4, emb_dim=AUX),
            action_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=SKIP*2, emb_dim=AUX),
            predictor=ViTPredictor(num_patches=PATCHES, num_frames=history_frames, dim=WIDTH+2*AUX,
                                   depth=6, heads=16, mlp_dim=2048, pool="mean",
                                   dropout=0.1, emb_dropout=0.),
            proprio_dim=AUX, action_dim=AUX, concat_dim=1,
            num_action_repeat=1, num_proprio_repeat=1,
            train_encoder=False, train_predictor=True, train_decoder=False)
    model.to(device)
    model.eval()
    return model

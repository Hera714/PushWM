"""Stream paired simulations into frozen DINOv2 feature caches."""
from functools import partial
from multiprocessing import get_context
import time

import numpy as np
import torch

from . import dino_baseline as dino, ground_data as gd, ground_train as gt


def convert(data, expected_ids, boundary):
    ids, seeds = data["ids"], data["seeds"]
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(data["is_val"], ids >= boundary)
    contact, reliable = data["contact"], data["point_mask"]
    if np.any(reliable & (~contact | data["continuing"] | data["multiple"])):
        raise ValueError("Invalid point mask")
    point = data["point"]
    point[reliable] = (point[reliable] - [0., 60.]) / 60.
    point[~reliable] = 0.
    if not np.isfinite(point).all() or np.abs(point).max() > 1.0001:
        raise ValueError("Local point outside T")
    state = torch.from_numpy(data["states"][:, ::5].copy()).float()
    p, a = dino._normalize(state[:, :, [0, 1, 5, 6]], torch.from_numpy(data["actions"]).float())
    if not all(torch.isfinite(x).all() for x in (p, a, state)):
        raise ValueError("Nonfinite inputs")
    return dict(ids=torch.from_numpy(ids), seeds=torch.from_numpy(seeds), state=state,
                proprio=p.float(), action=a.reshape(len(ids), 5, 10).float(),
                point=torch.from_numpy(point).float(), mask=torch.from_numpy(reliable).float(),
                contact=torch.from_numpy(contact).float())


def _compare_parent(parent, sl, selected, data):
    """Check the other branch against the exact original cached train record."""
    for name in ("ids", "seeds"):
        if not torch.equal(selected[name], parent[name][sl]):
            raise ValueError(f"Different {name} for original and alternative")
    ref = torch.from_numpy(data["reference_actions"]).float()
    norm = dino._normalize(torch.zeros(1, 4), ref)[1].reshape(len(ref), 5, 10)
    for name, expected, got in [
        ("initial state", parent["state"][sl, 0], selected["state"][:, 0]),
        ("initial proprio", parent["proprio"][sl, 0], selected["proprio"][:, 0]),
        ("parent action", parent["action"][sl], norm),
        ("same release", norm[:, -1], selected["action"][:, -1]),
    ]:
        if not torch.equal(expected, got):
            raise ValueError(f"Mismatch in {name} at {sl}")
    if (norm == selected["action"]).all(dim=2).all(dim=1).any():
        raise ValueError("Identical actions in paired training data")


def read_twins(path, parent):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    m, base = data["meta"], parent["meta"]
    n = m["train_windows"]
    if (m["version"] != "contact-twins-cache-v1" or m["dev_windows"] != 0
            or not 0 < n <= base["train_windows"] or m["verified_parent_rows"] != n
            or m["encoder_sha256"] != base["encoder_sha256"]
            or m["parent_manifest_sha256"] != base["manifest_sha256"]
            or m["frameskip"] != base["frameskip"]):
        raise ValueError("Training-only branch cache does not match the training split")
    for k in ("ids", "seeds", "z", "proprio", "action", "mask", "point", "contact", "state"):
        if data[k].shape != parent[k][:n].shape:
            raise ValueError("Mismatched twin dimension: " + k)
    for k in ("ids", "seeds"):
        if not torch.equal(data[k], parent[k][:n]) or data[k].unique().numel() != n:
            raise ValueError("Nonunique or misaligned twin " + k)
    for k in ("z", "state", "proprio"):
        if not torch.equal(data[k][:, 0], parent[k][:n, 0]):
            raise ValueError("Starting condition must be identical: " + k)
    data["mask"] = data["mask"].bool()
    if (data["mask"] & ~data["contact"].bool()).any() or not torch.isfinite(data["point"]).all():
        raise ValueError("Unreliable contact labels")
    if not torch.equal(data["action"][:, -1], parent["action"][:n, -1]):
        raise ValueError("Not the same final action segment")
    return data


def batches(fn, ids, size, workers):
    """Queue a bounded number of RGB frames in deterministic trajectory order."""
    if workers < 1 or size < 1:
        raise ValueError("Workers and batch size must be positive")
    with get_context("spawn").Pool(workers) as pool:
        for i in range(0, len(ids), size):
            yield pool.map(fn, ids[i:i+size], chunksize=2)


@torch.inference_mode()
def encode(root, out, train, dev, workers, device, twin_parent=None, batch=96):
    """Encode all six observations. A paired branch uses training indices only."""
    twin = twin_parent is not None
    if not 0 < train <= gd.VAL_START or not 0 <= dev <= gd.TOTAL-gd.VAL_START or twin != (dev == 0):
        raise ValueError("Incorrect split for simulation data")
    parent = gt._read(twin_parent, True) if twin else None
    if twin and train > parent["meta"]["train_windows"]:
        raise ValueError("Paired examples outside training range")
    dino._source(root)
    vision = dino._Vision(root, device)
    z = torch.empty(train+dev, 6, dino.PATCHES, dino.WIDTH, dtype=torch.float16)
    offset, chunks, start = 0, [], time.monotonic()
    ids = list(range(train)) + list(range(gd.VAL_START, gd.VAL_START+dev))
    sample = partial(gd.sample, twin=twin)
    for rows in batches(sample, ids, 64, workers):
        data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        sl = slice(offset, offset+len(rows))
        expected_ids = np.asarray(ids[sl])
        selected = convert(data, expected_ids, gd.VAL_START)
        if twin:
            _compare_parent(parent, sl, selected, data)
        frames = data["rgb"].reshape(-1, 224, 224, 3)
        flat = z[sl].flatten(0, 1)
        for j in range(0, len(frames), batch):
            features = vision(frames[j:j+batch]).half()
            if not torch.isfinite(features).all():
                raise ValueError("Nonfinite DINOv2 features")
            flat[j:j+len(features)].copy_(features)
        if twin:
            # Identical starting frames must use exactly the same tokens even
            # in the presence of small batch-dependent GPU rounding differences.
            delta = z[sl, 0].float() - parent["z"][sl, 0].float()
            if not torch.isfinite(delta).all() or float(delta.square().mean()) > 1.e-5:
                raise ValueError("Starting image feature mismatch")
            z[sl, 0].copy_(parent["z"][sl, 0])
        chunks.append(selected)
        offset += len(rows)
        if offset % 1024 == 0 or offset == len(ids):
            print("encoded", out.name, offset, "/", len(ids),
                  "seconds", round(time.monotonic()-start, 1), flush=True)
    tensors = {k: torch.cat([part[k] for part in chunks]) for k in chunks[0]}
    if offset != len(ids) or tensors["seeds"].unique().numel() != len(ids):
        raise ValueError("Missing or repeated trajectory seeds")
    meta = dict(version="contact-cache-v1", train_windows=train, dev_windows=dev,
                encoder_sha256=dino.SHA, frameskip=5, cache_dtype="float16",
                manifest_sha256=gt._hash(*tensors.values()), device=device,
                point_transform="(T_local_px-[0,60])/60, masked entries zero",
                extraction_seconds=time.monotonic()-start)
    if twin:
        meta.update(version="contact-twins-cache-v1", verified_parent_rows=train,
                    parent_manifest_sha256=parent["meta"]["manifest_sha256"])
    dino._save(out, dict(meta=meta, z=z, **tensors), meta)
    check = torch.load(out, map_location="cpu", mmap=True, weights_only=True)
    some = [0, train-1, len(ids)-1]
    for key, tensor in dict(z=z, **tensors).items():
        if check[key].shape != tensor.shape or not torch.equal(check[key][some], tensor[some]):
            raise ValueError(f"Reload mismatch {key}")

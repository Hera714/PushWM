"""Fit PCA and fixed visual-only linear and MLP readouts on training observations."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np


VERSION = "visual-readout-pca-v1"
HORIZONS = (5, 10, 15, 20, 25)
PROBES = ("linear", "mlp")


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    import torch
    from contact import ground_train as gt

    data = gt._read(path, labeled=True)  # weights_only, CPU mmap, validates labels and encoder
    state = data["state"]
    if tuple(state.shape) != (len(data["z"]), 6, 7) or not torch.isfinite(state).all():
        raise ValueError("Expected finite simulator states [windows,6,7]")
    for key in ("ids", "seeds"):
        if key in data and (data[key].shape != (len(state),) or data[key].unique().numel() != len(state)):
            raise ValueError(f"Repeated or malformed source {key}")
    return data


def _signature(data):
    """Bind the probe to the training split and encoder without hashing 12 GB."""
    from contact import ground_train as gt

    m = data["meta"]
    n = m["train_windows"]
    labels = gt._hash(*(data[k][:n] for k in ("state", "contact", "mask", "point")))
    sampled = gt._hash(data["z"][:n:max(1, n // 16), 0])
    return dict(encoder_sha256=m["encoder_sha256"], train_windows=n,
                dev_windows=m["dev_windows"], train_labels_sha256=labels,
                sampled_train_features_sha256=sampled)


def _basis(train_z, rank, calibration, device):
    """One affine channel map for all 196 spatial locations, with patch means.

    Accumulate channel covariance in bounded chunks from evenly spaced training
    windows. Do the small symmetric eigendecomposition on CPU. The linear probe
    remains affine in raw patch tokens, with no learned nonlinear front end.
    """
    import torch

    n, frames, patches, channels = train_z.shape
    if not 0 < rank <= channels or calibration < 1:
        raise ValueError("Invalid PCA rank or calibration count")
    m = min(n, calibration)
    indices = ((2 * torch.arange(m) + 1) * n) // (2 * m)
    sums = torch.zeros(patches, channels, device=device, dtype=torch.float64)
    second = torch.zeros(channels, channels, device=device, dtype=torch.float64)
    for ids in indices.split(32):
        x = train_z.index_select(0, ids).to(device=device, dtype=torch.float32)
        sums += x.sum((0, 1))
        flat = x.flatten(0, 2)
        second += flat.T @ flat
    center = sums / (frames * m)
    cov = (second / (frames * m) - center.T @ center) / patches
    vals, vecs = torch.linalg.eigh(cov.cpu())
    if not torch.isfinite(vals).all() or vals[-1] <= 0:
        raise ValueError("Nonfinite or degenerate training PCA")
    selected = vals[-rank:].clamp_min(float(vals[-1]) * 1e-5)
    scale = vecs[:, -rank:] / selected.sqrt()
    retained = vals[-rank:].clamp_min(0).sum() / vals.clamp_min(0).sum()
    return center.float(), scale.float().to(device), float(retained)


def _project(x, center, scale):
    return ((x.float() - center) @ scale).flatten(-2)


def _heads(width, hidden):
    from torch import nn

    def readout(arch, inp, out):
        if arch == "linear":
            return nn.Linear(inp, out)
        return nn.Sequential(nn.Linear(inp, hidden), nn.GELU(),
                             nn.Dropout(.1), nn.Linear(hidden, out))

    return nn.ModuleDict({
        arch: nn.ModuleDict({"pose": readout(arch, width, 6),
                             "pair": readout(arch, 2 * width, 3)})
        for arch in PROBES
    })


def _forward(heads, x):
    import torch

    # Include each interval's start, not the original t=0 for every pair.
    pairs = torch.cat((x[:, :-1], x[:, 1:] - x[:, :-1]), dim=-1)
    return {k: (h["pose"](x), h["pair"](pairs)) for k, h in heads.items()}


def _pose_labels(state):
    import torch

    theta = state[..., 4:5]
    return torch.cat(((state[..., :4] - 256.) / 64., theta.cos(), theta.sin()), dim=-1)


def _train(data, args):
    import torch
    from torch.nn import functional as F
    from contact import ground_train as gt

    torch.manual_seed(args.seed)
    n = data["meta"]["train_windows"]
    z = data["z"][:n]
    center, scale, retained = _basis(z, args.pca_dim, args.calibration, args.device)
    width = center.size(0) * scale.size(1)
    # Sequential scan of the memory map. The default projected training cache
    # occupies ~0.90 GiB on device instead of staging the full token archive.
    features = torch.empty((n, 6, width), device=args.device, dtype=torch.float16)
    for i in range(0, n, 64):
        features[i:i+64] = _project(z[i:i+64].to(args.device), center, scale)
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite projected training tokens")
    target = _pose_labels(data["state"][:n].to(args.device).float())
    labels = [data[k][:n].to(args.device) for k in ("contact", "mask", "point")]
    if not labels[0].any() or labels[0].bool().all() or not labels[1].any():
        raise ValueError("Need both contact classes and reliable points on train")
    heads = _heads(width, args.hidden).to(args.device)
    optim = torch.optim.AdamW(heads.parameters(), lr=args.lr, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs)
    history = []
    for epoch in range(args.epochs):
        means = torch.zeros((2, 3), device=args.device)
        for ids in torch.randperm(n, device=args.device).split(args.batch):
            optim.zero_grad(set_to_none=True)
            pred = _forward(heads, features[ids].float())
            y = tuple(a[ids] for a in labels)
            losses = []
            for k in PROBES:
                state, pair = pred[k]
                ce, loc = gt._aux_losses(pair[..., 0], pair[..., 1:], y)
                losses.append(torch.stack((F.mse_loss(state, target[ids]), ce, loc)))
            losses = torch.stack(losses)
            losses.sum().backward()
            optim.step()
            means += losses.detach() * len(ids)
        scheduler.step()
        if not torch.isfinite(means).all():
            raise RuntimeError(f"Nonfinite training loss at epoch {epoch+1}")
        log = dict(epoch=epoch+1, **dict(zip(PROBES, (means / n).tolist())))
        print(json.dumps(log), flush=True)
        history.append(log)
    return dict(center=center.cpu(), scale=scale.cpu(), heads=heads.cpu().state_dict(),
                variance_retained=retained, history=history)


def fit(args):
    import torch

    out = args.out
    if out.suffix != ".pt" or out.exists() or out.with_suffix(".json").exists():
        raise ValueError("Choose a new .pt path for the shared probes")
    if min(args.batch, args.epochs, args.hidden, args.lr) <= 0:
        raise ValueError("Invalid training configuration")
    start = time.monotonic()
    data = _read(args.cache)
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    result = _train(data, args)
    meta = dict(version=VERSION, signature=_signature(data), seed=args.seed,
                cache=str(args.cache), pca_dim=args.pca_dim, hidden=args.hidden,
                calibration=min(args.calibration, data["meta"]["train_windows"]),
                batch=args.batch, epochs=args.epochs, lr=args.lr, weight_decay=.01,
                input="train-only patch-centered PCA, whitened channels, spatially flattened",
                labels="((ax,ay,bx,by)-256)/64,cos(theta),sin(theta); pair: contact,(uv-[0,60])/60",
                loss_order=["pose_mse", "contact_bce", "reliable_point_smooth_l1"],
                torch_version=str(torch.__version__), seconds=time.monotonic() - start,
                peak_gpu_bytes=(torch.cuda.max_memory_allocated(args.device)
                                if torch.device(args.device).type == "cuda" else None))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        torch.save({**result, "meta": meta}, f)
    summary = {**meta, "probe_sha256": _sha(out), "history": result["history"],
               "variance_retained": result["variance_retained"]}
    with out.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print("fit", out, summary["probe_sha256"], "seconds", meta["seconds"], flush=True)


def _world(label, path, args):
    import torch
    from contact import dino_baseline as dino, ground_train as gt, official

    dino._source(args.root)
    if label == "R":
        model = dino._model(args.device, history_frames=gt.HIST)
        official._load_official(model, path)
        info = dict(checkpoint_sha256=official.SHA256)
    else:
        m = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["meta"]
        if m["group"] != label or m["encoder_sha256"] != dino.SHA or m["init_sha256"] != official.SHA256:
            raise ValueError(f"Mislabeled arm or different initialization: {path}")
        model = gt.load_model(path, device=args.device, root=args.root)
        info = dict(checkpoint_sha256=_sha(path), seed=m["seed"], steps=m["steps"])
    # VWorldModel overrides eval() for its submodules and returns None.
    # Keep the model itself; None denotes only the real-feature reference.
    model.requires_grad_(False)
    model.eval()
    return model, dict(path=str(path), **info)


def _ap(contact, logits):
    """Noninterpolated average precision at distinct thresholds, ties grouped."""
    if not contact.any() or contact.all():
        return None  # no meaningful ranking task within this stratum
    order = np.argsort(-logits, kind="stable")
    s = logits[order]
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(contact[order])[last]
    precision = tp / (np.flatnonzero(last) + 1)
    return float(np.dot(np.diff(np.r_[0, tp]), precision) / tp[-1])


def _strata(contact):
    previous = np.cumsum(contact, axis=1) - contact
    return {"all": np.ones_like(contact, bool), "pre": previous == 0, "post": previous > 0,
            "before": (previous == 0) & ~contact, "first": (previous == 0) & contact}


def _metrics(pred, labels):
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite readout predictions")
    truth = labels["state"][:, 1:]
    contact = labels["contact"].astype(bool)
    mask = labels["mask"].astype(bool)
    dxy = pred[..., :4] * 64. + 256. - truth[..., :4]
    da = np.arctan2(pred[..., 5], pred[..., 4]) - truth[..., 4]
    errors = {
        "agent_px": np.linalg.norm(dxy[..., :2], axis=-1),
        "block_px": np.linalg.norm(dxy[..., 2:], axis=-1),
        "angle_deg": np.abs(np.rad2deg(np.arctan2(np.sin(da), np.cos(da)))),
    }
    point = np.zeros_like(pred[..., 6])
    point[mask] = 60. * np.linalg.norm(pred[..., 7:][mask] - labels["point"][mask], axis=-1)

    def row(idx):
        y = contact[idx]
        valid = mask & idx
        return dict(n=int(y.size), positives=int(y.sum()), point_n=int(valid.sum()),
                    contact_rate=float(y.mean()) if y.size else None,
                    contact_auprc=_ap(y, pred[..., 6][idx]),
                    point_px=float(point[valid].mean()) if valid.any() else None,
                    **{k: float(v[idx].mean()) if y.size else None for k, v in errors.items()})

    strata = _strata(contact)
    table = {"pooled": {k: row(m) for k, m in strata.items()}}
    for j, t in enumerate(HORIZONS):
        table[str(t)] = {k: row(m & (np.arange(5) == j)) for k, m in strata.items()}
    return table

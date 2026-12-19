"""Fine-tune the Push-T DINO-WM with optional train-only contact supervision.

Only the original world model parameters are needed for planning. Training
uses a separate contact head that never participates in candidate scoring.
"""
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from contact import dino_baseline as dino
from contact import official


VERSION = "ground-dino-hist3-v1"
HIST = 3


def load_model(path, device="cuda", root="work"):
    """Recreate the head-free VWorldModel. Feed cached DINO patch tokens."""
    dino._source(root)
    data = dino._load(path)
    if data["meta"]["version"] != VERSION or data["meta"]["history_frames"] != HIST:
        raise ValueError("Incompatible DINO-WM checkpoint")
    model = dino._model(device, history_frames=HIST)
    model.load_state_dict(data["model"], strict=True)
    model.eval()
    return model


class ContactHead(nn.Module):
    """Pool per-patch visual changes. Inputs contain only the 384 visual channels."""
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(2*dino.WIDTH, 96), nn.SiLU(),
                                   nn.Linear(96, 64), nn.SiLU())
        self.attention = nn.Linear(64, 1)
        self.readout = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, before, after):
        features = self.local(torch.cat((before, after - before), -1))
        weights = self.attention(features).softmax(-2)
        pooled = torch.cat(((weights * features).sum(-2), features.amax(-2)), -1)
        out = self.readout(pooled).float()
        return out[..., 0], out[..., 1:]


def _rollout(model, initial, proprio0, actions, recompute=False):
    # Functional equivalent of VWorldModel.rollout: never modify the prediction
    # in-place. Preserve each predicted patch's own proprio channels in history.
    first = model.encode({"visual": initial, "proprio": proprio0}, actions[:, :1])
    state = first[..., :-dino.AUX]
    context, predicted = [first], [state]
    for t in range(actions.size(1)):
        if t:
            act = model.encode_act(actions[:, t:t+1])[:, :, None].expand(-1, -1, state.size(2), -1)
            context.append(torch.cat((state, act), dim=-1))
        x = torch.cat(context[-HIST:], dim=1)
        y = checkpoint(model.predict, x, use_reentrant=False) if recompute else model.predict(x)
        state = y[:, -1:, :, :-dino.AUX]
        predicted.append(state)
    return torch.cat(predicted, dim=1)


def _latent_loss(model, path, z, proprio):
    # Original z_loss weights all 384 visual and 10 tiled proprio channels
    # equally. Future observations are used only as stop-gradient targets.
    with torch.no_grad():
        p = model.encode_proprio(proprio[:, 1:])[:, :, None].expand(-1, -1, z.size(2), -1)
        target = torch.cat((z[:, 1:], p), -1)
    return F.mse_loss(path[:, 1:].float(), target.float())


def _auxiliary(head, path):
    v = path[..., :dino.WIDTH]
    return head(v[:, :-1], v[:, 1:])


def _aux_losses(logit, xy, labels):
    event, mask, point = labels
    bce = F.binary_cross_entropy_with_logits(logit, event.float(), reduction="mean")
    # Invalid positions may be NaN. They must not enter the loss function.
    safe = torch.where(mask[..., None], point, torch.zeros_like(point))
    residual = F.smooth_l1_loss(xy, safe, reduction="none").mean(-1)
    return bce, (residual * mask).sum() / mask.sum().clamp_min(1)


def _hash(*items):
    h = hashlib.sha256()
    for item in items:
        h.update(item.contiguous().numpy().tobytes())
    return h.hexdigest()


def _read(path, labeled):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = data["meta"]
    n, m = meta["train_windows"], meta["dev_windows"]
    if (n < 1 or m < 1 or meta["frameskip"] != dino.SKIP
            or meta["encoder_sha256"] != dino.SHA):
        raise ValueError(f"Invalid cache metadata in {path}")
    shapes = dict(z=(n+m, 6, dino.PATCHES, dino.WIDTH), action=(n+m, 5, 10),
                  proprio=(n+m, 6, 4))
    if labeled:
        if meta["version"] != "contact-cache-v1":
            raise ValueError("Expected contact-cache-v1")
        shapes.update(contact=(n+m, 5), mask=(n+m, 5), point=(n+m, 5, 2))
    else:
        groups = [i//101 for i, _ in data["windows"]]
        if (len(groups) != n+m or set(groups[:n]) & set(groups[n:])
                or min(groups) < 0 or max(groups) >= 100):
            raise ValueError("Overlapping or reserved raw Push-T source groups")
    if any(tuple(data[k].shape) != shape for k, shape in shapes.items()):
        raise ValueError(f"Unexpected tensor dimensions in {path}")
    if labeled:
        y, mask = data["contact"], data["mask"]
        if not ((y == 0) | (y == 1)).all() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Non-binary contact/mask")
        data["mask"] = mask.bool()
        if (data["mask"] & ~y.bool()).any() or not torch.isfinite(data["point"][data["mask"]]).all():
            raise ValueError("Reliable points must be finite and positive for contact")
    return data


def _schedule(sim, raw, args):
    n_raw = int(args.batch * args.raw_fraction + .5) if raw is not None else 0
    if n_raw >= args.batch or (raw is not None and args.raw_fraction > 0 and not n_raw):
        raise ValueError("Batch too small for the requested labeled/unlabeled mixture")
    g = torch.Generator().manual_seed(args.seed)
    def draw(cache, count):
        return torch.randint(cache["meta"]["train_windows"], (args.steps, count), generator=g)
    ids = draw(sim, args.batch - n_raw)
    if n_raw:
        ids = torch.cat((ids, draw(raw, n_raw)), 1)
    starts = torch.randint(6 - args.horizon, ids.shape, generator=g)
    return ids, starts, args.batch - n_raw


def _batch(sim, raw, indices, starts, ns, h, device):
    # All supervision corresponds to the labeled prefix. The raw suffix is
    # included in the DINO-WM loss only and cannot act as a set of negatives.
    frames = starts[:, None] + torch.arange(h + 1)
    def get(key):
        times = frames if key in ("z", "proprio") else frames[:, :h]
        x = sim[key][indices[:ns, None], times[:ns]]
        if ns < len(indices) and key in ("z", "proprio", "action"):
            extra = raw[key][indices[ns:, None], times[ns:]]
            x = torch.cat((x, extra))
        return x.to(device)
    batch = (get("z").float(), get("proprio").float(), get("action").float())
    return batch, (get("contact"), get("mask"), get("point"))


@torch.no_grad()
def _check_rollout(model, batch):
    model.eval()
    z, p, a = batch
    path = _rollout(model, z[:, :1], p[:, :1], a)
    obs = {"visual": z[:, :1], "proprio": p[:, :1]}
    _, upstream = model.rollout(obs, a)
    expected = upstream[..., :-dino.AUX]
    torch.testing.assert_close(path, expected, atol=1e-5, rtol=1e-5)
    return float((path - expected).abs().max()), path


def _gradient_check(model, head, sim, args):
    if args.group == "A":
        return {}
    n = sim["meta"]["train_windows"]
    ids = torch.nonzero(sim["mask"][:n] if args.group == "C" else sim["contact"][:n])
    if not len(ids):
        raise ValueError("No suitable training contact for gradient check")
    i, t = ids[0].tolist()
    h = args.horizon
    (z, p, a), labels = _batch(sim, None, torch.tensor([i]), torch.tensor([min(t, 5-h)]),
                               1, h, args.device)
    model.eval()
    path = _rollout(model, z[:, :1], p[:, :1], a)
    losses = _aux_losses(*_auxiliary(head, path), labels)
    report = {}
    for name, loss in zip(("contact", "point") if args.group == "C" else ("contact",), losses):
        g = torch.autograd.grad(loss, model.predictor.pos_embedding, retain_graph=True)[0]
        norm = float(g.norm())
        if not np.isfinite(norm) or norm <= 0.:
            raise RuntimeError(f"No finite {name} gradient to DINO-WM predictor")
        report[name + "_to_predictor_l2"] = norm
    return report


def _ap(event, score):
    # Average precision using distinct score thresholds, including ties.
    y = event.numpy().astype(bool)
    if not y.any():
        return None
    s = score.numpy()
    order = np.argsort(-s, kind="stable")
    last = np.r_[s[order][1:] != s[order][:-1], True]
    tp = np.cumsum(y[order])[last]
    precision = tp / (np.flatnonzero(last) + 1)
    return float(np.dot(np.diff(np.r_[0, tp]), precision) / tp[-1])


@torch.inference_mode()
def _evaluate(model, head, data, args):
    model.eval()
    n = data["meta"]["train_windows"]
    count = data["meta"]["dev_windows"]
    if args.dev_limit:
        count = min(count, args.dev_limit)
    errors, logits, points = [], [], []
    for start in range(n, n + count, args.eval_batch):
        sl = slice(start, min(n + count, start + args.eval_batch))
        z, p, a = (data[k][sl].to(args.device).float() for k in ("z", "proprio", "action"))
        path = _rollout(model, z[:, :1], p[:, :1], a)
        vis = (path[:, 1:, :, :dino.WIDTH] - z[:, 1:]).square().mean((-1, -2))
        prop = (path[:, 1:, 0, dino.WIDTH:] - model.encode_proprio(p[:, 1:])).square().mean(-1)
        errors.append(torch.stack((vis, prop), -1))
        if "contact" in data and args.group != "A":
            c, xy = _auxiliary(head, path)
            logits.append(c)
            points.append(xy)
    mse = torch.cat(errors).mean(0).cpu()
    result = dict(windows=count, control_steps=[5, 10, 15, 20, 25],
                  visual_mse_by_step=mse[:, 0].tolist(), proprio_mse_by_step=mse[:, 1].tolist())
    if logits:
        sl = slice(n, n + count)
        y = data["contact"][sl].flatten()
        s = torch.cat(logits).cpu().flatten()
        result.update(positive_count=int(y.sum()), intervals=len(y),
                      prevalence=float(y.float().mean()), contact_average_precision=_ap(y, s),
                      contact_bce=float(F.binary_cross_entropy_with_logits(s, y.float())))
        if args.group == "C":
            mask = data["mask"][sl]
            d = (torch.cat(points).cpu()[mask] - data["point"][sl][mask]).norm(dim=-1) * 60.
            result.update(reliable_count=len(d), point_error_sim=float(d.mean()) if len(d) else None)
    return result


def fit(args):
    dino._source(args.root)
    torch.manual_seed(args.seed)
    if min(args.steps, args.batch, args.eval_batch, args.log_every) < 1 or args.dev_limit < 0:
        raise ValueError("Use positive training budgets and nonnegative development limit")
    if not (0 <= args.raw_fraction < 1 and args.lr > 0 and args.lambda_c >= 0 and args.lambda_r >= 0):
        raise ValueError("Invalid training parameters")
    if args.out.suffix != ".pt":
        raise ValueError("Use a fresh .pt checkpoint path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    curve, aux = args.out.with_suffix(".curve.jsonl"), args.out.with_suffix(".aux.pt")
    if any(p.exists() for p in (args.out, curve, aux, args.out.with_suffix(".json"))):
        raise FileExistsError("Choose a fresh output prefix")
    sim = _read(args.cache, True)
    raw = _read(args.raw_cache, False) if args.raw_cache else None
    n = sim["meta"]["train_windows"]
    original = _hash(sim["contact"][:n], sim["mask"][:n], sim["point"][:n])
    ids, starts, ns = _schedule(sim, raw, args)
    device = torch.device(args.device)
    model = dino._model(device, history_frames=HIST)
    official._load_official(model, args.root / "weights/pusht_official_e909f0ce.pth")
    # Construct the identical optional branch in all four arms. Only supervised arms
    # update it. Reseed before training to match dropout across arms.
    head = ContactHead().to(device)
    checked = _batch(sim, None, torch.tensor([0]), torch.tensor([0]), 1, 5, device)[0]
    start_delta, _ = _check_rollout(model, checked)
    gradients = _gradient_check(model, head, sim, args)
    print("upstream rollout max absolute difference", start_delta, "gradient check", gradients, flush=True)
    model.train()
    params = list(model.parameters())
    optim = torch.optim.AdamW([{"params": params}, {"params": head.parameters(), "lr": args.head_lr}],
                              lr=args.lr, weight_decay=args.weight_decay)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    wc = args.lambda_c if args.group != "A" else 0.
    wr = args.lambda_r if args.group == "C" else 0.
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    means = torch.zeros(5, device=device)
    last, history = 0, []
    with curve.open("x", encoding="utf8") as f:
        for step in range(1, args.steps + 1):
            (z, p, a), labels = _batch(sim, raw, ids[step-1], starts[step-1], ns, args.horizon, device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                path = _rollout(model, z[:, :1], p[:, :1], a, args.recompute)
                base = _latent_loss(model, path, z, p)
                ce = point = base.new_zeros(())
                if args.group != "A":
                    ce, loc = _aux_losses(*_auxiliary(head, path[:ns]), labels)
                    if args.group == "C":
                        point = loc
                loss = base + wc * ce + wr * point
            loss.backward()
            norm = nn.utils.clip_grad_norm_(params, args.clip)
            nn.utils.clip_grad_norm_(head.parameters(), args.clip)
            optim.step()
            means += torch.stack((loss.detach(), base.detach(), ce.detach(), point.detach(), norm))
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                values = (means / (step - last)).tolist()
                if not np.isfinite(values).all():
                    raise RuntimeError(f"Nonfinite losses at step {step}")
                row = dict(step=step, train_total=values[0], train_latent=values[1],
                           contact_bce=values[2] if wc else None,
                           point_smooth_l1=values[3] if wr else None,
                           trunk_grad_norm=values[4], seconds=time.monotonic()-t0)
                line = json.dumps(row)
                print(line, file=f, flush=True)
                print(line, flush=True)
                history.append(row)
                means.zero_()
                last = step

    info = dict(version=VERSION, history_frames=HIST, group=args.group, seed=args.seed,
                init_sha256=official.SHA256, encoder_sha256=dino.SHA, cache=args.cache.name,
                raw_cache=args.raw_cache.name if raw is not None else None,
                sim_train_windows=n, sim_dev_windows=sim["meta"]["dev_windows"],
                steps=args.steps, batch=args.batch, supervised_batch=ns, horizon=args.horizon,
                lr=args.lr, head_lr=args.head_lr, weight_decay=args.weight_decay, clip=args.clip,
                lambda_c=wc, lambda_r=wr, recompute=args.recompute, dev_limit=args.dev_limit,
                eval_batch=args.eval_batch, precision="bf16 autocast" if bf16 else "fp32",
                train_seconds=history[-1]["seconds"], peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                train_schedule_sha256=_hash(ids, starts), train_labels_original_sha256=original,
                train_labels_used_sha256=_hash(sim["contact"][:n], sim["mask"][:n], sim["point"][:n]),
                train_positive=int(sim["contact"][:n].sum()), train_reliable=int(sim["mask"][:n].sum()))
    with args.out.open("xb") as f:
        torch.save({"meta": info, "model": model.state_dict()}, f)
    if args.group != "A":
        with aux.open("xb") as f:
            torch.save({"meta": info, "head": head.state_dict()}, f)
    _, trained = _check_rollout(model, checked)
    # Reload the deployable file alone, test native rollout on every horizon,
    # and run development evaluation with head-free dynamics.
    deployed = load_model(args.out, device, args.root)
    end_delta, restored = _check_rollout(deployed, checked)
    torch.testing.assert_close(restored, trained, atol=1e-5, rtol=1e-5)
    dev = {"sim": _evaluate(deployed, head, sim, args)}
    if raw is not None:
        dev["raw"] = _evaluate(deployed, head, raw, args)
    summary = {**info, "gradient_check": gradients, "upstream_rollout_delta": start_delta,
               "deployed_upstream_rollout_delta": end_delta,
               "reload_max_delta": float((trained - restored).abs().max()), "dev": dev}
    with args.out.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump({**summary, "history": history}, f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)

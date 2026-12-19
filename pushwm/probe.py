"""Visual-only readouts of DINO-WM rollouts under fixed reference controls."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from contact import ground_data as contacts, ground_probe as probe
from contact.sim import Sim


MODELS = ("R", "A", "C")
SEEDS = (17, 29, 41)
SPLITS = ("heldout", "shift", "val")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def capture(sim, task):
    """Record contact labels while replaying all 25 reference controls."""
    seed, actions = task["seed"], task["actions"]
    require(actions.shape == (25, 2) and actions.dtype == np.float32 and np.isfinite(actions).all(),
            "Reference controls must be the 25 raw relative float32 commands")
    rgb, state = sim.reset(task["requested"], seed)
    np.testing.assert_array_equal(rgb, task["start"])
    frames, states = [rgb], [state]
    env = sim._rgb
    require(env.relative and env.sim_hz == 100 and env.control_hz == 10, "Unexpected Push-T controller")
    logger = contacts._Log(env)
    handler = env.collision_handeler
    saved = handler.post_solve
    handler.post_solve = logger.post_solve
    # Keep the exact native PD arithmetic. The logger separates static walls
    # from agent-block contacts and checks the contact-time body transform.
    try:
        agent, dt = env.agent, 1./env.sim_hz
        for t, delta in enumerate(actions * env.action_scale, 1):
            tx, ty = agent.position + delta
            for _ in range(10):
                x, y = agent.position
                vx, vy = agent.velocity
                ax = env.k_p * (tx - x) + env.k_v * (0 - vx)
                ay = env.k_p * (ty - y) + env.k_v * (0 - vy)
                agent.velocity = vx + ax*dt, vy + ay*dt
                env.space.step(dt)
                logger.after_step()
            states.append(env._get_obs())
            if t % 5 == 0:
                frames.append(env._render_frame("rgb_array"))
    finally:
        handler.post_solve = saved
    observed = np.stack(states)
    np.testing.assert_array_equal(observed, task["states"])
    np.testing.assert_array_equal(frames[-1], task["goal"])
    logged = logger.labels()
    mask = logged["point_mask"]
    point = np.zeros((5, 2), np.float32)
    point[mask] = (logged["point"][mask] - [0., 60.])/60.
    row = dict(task_id=task["task_id"], source=task["source"], seed=seed,
               state=observed[::5].copy(), actions=actions, point=point, mask=mask)
    for key in ("contact", "continuing", "multiple", "counts", "wall_counts", "first_substep",
                "first_local", "first_world", "first_pose", "outline_error"):
        row[key] = logged[key]
    return np.stack(frames), row


def _heads(tokens, probes):
    """Match the frozen probe's projection precision and frame differencing."""
    import torch

    center, scale, heads = probes
    require(tuple(tokens.shape[1:]) == (6, 196, 384), "Expected only six visual token grids")
    x = probe._project(tokens, center, scale).half().float()
    result = {}
    for head, (pose, pair) in probe._forward(heads, x).items():
        result[head] = torch.cat((pose[:, 1:], pair), dim=-1).cpu().numpy()
        result["initial_"+head] = pose[:, 0].cpu().numpy()
    return result


def _predict(models, probes, z, p, a):
    """No targets, contact labels or later observations enter the rollout."""
    from contact import ground_train as gt

    n = len(z)
    require(tuple(z.shape) == (n, 6, 196, 384) and tuple(p.shape) == (n, 6, 4)
            and tuple(a.shape) == (n, 5, 10), "Incompatible normalized inputs")
    rows = {"real_"+k: v for k,v in _heads(z, probes).items()}
    for name in MODELS:
        model = models[name]
        path = gt._rollout(model, z[:, :1].clone(), p[:, :1].clone(), a)
        require(tuple(path.shape) == (n, 6, 196, 394), "Unexpected DINO-WM rollout")
        vis = path[..., :384]
        readouts = _heads(vis, probes)
        for head in probe.PROBES:
            np.testing.assert_array_equal(readouts["initial_"+head], rows["real_initial_"+head])
            rows[name+"_"+head] = readouts[head]
        # Future targets are used for errors only. Proprio MSE follows the
        # published model's patch-zero readout and uses its own embedding.
        rows[name+"_visual_mse"] = (vis[:, 1:]-z[:, 1:]).square().mean((-1,-2)).cpu().numpy()
        error = path[:, 1:, 0, 384:] - model.encode_proprio(p[:, 1:])
        rows[name+"_proprio_mse"] = error.square().mean(-1).cpu().numpy()
    return rows


def batch(sim, tasks, vision, models, probes):
    import torch
    from contact import dino_baseline as dino

    frames, records = zip(*(capture(sim, t) for t in tasks))
    arrays = {k: np.stack([r[k] for r in records]) for k in records[0]}
    n = len(records)
    rgb = np.stack(frames)
    require(rgb.shape == (n, 6, 224, 224, 3) and rgb.dtype == np.uint8, "Unexpected RGB layout")
    p, a = dino._normalize(torch.from_numpy(arrays["state"][:, :, [0, 1, 5, 6]]).float(),
                          torch.from_numpy(arrays["actions"]).float())
    device = probes[0].device
    with torch.inference_mode():
        # As in ground_cache, round image features to FP16 before the FP32 rollout.
        z = vision(rgb.reshape(-1, 224, 224, 3)).half().float().reshape(n, 6, 196, 384)
        pred = _predict(models, probes, z, p.to(device).float(), a.reshape(n, 5, 10).to(device).float())
    return dict(**arrays, **pred)


def _check_rows(d):
    n = len(d["task_id"])
    require(n > 0 and len(np.unique(d["task_id"])) == len(np.unique(d["seed"])) == n,
            "Duplicate or missing task")
    require(all(len(v) == n and np.isfinite(v).all() for v in d.values()), "Invalid records")
    require(d["state"].shape == (n,6,7) and d["actions"].shape == (n,25,2)
            and d["point"].shape == (n,5,2), "Invalid target shape")
    counts = d["counts"].reshape(n,5,50)
    contact = counts.any(2)
    np.testing.assert_array_equal(contact, d["contact"])
    np.testing.assert_array_equal(d["multiple"], (counts > 1).any(2))
    first = counts.astype(bool).argmax(2)+1+np.arange(5)*50
    np.testing.assert_array_equal(d["first_substep"], np.where(contact, first, -1))
    reliable = contact & ~d["continuing"] & ~d["multiple"] & (d["outline_error"] < 1.e-3)
    np.testing.assert_array_equal(d["mask"], reliable)
    np.testing.assert_allclose(d["point"][reliable]*60.+[0.,60.], d["first_local"][reliable],
                               atol=1.e-5, rtol=0.)
    require((d["point"][~reliable] == 0).all(), "Unmasked unreliable point")
    for head in probe.PROBES:
        require(d["real_initial_"+head].shape == (n,6), "Missing initial readout")
        for name in ("real", *MODELS):
            require(d[name+"_"+head].shape == (n,5,9), "Readout grid mismatch")
        for name in MODELS:
            require(not np.array_equal(d[name+"_"+head],d["real_"+head]), "Future feature substitution")
    for name in MODELS:
        for k in ("visual_mse", "proprio_mse"):
            mse = d[name+"_"+k]
            require(mse.shape == (n,5) and (mse >= 0).all(), "Invalid latent MSE")


def summarize(data):
    """Recalculate all pose, AP and reliable first-contact statistics from saved rows."""
    _check_rows(data)
    readouts = {name:{h:probe._metrics(data[name+"_"+h],data) for h in probe.PROBES}
                for name in ("real", *MODELS)}
    latent = {name:{k:data[name+"_"+k].astype(float).mean(0).tolist()
                    for k in ("visual_mse", "proprio_mse")} for name in MODELS}
    initial = {}
    for head in probe.PROBES:
        pred, state = data["real_initial_"+head].astype(float), data["state"][:, 0]
        pos = pred[:, :4]*64. + 256. - state[:, :4]
        angle = np.arctan2(pred[:, 5],pred[:, 4])-state[:, 4]
        initial[head] = dict(agent_px=float(np.linalg.norm(pos[:, :2],axis=1).mean()),
                             block_px=float(np.linalg.norm(pos[:, 2:],axis=1).mean()),
                             angle_deg=float(np.abs(np.degrees(np.arctan2(np.sin(angle),np.cos(angle)))).mean()))
    return dict(tasks=len(data["task_id"]), sources=len(np.unique(data["source"])),
                intervals=int(data["contact"].size), positive=int(data["contact"].sum()),
                reliable=int(data["mask"].sum()), initial=initial, results=readouts, latent=latent)


def restore(path, device):
    """A published probe includes its training signature. No train cache is needed."""
    import torch
    from contact import dino_baseline as dino

    state = torch.load(path, weights_only=True, map_location="cpu")
    meta = state["meta"]
    require(meta["version"] == probe.VERSION and meta["signature"]["encoder_sha256"] == dino.SHA,
            "Probe version or visual encoder mismatch")
    center, scale = state["center"], state["scale"]
    require(center.shape == (196, 384) and scale.shape == (384, meta["pca_dim"]),
            "Probe shape does not match patch grid")
    heads = probe._heads(196 * scale.size(1), meta["hidden"])
    heads.load_state_dict(state["heads"], strict=True)
    return center.to(device), scale.to(device), heads.requires_grad_(False).eval().to(device)


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def evaluate(args):
    from contact import dino_baseline as dino
    from pushwm.evaluate import artifacts, make_tasks, task_digest

    checkpoints = args.checkpoints or args.root/"checkpoints"
    path = args.probes or checkpoints/"probes.pt"
    probes = restore(path, args.device)
    tasks = make_tasks(args.root, args.suite)
    vision = dino._Vision(args.root, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    with closing(Sim()) as sim:
        for seed in args.train_seeds:
            folder = args.out/str(seed)
            folder.mkdir()
            models, hashes = {}, {}
            for name, method in zip(MODELS, ("R", "AP15", "PushWM")):
                weight, _ = artifacts(args.root, seed, method, checkpoints)
                models[name], info = probe._world(name, weight, args)
                require(info.get("seed", seed) == seed, "Unexpected predictor seed")
                hashes[name] = probe._sha(weight)
            details = {}
            for split, rows in tasks.items():
                chunks = []
                for start in range(0, len(rows), args.batch):
                    chunk = rows[start:start+args.batch]
                    chunks.append(batch(sim, chunk, vision, models, probes))
                    print(seed, split, start+len(chunk), "/", len(rows), flush=True)
                data = _concat(chunks)
                record = summarize(data)
                archive = folder/(split+".npz")
                with archive.open("xb") as f:
                    np.savez_compressed(f, **data)
                details[split] = dict(**record, rows_sha256=probe._sha(archive),
                                      reference_sha256=task_digest(rows))
            _save(folder/"report.json", dict(seed=seed, batch=args.batch, device=args.device,
                                             probe_sha256=probe._sha(path), weights_sha256=hashes,
                                             splits=details))
            del models
    return aggregate(args.out)


def _concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _step25(data, model):
    truth = data["state"][:, -1].astype(float)
    metrics = {k: data[model+"_"+k][:, -1].astype(float) for k in ("visual_mse", "proprio_mse")}
    for head in probe.PROBES:
        pred = data[model+"_"+head][:, -1].astype(float)
        xy = pred[:, :4]*64. + 256. - truth[:, :4]
        da = np.arctan2(pred[:, 5], pred[:, 4]) - truth[:, 4]
        metrics[head+"_agent_px"] = np.linalg.norm(xy[:, :2], axis=1)
        metrics[head+"_block_px"] = np.linalg.norm(xy[:, 2:], axis=1)
        metrics[head+"_angle_deg"] = np.abs(np.degrees(np.arctan2(np.sin(da), np.cos(da))))
    return metrics


def _paired_ci(source, delta):
    """Resample sources as clusters. Keep all their windows and all training seeds."""
    unique, ids = np.unique(source, return_inverse=True)
    n = len(unique)
    if n < 2:
        return None
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=delta.mean(0))
    rng = np.random.default_rng(20261217)
    boot = np.empty(10_000)
    for start in range(0, len(boot), 128):
        values = boot[start:start+128]
        draws = rng.integers(n, size=(len(values), n))
        values[:] = sums[draws].sum(1) / counts[draws].sum(1)
    return np.percentile(boot, [2.5, 97.5]).tolist()


def _group(parts):
    seeds, rows = list(parts), list(parts.values())
    ref = rows[0]
    for row in rows[1:]:
        require(row.keys() == ref.keys(), "Different captured fields")
        for k in ref:
            if not k.startswith(("R_", "A_", "C_", "real_")):
                np.testing.assert_array_equal(row[k], ref[k], err_msg=k)

    def stats(values):
        if any(v is None for v in values):
            return None
        return dict(mean=float(np.mean(values)), by_seed=dict(zip(map(str, seeds), map(float, values))),
                    sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)

    methods, linear = {}, {}
    for model in MODELS:
        records = [_step25(row, model) for row in rows]
        info = {k: stats([r[k].mean() for r in records]) for k in records[0]}
        linear[model] = np.stack([r["linear_block_px"] for r in records])
        pooled = [probe._metrics(row[model+"_mlp"], row)["pooled"]["all"] for row in rows]
        for k in ("contact_auprc", "point_px"):
            info["pooled_"+k] = stats([m[k] for m in pooled])
        methods[model] = info
    delta = linear["C"] - linear["A"]
    contrast = stats(delta.mean(1))
    contrast["ci95"] = _paired_ci(ref["source"], delta)
    return dict(tasks=len(ref["task_id"]), sources=len(np.unique(ref["source"])),
                intervals=int(ref["contact"].size), reliable=int(ref["mask"].sum()),
                methods=methods, C_minus_A_linear_block_px=contrast)


def aggregate(directory):
    """Read one or more per-seed folders. This entry point only requires NumPy."""
    groups = {}
    expected = None
    for seed in SEEDS:
        folder = directory/str(seed)
        if not folder.is_dir():
            continue
        raw = {}
        for split in SPLITS:
            path = folder/(split+".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as f:
                    raw[split] = dict(f)
                _check_rows(raw[split])
        require(raw and (expected is None or set(raw) == expected), "Missing or mismatched splits")
        expected = set(raw)
        if "heldout" in raw and "shift" in raw:
            raw["simulation"] = _concat([raw["heldout"], raw["shift"]])
            _check_rows(raw["simulation"])
        for split, data in raw.items():
            groups.setdefault(split, {})[seed] = data
    require(groups, f"Expected seed subdirectories in {directory}")
    return {name: _group(parts) for name, parts in groups.items()}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit", help="Fit shared linear and MLP probes on the simulation train split")
    test = sub.add_parser("eval", help="Replay reference actions, predict once from the start and read out")
    report = sub.add_parser("summarize", help="Recompute metrics from saved per-seed arrays using NumPy")
    for cmd in (train, test):
        cmd.add_argument("--root", type=Path, default=Path("work"))
        cmd.add_argument("--out", type=Path, help="New .pt file for fit, new directory for eval")
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu" if cmd is test else "cuda")
    train.add_argument("--cache", type=Path, help="Default ROOT/cache/sim.pt")
    test.add_argument("--suite", choices=("smoke", "fresh", "val", "full"), default="full")
    test.add_argument("--checkpoints", type=Path, help="Default ROOT/checkpoints")
    test.add_argument("--probes", type=Path, help="Default CHECKPOINTS/probes.pt")
    test.add_argument("--train-seeds", nargs="+", type=int, choices=SEEDS, default=[17])
    test.add_argument("--batch", type=int, default=16)
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--out", type=Path, help="Optional new JSON file")
    args = cli.parse_args(argv)
    if args.command == "fit":
        args.cache = args.cache or args.root/"cache/sim.pt"
        args.out = args.out or args.root/"retrained/probes.pt"
        args.seed, args.epochs, args.batch, args.lr = 17, 20, 128, 3e-4
        args.pca_dim, args.calibration, args.hidden = 32, 512, 128
        return probe.fit(args)
    if args.command == "eval":
        if len(set(args.train_seeds)) != len(args.train_seeds) or not 1 <= args.batch <= 32:
            cli.error("Use distinct training seeds and a batch size of 1 to 32")
        args.out = args.out or args.root/"readout"
        summary = evaluate(args)
        args.out = args.out/"summary.json"
    else:
        summary = aggregate(args.input)
    if args.out:
        _save(args.out, summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Generate training inputs and fit the PushWM world model and visual proposals.

Run from the repository root. See docs/training.md for inputs and conventions.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from contact.sim import Sim, build_task


# Filename stem -> original checkpoint group, event coefficient, point coefficient.
ARMS = {"C": ("C", .025, .05), "A": ("A", 0., 0.),
        "E": ("B", .025, 0.), "P": ("C", 0., .05)}
STAGES = ("sim", "raw", "twins", "demo")
START = 20_000
_sim = None


def sizes(smoke):
    """Numbers of trajectories, raw episodes (4 windows each) and demonstration pairs."""
    if smoke:
        return SimpleNamespace(train=32, dev=4, raw_train=4, raw_dev=1, twins=16, demo=32)
    return SimpleNamespace(train=12_825, dev=675, raw_train=800, raw_dev=80, twins=6_400, demo=12_288)


def sample_demo(i):
    """Offline-only teacher. Pick the best 15-step plan for a 25-step goal."""
    global _sim
    if not START <= i < START + sizes(False).demo:
        raise ValueError("Demonstrations must use disjoint training indices")
    if _sim is None:
        _sim = Sim()
    task = build_task(i, "train")
    reset, seed = task["requested"], task["seed"]
    start, obs = _sim.reset(reset, seed)
    states = _sim.rollout_fast(reset, task["actions"], seed)
    goal = _sim._labels._render_frame("rgb_array").copy()
    np.testing.assert_array_equal(obs, states[0])
    if i - START < 4:
        for action in task["actions"]:
            image, actual = _sim.step(action)
        np.testing.assert_array_equal(actual, states[-1])
        np.testing.assert_array_equal(goal, image)

    u, v, w, q, end = task["actions"][::5]
    total = u + v + w + q
    proposals = []
    for first in [u+v, u+.5*v, u, .5*total, u+1.5*v]:
        action = np.array([first, total-first, end], np.float32).clip(-.70, .70)
        last = _sim.rollout_fast(reset, action.repeat(5, axis=0), seed)[-1]
        err = last - states[-1]
        angle = np.arctan2(np.sin(err[4]), np.cos(err[4]))
        proposals.append((action, np.sum(err[:4]**2) + (55.*angle)**2))
    best = int(np.argmin([x[1] for x in proposals]))
    return np.stack((start, goal)), states[[0, -1]][:, [0, 1, 5, 6]], proposals[best][0], best


def _branches(cache, spec):
    """Never expose development trajectories to the proposal fitting code."""
    import torch
    from contact import ground_train as gt, ground_cache as gc
    parent = gt._read(cache/"sim.pt", True)
    twin = gc.read_twins(cache/"twins.pt", parent)
    for dataset, count in ((parent, spec.train), (twin, spec.twins)):
        if (dataset["meta"]["train_windows"] != count
                or not torch.equal(dataset["ids"][:count], torch.arange(count))):
            raise ValueError("Unexpected simulation training split")
    return parent, twin


def _segments(data):
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
    n = data["meta"]["train_windows"]
    actions = data["action"][:n].reshape(n, 5, 5, 2).float() * ACTION_STD + ACTION_MEAN
    return data["proprio"][:n].float(), actions.mean(2)


def _prior_config(seed, smoke):
    return SimpleNamespace(seed=seed, epochs=1 if smoke else 18, batch=512)


def _calibrate(branches, device, smoke, source):
    """Share training-set PCA and proposal noise across all learning seeds."""
    import torch
    from contact import ground_proposal as gp, dino_baseline as dino
    if source:
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state["meta"]["encoder_sha256"] != dino.SHA:
            raise ValueError("Calibration requires a matching DINOv2 encoder")
        center, scale, chol = (state[k].clone() for k in ("center", "scale", "cholesky"))
        if (center.shape != (196, 384) or scale.shape != (384, gp.CHANNELS) or chol.shape != (6, 6)
                or not all(torch.isfinite(x).all() for x in (center, scale, chol))
                or not torch.equal(chol, chol.tril()) or not (chol.diag() > 0).all()):
            raise ValueError("Invalid PCA projection or noise factor")
        return center, scale, chol

    from contact.ground_probe import _basis
    parent = branches[0]
    train = parent["z"][:parent["meta"]["train_windows"]]
    center, scale, _ = _basis(train, 32, 512, device)
    # The residual covariance is fitted once with a pusher-only regressor on
    # all 3 short crops. This fit can use full pusher readings, including goal
    # velocity. The visual policy below masks the goal velocity at all times.
    p, a = (torch.cat(col) for col in zip(*map(_segments, branches)))
    dummy = torch.zeros(len(p), 2, gp.WIDTH)
    pairs = [(*gp.pair_input(dummy, p[:, [i, i+3]]), a[:, i:i+3]) for i in range(3)]
    inputs = tuple(torch.cat(col) for col in zip(*pairs))
    _, residual, _ = gp.train_one(inputs, "P", _prior_config(17, smoke))
    cov = torch.cov(residual.T) + torch.eye(6, dtype=torch.float64)*1e-5
    return center.cpu(), scale[:, -gp.CHANNELS:].contiguous().cpu(), torch.linalg.cholesky(cov).float()


def _encode_demos(args, spec, cache):
    import torch
    from contact import ground_proposal as gp, dino_baseline as dino, ground_cache as gc
    torch.set_num_threads(5)
    branches = _branches(cache, spec)
    center, scale, chol = _calibrate(branches, args.device, args.smoke, args.calibration_from)
    digests = [data["meta"]["manifest_sha256"] for data in branches]
    del branches
    torch.set_num_threads(1)
    net = dino._Vision(args.root, args.device)
    outputs = []
    for rows in gc.batches(sample_demo, range(START, START+spec.demo), 32, args.workers):
        rgb, p, a, choices = (np.stack(col) for col in zip(*rows))
        z = net(rgb.reshape(-1, 224, 224, 3)).cpu().reshape(len(rows), 2, 196, 384)
        prop = dino._normalize(torch.from_numpy(p), torch.zeros(1, 2))[0]
        x, prop = gp.pair_input(gp.feature(z, center, scale), gp.mask_goal(prop, "goal_xy"))
        outputs.append((x, prop, torch.from_numpy(a), torch.from_numpy(choices)))
        if len(outputs) % 32 == 0:
            print("demonstrations", len(outputs)*32, "/", spec.demo, flush=True)
    x, p, a, choices = (torch.cat(col) for col in zip(*outputs))
    meta = dict(train_indices=[START, START+spec.demo], train_pairs=spec.demo,
                counts=torch.bincount(choices.long()).tolist(), manifests=digests,
                calibration_source=gp.sha(args.calibration_from) if args.calibration_from else "refit")
    dino._save(cache/"demo.pt", dict(x=x, p=p, a=a, center=center, scale=scale,
                                    cholesky=chol, meta=meta), meta)


def _proposal_examples(branches, demo):
    """Keep both short windows. Repeat long labels cyclically across both branches."""
    import torch
    from contact import ground_proposal as gp
    if demo["meta"]["manifests"] != [data["meta"]["manifest_sha256"] for data in branches]:
        raise ValueError("Demonstrations and training caches do not share the same calibration")
    examples = []
    offset = 0
    for branch in branches:
        p, a = _segments(branch)
        z = torch.cat([gp.feature(chunk, demo["center"], demo["scale"])
                       for chunk in branch["z"][:len(p)].split(32)])
        for i in (0, 2):
            frames = [i, i+3]
            x, prop = gp.pair_input(z[:, frames], gp.mask_goal(p[:, frames], "goal_xy"))
            examples.append((x, prop, a[:, i:i+3]))
        ids = torch.arange(offset, offset+len(p)) % len(demo["x"])
        examples.append(tuple(demo[k][ids] for k in ("x", "p", "a")))
        offset += len(p)
    return tuple(torch.cat(col) for col in zip(*examples))


def _fit_prior(args, spec, cache, path):
    import torch
    from contact import ground_proposal as gp, ground_train as gt, dino_baseline as dino
    from contact.ground_proposal_online import OnlineProposal
    torch.set_num_threads(5)
    demo = torch.load(cache/"demo.pt", map_location="cpu", weights_only=True)
    if demo["meta"]["train_pairs"] != spec.demo:
        raise ValueError("Wrong length for demonstration cache")
    examples = _proposal_examples(_branches(cache, spec), demo)
    cfg = _prior_config(args.seed, args.smoke)
    weights, _, record = gp.train_one(examples, "V", cfg)
    meta = dict(version=gp.VERSION, input="goal_xy", encoder_sha256=dino.SHA,
                action_scale=gp.ACTION_SCALE, seed=args.seed, epochs=cfg.epochs, batch=cfg.batch,
                train_examples=len(examples[0]), train_sources=spec.train+spec.demo,
                feature_sha256=gt._hash(*examples), methods={"V": record}, demonstrations=demo["meta"])
    data = {k: demo[k] for k in ("center", "scale", "cholesky")}
    dino._save(path, dict(**data, meta=meta, arms={"V": weights}), meta)
    OnlineProposal(path)


def _recipe(arm, seed, root, cache, out, device, smoke):
    group, wc, wr = ARMS[arm]
    return SimpleNamespace(group=group, seed=seed, lambda_c=wc, lambda_r=wr, root=root,
                           cache=cache/"sim.pt", raw_cache=cache/"raw.pt", out=out/f"{arm}.pt",
                           steps=2 if smoke else 1000, batch=8, horizon=3, raw_fraction=.25,
                           lr=1e-5, head_lr=.001, weight_decay=.01, clip=1., eval_batch=8,
                           dev_limit=0, log_every=50, recompute=False, device=device)


def prepare(args, spec, cache):
    from contact import ground_cache as gc, dino_baseline as dino
    cache.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        if stage not in args.stages:
            continue
        path = cache/f"{stage}.pt"
        if path.exists() or path.with_suffix(".json").exists():
            raise FileExistsError(f"{path} already exists. Use --stages to run only missing stages.")
        print("Preparing", stage, flush=True)
        if stage == "sim":
            gc.encode(args.root, path, spec.train, spec.dev, args.workers, args.device)
        elif stage == "raw":
            dino.cache(SimpleNamespace(root=args.root, out=path, device=args.device, batch=96,
                                       seed=17, train_count=spec.raw_train, val_count=spec.raw_dev,
                                       windows=4, start_id=0))
        elif stage == "twins":
            gc.encode(args.root, path, spec.twins, 0, args.workers, args.device,
                      twin_parent=cache/"sim.pt")
        else:
            _encode_demos(args, spec, cache)


def fit(args, spec, cache):
    from contact import ground_train as gt
    out = (args.output or cache.parent/"checkpoints")/str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        if any(out.glob(arm+".*")):
            raise FileExistsError(f"Existing {arm} in {out}. Choose a new --output or --arms.")
    for arm in args.arms:
        print("Fitting", arm, "seed", args.seed, flush=True)
        if arm == "prior":
            _fit_prior(args, spec, cache, out/"prior.pt")
        else:
            gt.fit(_recipe(arm, args.seed, args.root, cache, out, args.device, args.smoke))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Create synthetic and recorded training caches")
    train = sub.add_parser("fit", help="Fit predictors and visual proposal policy")
    for command in (prep, train):
        command.add_argument("--root", type=Path, default=Path("work"))
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        command.add_argument("--smoke", action="store_true", help="Small separate run under ROOT/smoke")
    prep.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    prep.add_argument("--workers", type=int, default=5)
    prep.add_argument("--calibration-from", type=Path, help="Reuse only PCA and noise from prior.pt")
    train.add_argument("--seed", type=int, choices=(17, 29, 41), default=17)
    train.add_argument("--arms", nargs="+", choices=(*ARMS, "prior"), default=("C", "prior"))
    train.add_argument("--output", type=Path, help="Parent directory for per-seed checkpoints")
    args = cli.parse_args(argv)
    if args.command == "prepare":
        if args.workers < 1 or (args.calibration_from and "demo" not in args.stages):
            cli.error("Use positive workers and specify calibration only for the demo stage")
    elif len(set(args.arms)) != len(args.arms) or (args.smoke and args.output):
        cli.error("Use distinct arms and leave --output unset for an isolated smoke run")
    from contact import dino_baseline as dino
    args.root = args.root.resolve()
    dino._source(args.root)
    cache = (args.root/"smoke" if args.smoke else args.root)/"cache"
    (prepare if args.command == "prepare" else fit)(args, sizes(args.smoke), cache)


if __name__ == "__main__":
    main()

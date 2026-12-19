"""Closed-loop Push-T comparison. Run python -m pushwm.evaluate --help."""
import argparse
from contextlib import ExitStack, closing
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import warnings

import numpy as np

from contact import cp_val, ground_eval as cem
from contact.sim import Sim, build_task


# The author weights (R) are shared across training seeds. The other symbols
# select a predictor, enable a learned first generation and adjust the horizon.
METHODS = {
    "R":       ("R", False, False),
    "R15":     ("R", False, True),
    "RP15":    ("R", True, True),
    "AP15":    ("A", True, True),
    "Event":   ("E", True, True),
    "Point":   ("P", True, True),
    "NoV":     ("C", False, True),
    "Rolling": ("C", True, False),
    "PushWM":  ("C", True, True),
}
SEEDS = (17, 29, 41)
SEARCH = dict(candidates=16, generations=3, elite=4, horizon=3, sigma=.16, floor=.025,
              control_limit=.70, max_controls=50, control_step=5, goal_step=25,
              position_lt=20, angle_deg_lt=20)
SUITES = {"smoke": ("heldout",), "fresh": ("heldout", "shift"),
          "val": ("val",), "full": ("heldout", "shift", "val")}
REFERENCE = {
    "smoke":   "63c96a69c236b054cf6cae1a2ceed0a4f18664a2d76e118f9099522432ef913d",
    "heldout": "435991e586410ccffe0ec15e755a82419c9d7f46f0d5e0229d393edd52fdf28a",
    "shift":   "495dde57eaa843065264cf4981a6f833b138244a669891e739a957e81a43aaa1",
    "val":     "7dc78db2dac016a04e1a653bdbdad079c6dcde0cb3354edc15964c9e5769cb08",
}


def fresh_inputs(split, count=250):
    """Check the sampling rule, preserving reset float64 bits across libm builds."""
    start = {"heldout": 1_000_000, "shift": 2_000_000}[split]
    path = Path(cem.__file__).with_name("pusht_fresh.npz")
    if cem.digest(path) != "781bb2acba8f02bbd6cf19e9551aa5508f66e0bda9f26ce5529a446da57a5ba5":
        raise ValueError("Changed synthetic reference inputs")
    with np.load(path, allow_pickle=False) as f:
        states, actions = f[f"{split}_requested"], f[f"{split}_actions"]
    tasks = []
    for i in range(count):
        sample = build_task(start+i, split)
        np.testing.assert_allclose(sample["requested"], states[i], rtol=0, atol=1.e-10)
        np.testing.assert_allclose(sample["actions"], actions[i], rtol=0, atol=1.e-7)
        seed = sample["seed"]
        tasks.append(dict(split=split, source=seed, task_id=seed, seed=seed, index=start+i,
                          episode=-1, offset=-1, variant=-1, requested=states[i], actions=actions[i]))
    return tasks


def reference(sim, task):
    """Construct a reachable goal. Never pass the witness actions to CEM."""
    start, initial = sim.reset(task["requested"], task["seed"])
    states = [initial]
    for action in task["actions"]:
        goal, state = sim.step(action)
        states.append(state)
    return dict(task, start=start, goal=goal, states=np.stack(states))


def task_digest(tasks):
    h = sha256()
    for task in tasks:
        for name in ("states", "start", "goal"):
            h.update(task[name].tobytes())
    return h.hexdigest()


def make_tasks(root, suite="full"):
    """Select all task IDs before simulation, including unsuccessful reference pushes."""
    from contact import dino_baseline

    root = Path(root)
    dino_baseline._source(root)
    selected = {s: cp_val.validation_tasks(root) if s == "val"
                else fresh_inputs(s, 1 if suite == "smoke" else 250) for s in SUITES[suite]}
    with closing(Sim()) as sim:
        tasks = {s: [reference(sim, t) for t in rows] for s, rows in selected.items()}
    for split, rows in tasks.items():
        key = "smoke" if suite == "smoke" else split
        if task_digest(rows) != REFERENCE[key]:
            warnings.warn(f"{key}: states or RGB differ from the reference environment. "
                          "Check upstream revisions, NumPy, Pymunk and rendering versions.")
    return tasks


def assignments(methods, train_seeds):
    """Return all requested learned fits and just one copy of each shared control."""
    for seed in train_seeds:
        for method in methods:
            if seed == train_seeds[0] or method not in ("R", "R15"):
                yield seed, method


def artifacts(root, seed, method, checkpoints=None):
    predictor, visual, _ = METHODS[method]
    folder = (checkpoints or root/"checkpoints")/str(seed)
    path = (root/"weights/pusht_official_e909f0ce.pth" if predictor == "R"
            else folder/f"{predictor}.pt")
    return path, folder/"prior.pt" if visual else None


def verify_trace(sim, task, row, path, config, proposals=None):
    """Independently reconstruct samples, global argmin, applied controls and success.

    Replay uses the recorded model costs and a separate first proposal draw.
    """
    if cem.digest(path) != row["trace_sha256"]:
        raise ValueError("Trace checksum mismatch")
    k = row["steps"] // 5
    if not 1 <= k <= 10 or row["steps"] != k*5:
        raise ValueError("Invalid number of controls")
    with np.load(path, allow_pickle=False) as trace:
        plans, scores, pick, actions, states = (trace[x] for x in
                                                ("plans", "scores", "pick", "actions", "states"))
    if (plans.shape != (k, 3, 16, 3, 2) or scores.shape != (k, 3, 16)
            or not np.isfinite(scores).all() or not np.isfinite(plans).all()):
        raise ValueError("Invalid sample bank")
    np.testing.assert_array_equal(pick, scores.reshape(k, -1).argmin(1))
    best = plans.reshape(k, 48, 3, 2)[np.arange(k), pick]
    np.testing.assert_array_equal(actions, np.repeat(best[:, 0], 5, axis=0))
    for j in range(k):
        rng = np.random.default_rng([row["seed"], task["task_id"], j])
        mu = np.zeros((3, 2), np.float32)
        if j:
            mu[:-1] = best[j-1, 1:]
            if config["initial_target"] and j in (2, 3):
                mu[3-j:] = 0.
        sigma = np.full_like(mu, config["sigma"])
        for generation, drawn in enumerate(plans[j]):
            sample = mu + sigma * rng.normal(size=(16, 3, 2)).astype(np.float32)
            sample[0] = mu
            if proposals is not None and j == generation == 0:
                sample[8:] = proposals
            if not np.allclose(np.clip(sample, -.70, .70), drawn, rtol=0, atol=1.e-6):
                raise ValueError(f"CEM draws differ at round {j}, generation {generation}")
            elite = drawn[np.argsort(scores[j, generation], kind="stable")[:config["elite"]]]
            mu, sigma = elite.mean(0), np.maximum(elite.std(0), config["floor"])
    replay = sim.rollout_fast(task["requested"], actions, task["seed"])
    np.testing.assert_array_equal(states, replay)
    checks = [cem.metrics(s, task["states"][-1]) for s in replay[5::5]]
    if any(c["success"] for c in checks[:-1]) or (not checks[-1]["success"] and k < 10):
        raise ValueError("Incorrect stopping time")
    for field, expected in checks[-1].items():
        actual = row[field]
        equal = actual is expected if type(expected) is bool else np.isclose(
            actual, expected, rtol=1.e-9, atol=1.e-8)
        if not equal:
            raise ValueError(f"Mismatch between replay and reported {field}")


def _proposal_draw(scorer, proposal, batch, seed):
    """Regenerate the visual draws from raw initial and goal observations."""
    a, b = [np.stack([t["states"][i, [0, 1, 5, 6]] for t in batch]) for i in (0, -1)]
    start, goal = [np.stack([t[x] for t in batch]) for x in ("start", "goal")]
    context = scorer.prepare(start, a, goal, b)
    noise = np.stack([np.random.default_rng([seed, t["task_id"], 0]).normal(size=(16, 3, 2))[8:]
                      for t in batch]).astype(np.float32)
    return proposal(context.current, context.target, a, b, noise)


def run_shard(out, scorer, sims, tasks, cfg, proposal):
    (out/"traces").mkdir(parents=True, exist_ok=False)
    cem.write(out/"protocol.json", cfg)
    digest = cem.digest(out/"protocol.json")
    seed, method = cfg["seed"], cfg["method"]
    records = []
    with (out/"results.jsonl").open("x", encoding="utf8") as log:
        for i in range(0, len(tasks), len(sims)):
            batch = tasks[i:i+len(sims)]
            jobs = [(task, seed) for task in batch]
            scorer._cached.clear()
            completed = {}
            for episode in cem.evaluate_batch(scorer, sims, jobs, cfg, proposal):
                row = cem.save_trace(out, log, method, digest, episode)
                completed[row["task_id"]] = row
            if len(completed) != len(batch):
                raise RuntimeError("Incomplete batch")
            if proposal is not None:
                scorer._cached.clear()
                draws = _proposal_draw(scorer, proposal, batch, seed)
            for j, task in enumerate(batch):
                row = completed[task["task_id"]]
                verify_trace(sims[j], task, row, out/row["trace"], cfg,
                             None if proposal is None else draws[j])
                records.append(row)
            if len(records) % 64 == 0 or len(records) == len(tasks):
                print(out, len(records), "/", len(tasks), flush=True)
    cem.write(out/"verified.json", dict(count=len(records), sha256=cem.digest(out/"results.jsonl")))
    return records


def summarize(rows):
    hits = sum(r["success"] for r in rows)
    return dict(executions=len(rows), success_count=hits, success_rate=hits/len(rows),
                success_by15_rate=sum(r["success"] and r["steps"] <= 15 for r in rows)/len(rows),
                **{f"{k}_mean": sum(r[k] for r in rows)/len(rows)
                   for k in ("steps", "position", "block_distance", "angle_deg")})


def run(args):
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    import torch
    from contact.ground_proposal_online import OnlineProposal
    from contact.ground_score import GroundScorer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable, try --device cpu for the smoke test.")
    if device == "cuda":
        torch.set_num_threads(1)
    root = args.root.resolve()
    grid = list(assignments(args.methods, args.train_seeds))
    inputs = {p for seed, m in grid for p in artifacts(root, seed, m, args.checkpoints) if p}
    for path in sorted(inputs):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See docs/evaluation.md for required inputs.")
    hashes = {p: cem.digest(p) for p in inputs}
    out = args.out or root/"evaluations"/datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    tasks = make_tasks(root, args.suite)
    fingerprints = {key: task_digest(rows) for key, rows in tasks.items()}
    summary = dict(suite=args.suite, device=device, methods=args.methods,
                   train_seeds=args.train_seeds, plan_seeds=args.plan_seeds,
                   reference_sha256=fingerprints, groups={})
    with ExitStack() as stack:
        sims = [stack.enter_context(closing(Sim())) for _ in range(min(args.task_batch, max(map(len, tasks.values()))))]
        for train, method in grid:
            key = f"{train}/{method}"
            path, prior = artifacts(root, train, method, args.checkpoints)
            predictor, _, target = METHODS[method]
            scorer = GroundScorer("R" if predictor == "R" else path, root, device, args.batch)
            proposal = OnlineProposal(prior) if prior else None
            config = dict(SEARCH, method=method, train_seed=train, predictor=predictor,
                          checkpoint_sha256=hashes[path], prior_sha256=hashes.get(prior),
                          initial_target=target, device=device, batch=args.batch, task_batch=args.task_batch)
            domains = {}
            for split, rows in tasks.items():
                domain = "val" if split == "val" else ("smoke" if args.suite == "smoke" else "fresh")
                for seed in args.plan_seeds:
                    cfg = dict(config, split=split, seed=seed, reference_sha256=fingerprints[split])
                    records = run_shard(out/key/f"{split}-{seed}", scorer, sims, rows, cfg, proposal)
                    domains.setdefault(domain, []).extend(records)
            summary["groups"][key] = {k: summarize(v) for k, v in domains.items()}
            for domain, result in summary["groups"][key].items():
                print(f"{key} {domain} joint success: {result['success_count']}/{result['executions']} "
                      f"({result['success_rate']:.2%}), steps: {result['steps_mean']:.2f}", flush=True)
            del scorer, proposal
    cem.write(out/"summary.json", summary)
    print("Saved", out/"summary.json")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", "--work", type=Path, default=Path("work"))
    p.add_argument("--checkpoints", type=Path, help="Directory with seed subfolders (default ROOT/checkpoints)")
    p.add_argument("--out", type=Path, help="New directory for results and replay traces")
    p.add_argument("--device", choices=("cuda", "cpu"))
    p.add_argument("--suite", choices=SUITES, default="smoke")
    p.add_argument("--methods", nargs="+", choices=[*METHODS, "all"], default=["R", "PushWM"])
    p.add_argument("--train-seeds", nargs="+", type=int, choices=SEEDS, default=[17])
    p.add_argument("--plan-seeds", nargs="+", type=int, choices=SEEDS)
    p.add_argument("--batch", type=int, default=32, help="Maximum parallel scored plans")
    p.add_argument("--task-batch", type=int, default=8, help="Maximum parallel environments")
    a = p.parse_args(argv)
    if a.methods == ["all"]:
        a.methods = list(METHODS)
    elif "all" in a.methods:
        p.error("Specify all or individual methods")
    if a.plan_seeds is None:
        a.plan_seeds = [17] if a.suite == "smoke" else list(SEEDS)
    if any(len(set(items)) != len(items) for items in (a.methods, a.plan_seeds, a.train_seeds)):
        p.error("Methods and seeds must be unique")
    if min(a.batch, a.task_batch) < 1:
        p.error("Batch sizes must be positive")
    return a


if __name__ == "__main__":
    run(parse_args())

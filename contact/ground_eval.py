"""Receding-horizon Push-T evaluation with head-free latent feature costs.

Only RGB, proprioception, elapsed round, previous plan and random numbers
cross the planner boundary. Reference controls are not used for proposals.
"""
from hashlib import sha256
import json
import time

import numpy as np

VERSION = "dino-latent-cem-v1"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)


def metrics(state, goal):
    d = np.asarray(state, np.float64) - np.asarray(goal, np.float64)
    angle = float(np.abs(np.degrees(np.arctan2(np.sin(d[4]), np.cos(d[4])))))
    pos, block = float(np.linalg.norm(d[:4])), float(np.linalg.norm(d[2:4]))
    return dict(position=pos, block_distance=block, angle_deg=angle,
                success=pos < 20 and angle < 20,
                block_success=block < 20 and angle < 20)


def scored_segments(h, remaining, cfg):
    """Keep control 15 as the target of decisions 0,1,2, then resume regular MPC."""
    if cfg.get("initial_target"):
        if h != 3 or type(remaining) is not int or not 1 <= remaining <= 10:
            raise ValueError("Initial target requires the unmodified 10-round budget")
        return {9:2, 8:1}.get(remaining, 3)
    return h


def shift_plan(choice, remaining, cfg):
    # No unscored tail segment should become a future warm start.
    n = scored_segments(len(choice), remaining, cfg) if cfg.get("initial_target") else len(choice)
    warm = np.zeros_like(choice)
    warm[:n-1] = choice[1:n]
    return warm


def optimize(scorer, obs, prop, goal_rgb, target_prop, warm, rngs, cfg, remaining=None,
             proposal=None):
    """Fit a diagonal normal over H two-dimensional action segments."""
    b, h, _ = warm.shape
    score_h = scored_segments(h, remaining, cfg)
    m, k = cfg["candidates"], cfg["elite"]
    mean = warm.copy()
    std = np.full_like(mean, cfg["sigma"])
    ctx = scorer.prepare(obs, prop, goal_rgb, target_prop)
    plans, scores = [], []
    for g in range(cfg["generations"]):
        # Separate draws for each episode keep random numbers independent of
        # early stops in the rest of this batch, and identical across models.
        eps = np.stack([r.normal(size=(m, h, 2)) for r in rngs]).astype(np.float32)
        x = mean[:, None] + eps * std[:, None]
        x[:, 0] = mean
        np.clip(x, -.70, .70, out=x)
        if proposal is not None and g == 0 and remaining == 10:
            # Reuse the last eight standard-normal draws. The inverse model
            # sees only current/goal observations, never episode metadata.
            if (m, h) != (16, 3) or np.any(warm != 0):
                raise ValueError("Expected a fresh 16x3 proposal search")
            x[:, 8:] = proposal(ctx.current, ctx.target, prop, target_prop, eps[:, 8:])
        # Still draw complete plans so sample count, RNG stream and prefix match.
        # With a fixed arrival time, discard segments beyond that time.
        score = scorer.score_prepared(ctx, np.repeat(x[:, :, :score_h, None, :], 5, axis=3))
        if score.shape != (b, m) or not np.isfinite(score).all():
            raise ValueError("Invalid terminal costs")
        plans.append(x)
        scores.append(score)
        idx = np.argsort(score, axis=1, kind="stable")[:, :k]
        elite = x[np.arange(b)[:, None], idx]
        mean = elite.mean(axis=1)
        std = np.maximum(elite.std(axis=1), cfg["floor"])
    bank = np.stack(plans, axis=1)
    costs = np.stack(scores, axis=1).astype(np.float32)
    pick = np.argmin(costs.reshape(b, -1), axis=1)
    choice = bank.reshape(b, -1, h, 2)[np.arange(b), pick]
    return choice, bank, costs, pick


def episode(sim, task, seed, h):
    image, state = sim.reset(task["requested"], task["seed"])
    np.testing.assert_array_equal(image, task["start"])
    np.testing.assert_array_equal(state, task["states"][0])
    return dict(task=task, sim=sim, seed=seed, image=image.copy(), states=[state.copy()],
                warm=np.zeros((h, 2), np.float32), scores=[], plans=[], pick=[], actions=[],
                times=[], batch_times=[], batch_size=[], ids=[])


def evaluate_batch(scorer, simulators, jobs, cfg, proposal=None):
    active = [episode(sim, t, seed, cfg["horizon"]) for sim, (t, seed) in zip(simulators, jobs)]
    for step in range(10):
        if not active:
            break
        start = time.perf_counter()
        # Explicit projection to the permitted 4-vector, no block-state access.
        current = np.stack([e["states"][-1][[0, 1, 5, 6]] for e in active])
        target = np.stack([e["task"]["states"][-1, [0, 1, 5, 6]] for e in active])
        streams = [np.random.default_rng([e["seed"], e["task"]["task_id"], step]) for e in active]
        selected, bank, costs, pick = optimize(
            scorer, np.stack([e["image"] for e in active]), current,
            np.stack([e["task"]["goal"] for e in active]), target,
            np.stack([e["warm"] for e in active]), streams, cfg, remaining=10-step,
            proposal=proposal if step == 0 else None)
        ms = (time.perf_counter()-start)*1000
        continuing = []
        for i, (e, choice) in enumerate(zip(active, selected)):
            e["times"].append(ms/len(active))
            e["batch_times"].append(ms)
            e["batch_size"].append(len(active))
            e["plans"].append(bank[i].copy())
            e["scores"].append(costs[i].copy())
            e["pick"].append(pick[i])
            e["warm"] = shift_plan(choice,10-step,cfg)
            for action in np.repeat(choice[:1], 5, axis=0):
                rgb, state = e["sim"].step(action)
                e["actions"].append(action.copy())
                e["states"].append(state.copy())
            e["image"] = rgb.copy()
            e["result"] = metrics(state, e["task"]["states"][-1])
            if e["result"]["success"] or step == 9:
                yield e
            else:
                continuing.append(e)
        active = continuing


def save_trace(out, log, arm, protocol, e):
    task = e["task"]
    trace = f'traces/{task["split"]}-{task["task_id"]}-{e["seed"]}.npz'
    path = out/trace
    with path.open("xb") as f:
        np.savez_compressed(f, **{k: np.asarray(e[k]) for k in
                                  ("actions", "states", "plans", "scores", "pick",
                                   "times", "batch_times", "batch_size")})
    row = dict(method=arm, split=task["split"], task_id=task["task_id"],
               source=task["source"], seed=e["seed"], steps=len(e["actions"]),
               protocol_sha256=protocol, trace=trace, trace_sha256=digest(path),
               ms_per_decision=float(np.mean(e["times"])),
               batch_ms=float(np.mean(e["batch_times"])), **e["result"])
    log.write(json.dumps(row, allow_nan=False) + "\n")
    log.flush()
    return row

"""Recompute paired Push-T statistics from the published trials or a completed evaluation."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from contact import cp_val
from .evaluate import METHODS, SEARCH, SEEDS, SUITES, assignments, summarize as evaluation_summary


ARCHIVE = Path(__file__).resolve().parents[1] / "results/trials.csv.gz"
CSV_SHA256 = "f60e5d729072e381bb425cf578bcd770f894697d884c7f35e66d9395499ddfc1"
SHARED = ("R", "R15")
METRICS = ("success", "block_success", "steps", "position", "block_distance",
           "angle_deg", "ms_per_decision", "success_by15")
CONTRASTS = ("PushWM-R", "R15-R", "RP15-R15", "AP15-RP15", "PushWM-AP15",
             "Event-AP15", "Point-AP15", "PushWM-Event", "PushWM-Point",
             "PushWM-NoV", "PushWM-Rolling")
DRAWS, BOOT_SEED = 10_000, 20261217


def check(ok, message):
    if not ok:
        raise ValueError(message)


def task_index(suite):
    """Return the expected task -> source mapping, including repeated val episodes."""
    tasks = {
        "heldout": {t: t for t in range(301000000, 301000001 if suite == "smoke" else 301000250)},
        "shift": {t: t for t in range(402000000, 402000250)},
        "val": {cp_val.ID_BASE + i: ep for i, (ep, _) in enumerate(cp_val._draw())},
    }
    return {split: tasks[split] for split in SUITES[suite]}


def add_trial(data, row, sources, planners):
    t, seed = int(row["task_id"]), int(row["seed"])
    check(t in sources and int(row["source"]) == sources[t] and seed in planners,
          "Unexpected task, source or planning seed")
    check((t, seed) not in data, "Repeated task and planning seed")
    steps = int(row["steps"])
    pos, block, angle, ms = values = tuple(float(row[k]) for k in METRICS[3:7])
    check(np.isfinite(values).all() and min(values) >= 0 and block <= pos + 1e-5
          and angle <= 180.00001, "Invalid distance, angle or timing")
    hit = pos < 20 and angle < 20
    block_hit = block < 20 and angle < 20
    check(row["success"] == hit and row.get("block_success", block_hit) == block_hit,
          "Result disagrees with strict success thresholds")
    check(steps in range(5, 51, 5) and (hit or steps == 50), "Invalid stopping step")
    data[t, seed] = hit, block_hit, steps, *values, hit and steps <= 15


def load_archive(path, tasks, grid):
    content = gzip.decompress(path.read_bytes())
    check(sha256(content).hexdigest() == CSV_SHA256, "Published trial archive changed")
    for row in csv.DictReader(io.StringIO(content.decode("ascii"))):
        method = row["method"]
        train = SEEDS[0] if method in SHARED else int(row["train_seed"])
        row.update(seed=row["plan_seed"], success=int(row["success"]))
        add_trial(grid[train, method], row, tasks[row["split"]], SEEDS)


def load_evaluation(path, summary, tasks, grid):
    """Require complete result shards with matching evaluator receipts."""
    planners = summary["plan_seeds"]
    check(set(summary["groups"]) == {f"{s}/{m}" for s, m in grid}, "Missing evaluation group")
    for (train, method), data in grid.items():
        key = f"{train}/{method}"
        predictor, visual, target = METHODS[method]
        domains = {}
        for split, sources in tasks.items():
            domain = "val" if split == "val" else ("smoke" if summary["suite"] == "smoke" else "fresh")
            rows = domains.setdefault(domain, [])
            for plan in planners:
                shard = path / key / f"{split}-{plan}"
                protocol = (shard / "protocol.json").read_bytes()
                cfg = json.loads(protocol)
                expected = dict(SEARCH, train_seed=train, method=method, seed=plan, split=split,
                                predictor=predictor, initial_target=target,
                                reference_sha256=summary["reference_sha256"][split])
                check(all(cfg[k] == v for k, v in expected.items()) and bool(cfg["prior_sha256"]) == visual,
                      f"Inconsistent protocol in {shard}")
                digest = sha256(protocol).hexdigest()
                content = (shard / "results.jsonl").read_bytes()
                receipt = json.loads((shard / "verified.json").read_bytes())
                lines = content.splitlines()
                check(receipt["sha256"] == sha256(content).hexdigest() and
                      receipt["count"] == len(lines) == len(sources), f"Invalid receipt in {shard}")
                for line in lines:
                    row = json.loads(line)
                    check((row["split"], row["seed"], row["method"], row["protocol_sha256"])
                          == (split, plan, method, digest), f"Mismatched trial in {shard}")
                    add_trial(data, row, sources, planners)
                    rows.append(row)
        for name, rows in domains.items():
            expected = summary["groups"][key][name]
            check(all(np.isclose(expected[k], v, atol=1e-10, rtol=1e-12)
                      for k, v in evaluation_summary(rows).items()), f"Summary mismatch in {key}/{name}")


def bootstrap(x, sources):
    """Each row is a task averaged over planning seeds. Draw entire sources.

    All arms and fits share the sampled indices. Divide by the actual number
    of windows drawn to keep the point estimate's weighting for val.
    """
    _, ids = np.unique(sources, return_inverse=True)
    sizes = np.bincount(ids)
    n = len(sizes)
    if n < 2:
        return None  # smoke test only
    totals = np.zeros((n, *x.shape[1:]))
    np.add.at(totals, ids, x)
    rng = np.random.default_rng(BOOT_SEED)
    result = np.empty((DRAWS, *x.shape[1:]))
    for start in range(0, DRAWS, 512):
        batch = result[start:start+512]
        sampled = rng.integers(n, size=(len(batch), n)) + n * np.arange(len(batch))[:, None]
        counts = np.bincount(sampled.ravel(), minlength=sampled.size).reshape(len(batch), n)
        sums = counts @ totals.reshape(n, -1)
        batch[:] = (sums / (counts @ sizes)[:, None]).reshape(batch.shape)
    return result


def intervals(draws):
    if draws is None:
        return [None] * len(METRICS)
    return np.percentile(draws.mean(axis=1), [2.5, 97.5], axis=0).T.tolist()


def stddev(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def rates(raw):
    result = dict(executions=raw[..., 0].size)
    for i, (metric, value) in enumerate(zip(METRICS, raw.mean(axis=(0, 1, 2)))):
        if metric in ("success", "block_success", "success_by15"):
            result[metric + "_count"] = int(raw[..., i].sum())
            result[metric + "_rate"] = float(value)
        else:
            result[metric + "_mean"] = float(value)
    return result


def describe(raw, draws, train, planners):
    result = rates(raw)
    result["training_seeds"] = train
    result["sample_sd"] = dict(zip(METRICS, map(stddev, raw.mean(axis=(0, 1)).T)))
    result.update({m + "_ci95": ci for m, ci in zip(METRICS, intervals(draws))})
    result["by_seed"] = {str(s): rates(raw[:, i:i+1]) for i, s in enumerate(planners)}
    return result


def paired_counts(a, b):
    return dict(both=int(((a == 1) & (b == 1)).sum()), neither=int(((a == 0) & (b == 0)).sum()),
                left_only=int((a > b).sum()), right_only=int((a < b).sum()))


def compare(left, right, draws, train, planners, sources):
    result = dict(training_seeds=train, by_seed={})
    diff = left - right
    for metric, col, bounds in zip(METRICS, diff.mean(axis=(0, 1)).T, intervals(draws)):
        result[metric] = dict(delta=float(col.mean()), ci95=bounds, sample_sd=stddev(col))
    for i, s in enumerate(planners):
        detail = {m + "_delta": float(v) for m, v in zip(METRICS, diff[:, i].mean(axis=(0, 1)))}
        detail["paired_counts"] = paired_counts(left[:, i, :, 0], right[:, i, :, 0])
        result["by_seed"][str(s)] = detail
    result["paired_counts"] = paired_counts(left[..., 0], right[..., 0])
    result["success_by15"]["paired_counts"] = paired_counts(left[..., -1], right[..., -1])
    _, ids = np.unique(sources, return_inverse=True)
    net = np.bincount(ids, weights=diff[..., 0].sum(axis=(1, 2)))
    result["sources_won_tied_lost"] = [int((net > 0).sum()), int((net == 0).sum()), int((net < 0).sum())]
    return result


def summarize(grid, tasks, planners):
    """Build a [task, planning seed, fit, metric] cube with one copy of each control."""
    columns = list(grid)
    fits = list(dict.fromkeys(s for s, _ in columns))
    lookup = {key: i for i, key in enumerate(columns)}
    sources = list(tasks.values())
    raw = np.array([[[data[t, seed] for data in grid.values()] for seed in planners]
                    for t in tasks], dtype=float)
    draws = bootstrap(raw.mean(axis=1), sources)

    def estimate(selected):
        methods, paired = {}, {}
        for method in METHODS:
            train = [s for s in (fits[:1] if method in SHARED else selected)
                     if (s, method) in lookup]
            if train:
                idx = [lookup[s, method] for s in train]
                boot = None if draws is None else draws[:, idx]
                methods[method] = describe(raw[:, :, idx], boot, train, planners)
        for name in CONTRASTS:
            a, b = name.split("-")
            if a not in methods or b not in methods:
                continue
            train = fits[:1] if a in SHARED and b in SHARED else selected
            # Shared controls are paired repeatedly but never counted as new trials.
            left, right = [[lookup[fits[0] if m in SHARED else s, m] for s in train] for m in (a, b)]
            boot = None if draws is None else draws[:, left] - draws[:, right]
            paired[name] = compare(raw[:, :, left], raw[:, :, right], boot, train, planners, sources)
        return dict(methods=methods, paired=paired)

    sizes = Counter(sources).values()
    return dict(sources=len(sizes), tasks=len(tasks), variants_per_source=[min(sizes), max(sizes)],
                runs_per_model=len(tasks) * len(planners), verified_executions=raw[..., 0].size,
                by_train_seed={str(s): estimate([s]) for s in fits}, across_train_seeds=estimate(fits))


def report(path=ARCHIVE):
    path = Path(path)
    if path.is_dir():
        summary = json.loads((path / "summary.json").read_bytes())
        methods, train = summary["methods"], summary["train_seeds"]
        suite, planners = summary["suite"], summary["plan_seeds"]
        check(suite in SUITES, "Unknown evaluation suite")
        for items, allowed in ((methods, METHODS), (train, SEEDS), (planners, SEEDS)):
            check(items and len(items) == len(set(items)) and set(items) <= set(allowed),
                  "Invalid method or seed list")
    else:
        methods, train, suite, planners = list(METHODS), list(SEEDS), "full", list(SEEDS)
    tasks = task_index(suite)
    grid = {key: {} for key in assignments(methods, train)}
    if path.is_dir():
        load_evaluation(path, summary, tasks, grid)
    else:
        load_archive(path, tasks, grid)
    n = sum(map(len, tasks.values())) * len(planners)
    check(all(len(data) == n for data in grid.values()), "Incomplete task grid")
    if suite == "smoke":
        domains = {"smoke": tasks["heldout"]}
    elif "heldout" in tasks:
        domains = {"fresh": {**tasks["heldout"], **tasks["shift"]}, **tasks}
    else:
        domains = tasks
    groups = {name: summarize(grid, index, planners) for name, index in domains.items()}
    return dict(suite=suite, plan_seeds=planners, shared_controls=[m for m in SHARED if m in methods],
                verified_executions=n * len(grid), completed_models=len(grid),
                bootstrap=dict(draws=DRAWS if suite != "smoke" else 0, seed=BOOT_SEED,
                               unit="source", confidence=.95, method="paired percentile"),
                groups=groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE,
                        help="Evaluation directory or the bundled trials.csv.gz")
    parser.add_argument("--out", type=Path, help="Save full JSON including paired contrasts")
    args = parser.parse_args(argv)
    result = report(args.input)
    print(f"{result['verified_executions']:,} executions, shared controls: {result['shared_controls']}")
    for name, group in result["groups"].items():
        print(f"\n{name}: {group['tasks']} tasks from {group['sources']} sources")
        print("method       success    rate     fit SD    <=15    steps")
        aggregate = group["across_train_seeds"]
        for method, row in aggregate["methods"].items():
            sd = row["sample_sd"]["success"]
            sd_text = "-" if sd is None else f"{sd:.2%}"
            print(f"{method:8s} {row['success_count']:5}/{row['executions']:<4}  "
                  f"{row['success_rate']:6.2%}   {sd_text:>6}   {row['success_by15_rate']:6.2%}"
                  f"   {row['steps_mean']:5.2f}")
        fits = group["by_train_seed"]
        scopes = [("fit 17", fits.get("17", {})), ("mean", aggregate)] if len(fits) > 1 else [
            (f"fit {next(iter(fits))}", aggregate)]
        for scope, rows in scopes:
            for key in ("PushWM-R", "PushWM-AP15"):
                if key in rows.get("paired", {}):
                    value = rows["paired"][key]["success"]
                    ci = value["ci95"]
                    bounds = "" if ci is None else f" (95% CI {100*ci[0]:+.2f}, {100*ci[1]:+.2f})"
                    print(f"{scope} {key}: {100*value['delta']:+.2f} pp{bounds}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()

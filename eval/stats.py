"""Paired comparison of configs per task, with bootstrap confidence intervals.

Usage:
    python -m eval.stats                         # logs/*.jsonl (+ logs/scores.json)
    python -m eval.stats --resamples 10000 --seed 0 --out logs/stats.csv

For each harness and task, the repeats of each config are averaged. Then, over the tasks that
have both configs, it compares `<config> - none` for:
    cost         relative change of mean cost:  sum(config) / sum(none) - 1, over tasks
    solve rate   difference in percentage points
The 95% interval comes from resampling the tasks with replacement (default 10,000 times):
tasks are the unit, so the 3 repeats of a task are never split across resamples.

Configs are compared only with the baseline of their own family: `filter` with `none`,
`nocache-filter` with `nocache-none` (use --baseline nocache-none).

Prints one line per comparison for the slides, e.g.
    mini  filter vs none  cost -4.3% [-6.1, -2.4]   solve rate -1.3 pp [-6.7, +4.0]   (25 tasks)
and writes the same numbers to logs/stats.csv. Runs with exit_status "error" are left out.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from eval.metrics import load_scores, summarize_run


def task_means(rows: list[dict]) -> dict:
    """(harness, config) -> {task_id: {"cost": mean cost, "solved": mean solve rate or None, "n": repeats}}"""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["exit_status"] in ("error", "incomplete") or r["cost_usd"] == "":
            continue
        groups[(r["harness"], r["config"])][r["task_id"]].append(r)
    out = {}
    for key, tasks in groups.items():
        out[key] = {}
        for task, rs in tasks.items():
            solved = [r["solved"] for r in rs if r["solved"] != ""]
            out[key][task] = {"cost": sum(r["cost_usd"] for r in rs) / len(rs),
                              "solved": sum(bool(s) for s in solved) / len(solved) if solved else None,
                              "n": len(rs)}
    return out


def _cost_change(pairs):
    base = sum(b for b, _ in pairs)
    return 100 * (sum(c for _, c in pairs) / base - 1) if base else float("nan")


def _solve_diff(pairs):
    return 100 * sum(c - b for b, c in pairs) / len(pairs)


def bootstrap(pairs: list[tuple[float, float]], stat, resamples: int, rng: random.Random,
              level: float = 0.95) -> tuple[float, float, float]:
    """(point estimate, low, high) of stat over task pairs, percentile bootstrap over tasks."""
    point = stat(pairs)
    n = len(pairs)
    draws = sorted(stat([pairs[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    lo = draws[int((1 - level) / 2 * resamples)]
    hi = draws[min(resamples - 1, int((1 + level) / 2 * resamples))]
    return point, lo, hi


def _family(config: str) -> str:
    """'nocache-filter' -> 'nocache', 'filter' -> ''. Configs are only compared within a family."""
    return config.rsplit("-", 1)[0] if "-" in config else ""


def compare(means: dict, *, baseline: str = "none", resamples: int = 10_000, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for (harness, config), tasks in sorted(means.items()):
        if config == baseline or (harness, baseline) not in means:
            continue
        if _family(config) != _family(baseline):     # e.g. nocache-filter only vs nocache-none
            continue
        base = means[(harness, baseline)]
        common = sorted(set(tasks) & set(base))
        if len(common) < 2:
            continue
        row = {"harness": harness, "config": config, "baseline": baseline, "tasks": len(common),
               "baseline_mean_cost": sum(base[t]["cost"] for t in common) / len(common),
               "config_mean_cost": sum(tasks[t]["cost"] for t in common) / len(common)}
        row["cost_change_pct"], row["cost_ci_low"], row["cost_ci_high"] = bootstrap(
            [(base[t]["cost"], tasks[t]["cost"]) for t in common], _cost_change, resamples, rng)
        solve_pairs = [(base[t]["solved"], tasks[t]["solved"]) for t in common
                       if base[t]["solved"] is not None and tasks[t]["solved"] is not None]
        row["solve_tasks"] = len(solve_pairs)
        if len(solve_pairs) >= 2:
            row["baseline_solve_rate"] = 100 * sum(b for b, _ in solve_pairs) / len(solve_pairs)
            row["config_solve_rate"] = 100 * sum(c for _, c in solve_pairs) / len(solve_pairs)
            row["solve_diff_pp"], row["solve_ci_low"], row["solve_ci_high"] = bootstrap(
                solve_pairs, _solve_diff, resamples, rng)
        out.append(row)
    return out


def slide_line(r: dict) -> str:
    line = (f"{r['harness']:<9} {r['config']} vs {r['baseline']}: cost {r['cost_change_pct']:+.1f}% "
            f"[{r['cost_ci_low']:+.1f}, {r['cost_ci_high']:+.1f}]")
    if "solve_diff_pp" in r:
        line += (f"   solve rate {r['solve_diff_pp']:+.1f} pp [{r['solve_ci_low']:+.1f}, {r['solve_ci_high']:+.1f}]"
                 f" ({r['baseline_solve_rate']:.0f}% -> {r['config_solve_rate']:.0f}%)")
    return line + f"   ({r['tasks']} tasks)"


COLUMNS = ["harness", "config", "baseline", "tasks", "baseline_mean_cost", "config_mean_cost",
           "cost_change_pct", "cost_ci_low", "cost_ci_high", "solve_tasks", "baseline_solve_rate",
           "config_solve_rate", "solve_diff_pp", "solve_ci_low", "solve_ci_high"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--baseline", default="none")
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default: <logs-dir>/stats.csv")
    args = p.parse_args(argv)

    logs_dir = Path(args.logs_dir)
    scores = load_scores(logs_dir)
    rows = [summarize_run(path, scores) for path in sorted(logs_dir.glob("*.jsonl"))]
    results = compare(task_means(rows), baseline=args.baseline, resamples=args.resamples, seed=args.seed)
    if not results:
        raise SystemExit(f"Nothing to compare: need `{args.baseline}` and another config on the same tasks.")
    for r in results:
        print(slide_line(r))
    out = Path(args.out) if args.out else logs_dir / "stats.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                         for r in results)
    print(f"Wrote {out} ({args.resamples} resamples, seed {args.seed})")


if __name__ == "__main__":
    main()

"""Cost model: re-price baseline runs as if their tool outputs had been compressed.

Usage:
    python -m eval.costmodel                                   # filter + offload over logs/
    python -m eval.costmodel --configs configs/filter.yaml configs/offload.yaml
    python -m eval.costmodel --no-cache --out logs/costmodel_nocache.csv   # every prompt token uncached
    python -m eval.costmodel --token-scale 1.1                 # after calibrating chars/4 (eval/calibrate_tokens.py)

For each `none` run, every logged tool output goes through each policy (as eval/replay.py does)
to get the tokens it would have removed. A tool output from step k enters the prompt at the
next model call (the first one with step > k), as a cache write or as uncached input, and is
re-sent in every later call, normally as a cache read. So for each later call, the removed
tokens are subtracted, never below zero:
    first call after the output:  from cache_write, then from input_tokens
    every call after that:        from cache_read, then cache_write, then input_tokens
and the call is re-priced with prism.pricing.cost(), which picks the price tier by prompt size.
Model calls at step 0 (OpenHands' conversation-title call) never contain tool outputs.

This predicts only the *mechanical* saving: the agent takes exactly the same steps, with less
text. Comparing it with measured runs (see `compare`, written when logs of the policy configs
are present) splits the measured change into
    mechanical  = predicted saving
    behavioral  = measured saving - predicted saving  (the agent acting differently)

--no-cache prices every call with all prompt tokens as uncached input: the prediction to
register before the no-cache experiment (docs/analysis_plan.md).

Outputs:
    logs/costmodel.csv          one row per baseline run: measured cost, re-priced baseline,
                                and per policy: tokens removed, predicted cost, predicted saving
    logs/costmodel_compare.csv  one row per (harness, task, policy) when measured runs of that
                                policy's config exist: predicted vs measured saving per task
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import yaml

from prism import pricing, tokens
from prism.events import ModelCallEvent, RunResult, RunStart, ToolResultEvent, from_json_line
from prism.policy import build_policy, compress
from prism.store import DEFAULT_PREFIX


class _ListLogger:
    def __init__(self):
        self.events = []

    def log(self, event):
        self.events.append(event)


class _PathOnlyStore:
    """Offline stand-in for ShellStore/FileStore: same path format, writes nothing."""

    def __init__(self, path_prefix: str = DEFAULT_PREFIX):
        self.path_prefix = path_prefix

    def put(self, run_id, step, call_idx, text):
        return f"{self.path_prefix}/{run_id}/step{step}_call{call_idx}.txt"


# ---------- loading ----------

def load_run(path: Path) -> dict:
    events = [from_json_line(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        "start": next((e for e in events if isinstance(e, RunStart)), None),
        "result": next((e for e in events if isinstance(e, RunResult)), None),
        "calls": [e for e in events if isinstance(e, ModelCallEvent)],
        "tools": [e for e in events if isinstance(e, ToolResultEvent)],
    }


def load_runs(logs_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(logs_dir.glob("*.jsonl")):
        run = load_run(path)
        if run["start"] is not None:
            runs.append(run)
    return runs


# ---------- the model ----------

def removed_tokens(tools: list[ToolResultEvent], policy, token_scale: float = 1.0) -> list[tuple[int, int]]:
    """(step, tokens removed) per tool output, from running the policy on it."""
    logger, store = _ListLogger(), _PathOnlyStore()
    out = []
    for ev in tools:
        compress(policy, ev, store, logger)
        rec = logger.events[-1]
        out.append((ev.step, round((rec.tokens_before - rec.tokens_after) * token_scale)))
    return out


def adjusted_calls(calls: list[ModelCallEvent], removed: list[tuple[int, int]],
                   no_cache: bool = False) -> list[tuple[int, int, int, int]]:
    """Per call, (input, cache_read, cache_write, output) tokens after removing compressed text.

    `removed` may contain negative amounts (a policy that adds text); those are added back
    the same way. no_cache: all prompt tokens are treated as uncached input."""
    out = []
    pending = sorted(removed)            # (step, tokens), not yet in any prompt
    carried = 0                          # tokens already in the prompt, re-sent each call
    for c in calls:
        inp, cr, cw, o = c.input_tokens, c.cache_read_tokens, c.cache_write_tokens, c.output_tokens
        if no_cache:
            inp, cr, cw = inp + cr + cw, 0, 0
        if c.step <= 0:                  # not an agent step (OpenHands title call)
            out.append((inp, cr, cw, o))
            continue
        new = sum(t for s, t in pending if s < c.step)
        pending = [(s, t) for s, t in pending if s >= c.step]
        # re-sent text: cache reads first
        cr, rest = _take(cr, carried)
        cw, rest = _take(cw, rest)
        inp, _ = _take(inp, rest)
        # newly added text: cache write first
        cw, rest = _take(cw, new)
        inp, _ = _take(inp, rest)
        carried += new
        out.append((inp, cr, cw, o))
    return out


def _take(available: int, amount: int) -> tuple[int, int]:
    """Subtract `amount` from `available` without going below zero; returns (left, not taken).
    A negative amount (text added) is added in full."""
    if amount <= 0:
        return available - amount, 0
    taken = min(available, amount)
    return available - taken, amount - taken


def price(model: str, calls: list[tuple[int, int, int, int]]) -> float | None:
    try:
        return sum(pricing.cost(model, i, cr, cw, o) for i, cr, cw, o in calls)
    except KeyError:
        return None


def model_run(run: dict, policies: dict, *, no_cache: bool = False, token_scale: float = 1.0) -> dict:
    start, result, calls = run["start"], run["result"], run["calls"]
    base = [(c.input_tokens, c.cache_read_tokens, c.cache_write_tokens, c.output_tokens) for c in calls]
    if no_cache:
        base = [(i + cr + cw, 0, 0, o) for i, cr, cw, o in base]
    measured = [c.cost_usd for c in calls]
    base_cost = price(start.model, base)
    row = {
        "run_id": start.run_id, "task_id": start.task_id, "harness": start.harness,
        "config": start.config, "model": start.model, "repeat": start.repeat,
        "steps": result.total_steps if result else len(calls), "model_calls": len(calls),
        "cache_mode": "none" if no_cache else "as_logged",
        "measured_cost": round(sum(measured), 6) if calls and None not in measured else "",
        "base_cost": _r(base_cost),
    }
    for label, policy in policies.items():
        removed = removed_tokens(run["tools"], policy, token_scale)
        pred = price(start.model, adjusted_calls(calls, removed, no_cache))
        row[f"removed_tokens_{label}"] = sum(t for _, t in removed)
        row[f"pred_cost_{label}"] = _r(pred)
        row[f"pred_saving_{label}"] = _r(base_cost - pred) if None not in (base_cost, pred) else ""
        row[f"pred_saving_pct_{label}"] = (round(100 * (base_cost - pred) / base_cost, 2)
                                           if base_cost and pred is not None else "")
    return row


def _r(x):
    return "" if x is None else round(x, 6)


# ---------- checks ----------

def alignment(runs: list[dict]) -> dict:
    """Step check per harness: for each tool output at step k, is there a model call with
    step k+1, and does that call add at least as many new prompt tokens (input + cache write)
    as the output's estimated size? Off-by-one steps or a bad chars/token ratio show up here."""
    stats = defaultdict(lambda: {"outputs": 0, "next_call_found": 0, "new_tokens_cover_output": 0,
                                 "output_tokens": 0, "next_call_new_tokens": 0})
    for run in runs:
        h = run["start"].harness
        by_step = {c.step: c for c in run["calls"]}
        out_by_step = defaultdict(int)
        for t in run["tools"]:
            out_by_step[t.step] += tokens.count(t.output)
        for step, size in out_by_step.items():
            s = stats[h]
            s["outputs"] += 1
            nxt = by_step.get(step + 1)
            if nxt is None:
                continue
            s["next_call_found"] += 1
            new = nxt.input_tokens + nxt.cache_write_tokens
            s["new_tokens_cover_output"] += new >= size
            s["output_tokens"] += size
            s["next_call_new_tokens"] += new
    return dict(stats)


# ---------- predicted vs measured ----------

def compare(model_rows: list[dict], runs: list[dict], labels: list[str], baseline: str = "none") -> list[dict]:
    """Per (harness, task, policy): mean predicted saving over the baseline repeats, and measured
    saving = mean cost(baseline) - mean cost(policy config). behavioral = measured - predicted.
    A policy's measured runs are those whose config name equals its label (filter.yaml -> filter)."""
    measured = defaultdict(list)          # (harness, config, task) -> costs
    for run in runs:
        costs = [c.cost_usd for c in run["calls"]]
        if run["result"] is None or not costs or None in costs or run["result"].exit_status == "error":
            continue
        s = run["start"]
        measured[(s.harness, s.config, s.task_id)].append(sum(costs))
    pred = defaultdict(list)
    for r in model_rows:
        for label in labels:
            if r[f"pred_saving_{label}"] != "":
                pred[(r["harness"], label, r["task_id"])].append(r[f"pred_saving_{label}"])
    out = []
    for (harness, label, task), savings in sorted(pred.items()):
        none_costs = measured.get((harness, baseline, task))
        pol_costs = measured.get((harness, label, task))
        if not none_costs or not pol_costs:
            continue
        none_mean, pol_mean = _mean(none_costs), _mean(pol_costs)
        p = _mean(savings)
        m = none_mean - pol_mean
        out.append({"harness": harness, "task_id": task, "policy": label,
                    "none_runs": len(none_costs), "policy_runs": len(pol_costs),
                    "none_mean_cost": round(none_mean, 6), "policy_mean_cost": round(pol_mean, 6),
                    "predicted_saving": round(p, 6), "measured_saving": round(m, 6),
                    "behavioral_effect": round(m - p, 6)})
    return out


def _mean(xs):
    return sum(xs) / len(xs)


# ---------- CLI ----------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--configs", nargs="+", default=["configs/filter.yaml", "configs/offload.yaml"],
                   help="policy configs; each is labeled by its file name (filter.yaml -> filter)")
    p.add_argument("--baseline", default="none", help="config name of the uncompressed runs")
    p.add_argument("--no-cache", action="store_true", help="price all prompt tokens as uncached input")
    p.add_argument("--token-scale", type=float, default=1.0,
                   help="multiply chars/4 token estimates by this (from eval/calibrate_tokens.py)")
    p.add_argument("--harness", help="only runs of this harness (mini, openhands)")
    p.add_argument("--tasks", help="only tasks listed in this file (e.g. tasks/tasks.txt)")
    p.add_argument("--out", default=None, help="default: <logs-dir>/costmodel.csv")
    args = p.parse_args(argv)

    logs_dir = Path(args.logs_dir)
    runs = load_runs(logs_dir)
    if args.harness:
        runs = [r for r in runs if r["start"].harness == args.harness]
    if args.tasks:
        from eval.run import read_tasks
        keep = set(read_tasks(args.tasks))
        runs = [r for r in runs if r["start"].task_id in keep]
    baseline = [r for r in runs if r["start"].config == args.baseline and r["calls"]]
    if not baseline:
        raise SystemExit(f"No `{args.baseline}` runs with model calls in {logs_dir}/")
    policies = {Path(c).stem: build_policy(yaml.safe_load(Path(c).read_text())) for c in args.configs}

    rows = [model_run(r, policies, no_cache=args.no_cache, token_scale=args.token_scale) for r in baseline]
    out = Path(args.out) if args.out else logs_dir / "costmodel.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("Step check (tool output at step k -> model call k+1):")
    for h, s in sorted(alignment(baseline).items()):
        ratio = s["next_call_new_tokens"] / s["output_tokens"] if s["output_tokens"] else math.nan
        print(f"  {h}: {s['next_call_found']}/{s['outputs']} steps have a call at k+1; "
              f"its new tokens cover the output in {s['new_tokens_cover_output']}/{s['next_call_found']}; "
              f"new tokens / output estimate = {ratio:.2f}")

    print(f"\nPredicted saving ({'no cache' if args.no_cache else 'cache as logged'}, "
          f"token scale {args.token_scale}):")
    by_h = defaultdict(list)
    for r in rows:
        by_h[r["harness"]].append(r)
    for h, rs in sorted(by_h.items()):
        base = sum(r["base_cost"] for r in rs if r["base_cost"] != "")
        print(f"  {h}: {len(rs)} runs, baseline ${base:.4f}" +
              "".join(f"; {label} saves ${sum(r[f'pred_saving_{label}'] or 0 for r in rs):.4f} "
                      f"({100 * sum(r[f'pred_saving_{label}'] or 0 for r in rs) / base:.1f}%)"
                      for label in policies if base))
    print(f"Wrote {out}")

    cmp_rows = compare(rows, runs, list(policies), args.baseline)
    if cmp_rows:
        cmp_out = out.with_name(out.stem + "_compare.csv")
        with open(cmp_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(cmp_rows[0]))
            writer.writeheader()
            writer.writerows(cmp_rows)
        print(f"Predicted vs measured for {len(cmp_rows)} (task, policy) pairs -> {cmp_out}")
    else:
        print("No measured runs of these configs yet: predicted vs measured skipped.")


if __name__ == "__main__":
    main()

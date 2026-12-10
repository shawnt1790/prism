"""Logs -> results table.

Usage:
    python -m eval.metrics                 # all logs/*.jsonl
    python -m eval.metrics --logs-dir logs --out logs/results.csv

Writes one row per run to a CSV and prints a summary per config.
`solved` comes from logs/scores.json (written by eval/score.py) when the run log has none.
Per config it also reports cost per solved task (total cost / tasks solved) and, for offloading
configs, follow_up_cost_usd: the cost of the model calls that issued a follow-up read (a command
mentioning the offload path prefix, see --follow-up-prefix).
Token sizes of tool outputs use prism.tokens.count() (approximate); money comes from model calls.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from prism import tokens
from prism.events import CompressionRecord, ModelCallEvent, RunResult, RunStart, ToolResultEvent, from_json_line

FOLLOW_UP_PREFIX = "/tmp/prism"   # Store.path_prefix: commands mentioning it are follow-up reads

COLUMNS = ["run_id", "task_id", "harness", "config", "model", "repeat", "exit_status", "solved",
           "steps", "model_calls", "input_tokens", "cache_read_tokens", "cache_write_tokens",
           "output_tokens", "prompt_tokens_total", "cost_usd", "wall_clock_s",
           "tool_calls", "tool_output_tokens_raw", "max_tool_output_tokens",
           "compressions", "tokens_before", "tokens_after",
           "follow_up_reads", "follow_up_cost_usd", "complete"]


def load_scores(logs_dir: Path) -> dict:
    path = logs_dir / "scores.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def summarize_run(path: Path, scores: dict | None = None) -> dict:
    events = [from_json_line(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next((e for e in events if isinstance(e, RunStart)), None)
    result = next((e for e in events if isinstance(e, RunResult)), None)
    calls = [e for e in events if isinstance(e, ModelCallEvent)]
    tools = [e for e in events if isinstance(e, ToolResultEvent)]
    comps = [e for e in events if isinstance(e, CompressionRecord)]

    costs = [c.cost_usd for c in calls]
    # model calls whose tool calls re-read an offloaded file
    follow_up_steps = {t.step for t in tools if FOLLOW_UP_PREFIX in t.command}
    follow_up_costs = [c.cost_usd for c in calls if c.step in follow_up_steps]
    row = {
        "run_id": (start or result).run_id if (start or result) else path.stem,
        "task_id": start.task_id if start else "",
        "harness": start.harness if start else "",
        "config": start.config if start else "",
        "model": start.model if start else "",
        "repeat": start.repeat if start else "",
        "exit_status": result.exit_status if result else "incomplete",
        "solved": "" if result is None or result.solved is None else result.solved,
        "steps": result.total_steps if result else len(calls),
        "model_calls": len(calls),
        "input_tokens": sum(c.input_tokens for c in calls),
        "cache_read_tokens": sum(c.cache_read_tokens for c in calls),
        "cache_write_tokens": sum(c.cache_write_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "cost_usd": round(sum(costs), 6) if costs and None not in costs else "",
        "wall_clock_s": result.wall_clock_s if result else "",
        "tool_calls": len(tools),
        "tool_output_tokens_raw": sum(tokens.count(t.output) for t in tools),
        "max_tool_output_tokens": max((tokens.count(t.output) for t in tools), default=0),
        "compressions": len(comps),
        "tokens_before": sum(c.tokens_before for c in comps),
        "tokens_after": sum(c.tokens_after for c in comps),
        "follow_up_reads": sum(FOLLOW_UP_PREFIX in t.command for t in tools),
        "follow_up_cost_usd": round(sum(follow_up_costs), 6) if None not in follow_up_costs else "",
        "complete": result is not None,
    }
    if row["solved"] == "" and scores:
        scored = scores.get(row["run_id"], {}).get("solved")
        if scored is not None:
            row["solved"] = scored
    row["prompt_tokens_total"] = row["input_tokens"] + row["cache_read_tokens"] + row["cache_write_tokens"]
    return row


def _mean(values):
    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(values) / len(values) if values else None


def summarize_by_config(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["harness"], r["config"])].append(r)
    out = []
    for (harness, config), rs in sorted(groups.items()):
        solved_known = [r for r in rs if r["solved"] != ""]
        n_solved = sum(r["solved"] is True for r in solved_known)
        # every run's cost counts, solved or not (runs without priced calls add nothing)
        costs = [r["cost_usd"] for r in rs if r["cost_usd"] != ""]
        cost_per_solved = sum(costs) / n_solved if n_solved else None
        out.append({
            "harness": harness,
            "config": config,
            "runs": len(rs),
            "submitted": sum(r["exit_status"] == "submitted" for r in rs),
            "solved": f"{sum(r['solved'] is True for r in solved_known)}/{len(solved_known)}" if solved_known else "n/a",
            "mean_steps": _mean([r["steps"] for r in rs]),
            "mean_prompt_tokens": _mean([r["prompt_tokens_total"] for r in rs]),
            "mean_output_tokens": _mean([r["output_tokens"] for r in rs]),
            "mean_cost_usd": _mean([r["cost_usd"] for r in rs]),
            "mean_tool_output_tokens": _mean([r["tool_output_tokens_raw"] for r in rs]),
            "cost_per_solved_usd": cost_per_solved,
            "follow_up_reads": sum(r["follow_up_reads"] for r in rs),
            "follow_up_cost_usd": sum(r["follow_up_cost_usd"] for r in rs if r["follow_up_cost_usd"] != ""),
        })
    return out


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}" if v < 1 else f"{v:,.0f}"
    return str(v)


def main(argv=None):
    global FOLLOW_UP_PREFIX
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--out", default=None, help="CSV path (default: <logs-dir>/results.csv)")
    p.add_argument("--follow-up-prefix", default=FOLLOW_UP_PREFIX,
                   help="offload path_prefix; commands mentioning it count as follow-up reads")
    args = p.parse_args(argv)
    FOLLOW_UP_PREFIX = args.follow_up_prefix

    logs_dir = Path(args.logs_dir)
    paths = sorted(logs_dir.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"No .jsonl logs in {logs_dir}/")
    scores = load_scores(logs_dir)
    rows = [summarize_run(p, scores) for p in paths]

    out = Path(args.out) if args.out else logs_dir / "results.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_by_config(rows)
    headers = list(summary[0].keys())
    width = {h: max(len(h), *(len(_fmt(s[h])) for s in summary)) for h in headers}
    print("  ".join(f"{h:>{width[h]}}" for h in headers))
    for s in summary:
        print("  ".join(f"{_fmt(s[h]):>{width[h]}}" for h in headers))
    incomplete = [r["run_id"] for r in rows if not r["complete"]]
    if incomplete:
        print(f"\nIncomplete runs (no result line): {incomplete}")
    print(f"\nPer-run table: {out}")


if __name__ == "__main__":
    main()
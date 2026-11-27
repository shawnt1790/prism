"""Pick the evaluation tasks from the candidate baseline runs (step 3 of task selection).

Usage (after running the candidates with configs/none.yaml, and ideally eval/score.py):
    python -m eval.select_tasks                 # top 25 -> tasks/tasks.txt
    python -m eval.select_tasks --n 25 --threshold 2000

Ranks each candidate by the largest single tool output in its baseline run (what a policy
threshold acts on), then by total tool-output tokens. Runs that crashed are left out.
Prints the ranking, including solved status when eval/score.py has run, and how many tasks
have at least one output above --threshold, the number to discuss when tuning thresholds.
"""

import argparse
from pathlib import Path

from eval.metrics import load_scores, summarize_run
from eval.run import read_tasks


def best_rows(rows: list[dict], candidates: list[str] | None) -> dict[str, dict]:
    """One row per task: its baseline run with the largest single output (over repeats)."""
    best = {}
    for r in rows:
        if r["config"] != "none" or r["exit_status"] in ("error", "incomplete"):
            continue
        if candidates is not None and r["task_id"] not in candidates:
            continue
        key = (r["max_tool_output_tokens"], r["tool_output_tokens_raw"])
        prev = best.get(r["task_id"])
        if prev is None or key > (prev["max_tool_output_tokens"], prev["tool_output_tokens_raw"]):
            best[r["task_id"]] = r
    return best


def rank(best: dict[str, dict]) -> list[dict]:
    return sorted(best.values(), key=lambda r: (-r["max_tool_output_tokens"],
                                                -r["tool_output_tokens_raw"], r["task_id"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--candidates", default="tasks/candidates_full.txt")
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--threshold", type=int, default=2000, help="tokens; for the summary line only")
    p.add_argument("--out", default="tasks/tasks.txt")
    args = p.parse_args(argv)

    logs_dir = Path(args.logs_dir)
    scores = load_scores(logs_dir)
    rows = [summarize_run(path, scores) for path in sorted(logs_dir.glob("*.jsonl"))]
    cand_path = Path(args.candidates)
    candidates = set(read_tasks(cand_path)) if cand_path.exists() else None
    ranked = rank(best_rows(rows, candidates))
    if not ranked:
        raise SystemExit("No usable baseline (none) runs found in " + str(logs_dir))

    chosen = ranked[: args.n]
    print(f"{'#':>3}  {'largest':>8}  {'all output':>10}  {'steps':>5}  {'solved':>6}  task")
    for i, r in enumerate(ranked, 1):
        mark = "*" if i <= args.n else " "
        solved = "-" if r["solved"] == "" else ("yes" if r["solved"] else "no")
        print(f"{i:>3}{mark} {r['max_tool_output_tokens']:>8,}  {r['tool_output_tokens_raw']:>10,}  "
              f"{r['steps']:>5}  {solved:>6}  {r['task_id']}")

    over = sum(r["max_tool_output_tokens"] > args.threshold for r in chosen)
    solved_known = [r for r in chosen if r["solved"] != ""]
    print(f"\nChosen {len(chosen)} (*). {over} have an output over {args.threshold:,} tokens; "
          f"largest single output overall: {ranked[0]['max_tool_output_tokens']:,} tokens.")
    if solved_known:
        n_solved = sum(r["solved"] is True for r in solved_known)
        print(f"Baseline solved {n_solved}/{len(solved_known)} of the chosen tasks.")
    if candidates is not None:
        missing = sorted(candidates - {r["task_id"] for r in ranked})
        if missing:
            print(f"No usable baseline yet for {len(missing)} candidate(s): {', '.join(missing)}")

    lines = [f"# {len(chosen)} evaluation tasks, chosen by eval/select_tasks.py from {cand_path.name}",
             "# ranked by the largest single tool output in the baseline (none) run",
             "# columns: task id, largest output (tokens), all tool output (tokens), baseline solved"]
    for r in chosen:
        solved = "?" if r["solved"] == "" else ("solved" if r["solved"] else "unsolved")
        lines.append(f"{r['task_id']:<40} # {r['max_tool_output_tokens']}, {r['tool_output_tokens_raw']}, {solved}")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
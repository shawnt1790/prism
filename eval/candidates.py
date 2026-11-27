"""Pick candidate tasks for the evaluation (step 1 of task selection).

Usage (needs internet for the dataset; no Docker):
    python -m eval.candidates                       # 35 candidates -> tasks/candidates_full.txt
    python -m eval.candidates --n 30 --max-per-repo 6

Goal: tasks where the agent is likely to see long tool output, so compression has something
to act on. Without running anything, the best signal in the dataset is how many tests the
task's test files contain (PASS_TO_PASS + FAIL_TO_PASS): running a large test file prints a
long log. Then:
  * keep the dataset's middle difficulties ("15 min - 1 hour", "1-4 hours"): "<15 min fix"
    tasks finish in a few steps, ">4 hours" ones are rarely solved;
  * spread across repositories (round robin, at most --max-per-repo each), so results are
    not about one codebase;
  * always keep the 6 tasks already tried at the checkpoint (their baselines are reused).

Step 2 runs every candidate once with configs/none.yaml; step 3 (eval/select_tasks.py) keeps
the 25 whose real logs show the largest outputs.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KEEP_DIFFICULTIES = {"15 min - 1 hour", "1-4 hours"}


def n_tests(row: dict) -> int:
    total = 0
    for key in ("PASS_TO_PASS", "FAIL_TO_PASS"):
        value = row.get(key) or []
        total += len(json.loads(value) if isinstance(value, str) else value)
    return total


def pick(rows: list[dict], n: int, max_per_repo: int, always: list[str]) -> list[dict]:
    by_id = {r["instance_id"]: r for r in rows}
    chosen = [by_id[i] for i in always if i in by_id]
    taken = {r["instance_id"] for r in chosen}
    per_repo = defaultdict(int)
    for r in chosen:
        per_repo[r["repo"]] += 1

    pools = defaultdict(list)
    for r in rows:
        if r["instance_id"] not in taken and r.get("difficulty") in KEEP_DIFFICULTIES:
            pools[r["repo"]].append(r)
    for repo in pools:
        pools[repo].sort(key=lambda r: (-n_tests(r), r["instance_id"]))
    # repos with the most test-heavy tasks first, so ties go to them
    order = sorted(pools, key=lambda repo: (-n_tests(pools[repo][0]), repo))

    while len(chosen) < n:
        added = False
        for repo in order:
            if len(chosen) >= n:
                break
            if pools[repo] and per_repo[repo] < max_per_repo:
                r = pools[repo].pop(0)
                chosen.append(r)
                per_repo[repo] += 1
                added = True
        if not added:
            break
    return chosen


def write_list(chosen: list[dict], out: Path, dataset: str) -> None:
    lines = [f"# Evaluation candidates from {dataset}, chosen by eval/candidates.py.",
             "# Run each once with configs/none.yaml, then: python -m eval.select_tasks",
             "# columns: task id, repository, difficulty, tests in the task's test files"]
    for r in chosen:
        lines.append(f"{r['instance_id']:<40} # {r['repo']}, {r.get('difficulty', '?')}, {n_tests(r)} tests")
    out.write_text("\n".join(lines) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=35)
    p.add_argument("--max-per-repo", type=int, default=7)
    p.add_argument("--out", default="tasks/candidates_full.txt")
    args = p.parse_args(argv)

    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text()) or {}
    dataset = base.get("dataset", "princeton-nlp/SWE-bench_Verified")
    from datasets import load_dataset

    from eval.run import read_tasks
    rows = [dict(r) for r in load_dataset(dataset, split=base.get("split", "test"))]
    always = read_tasks(ROOT / "tasks" / "candidates.txt")
    chosen = pick(rows, args.n, args.max_per_repo, always)

    out = Path(args.out)
    write_list(chosen, out, dataset)
    repos = defaultdict(int)
    for r in chosen:
        repos[r["repo"]] += 1
    print(f"Wrote {len(chosen)} candidates to {out}: " + ", ".join(f"{k} {v}" for k, v in sorted(repos.items())))
    print(f"Next: python -m eval.run --config configs/none.yaml --tasks {out} --workers 3")


if __name__ == "__main__":
    main()
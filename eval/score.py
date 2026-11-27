"""Score runs with the official SWE-bench evaluation: fills in `solved`.

Usage (from the repo root, with Docker running):
    python -m eval.score                  # score every run not scored yet
    python -m eval.score --workers 2      # parallel test containers
    python -m eval.score --overwrite      # re-score everything

Reads the patches eval/run.py saved in logs/preds/<harness>-<config>-r<N>.json, runs each
task's real tests in its SWE-bench container (swebench 4.1.0), and records the outcome per run
in logs/scores.json:

    {"mini-none-django__django-15695-r1": {"solved": true, "status": "resolved"}, ...}

status is resolved | unresolved | empty_patch (agent submitted nothing) | error (the test run
itself failed; solved stays null). eval/metrics.py reads this file. The run logs are not edited.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PREDS_RE = re.compile(r"^(?:(?P<harness>[a-z0-9_]+)-)?(?P<config>[A-Za-z0-9_.]+)-r(?P<repeat>\d+)$")


def parse_preds_name(path: Path) -> tuple[str, str, int]:
    """'mini-none-r1.json' -> ('mini', 'none', 1). Checkpoint files ('none-r1.json') are mini."""
    m = PREDS_RE.match(path.stem)
    if not m:
        raise ValueError(f"Unexpected predictions file name: {path.name}")
    return m["harness"] or "mini", m["config"], int(m["repeat"])


def run_id_for(harness: str, config: str, instance_id: str, repeat: int) -> str:
    return f"{harness}-{config}-{instance_id}-r{repeat}"   # same as eval/run.py


def outcomes_from_report(report: dict) -> dict[str, dict]:
    """SWE-bench report -> {instance_id: {"solved", "status"}}."""
    out = {}
    for iid in report.get("resolved_ids", []):
        out[iid] = {"solved": True, "status": "resolved"}
    for iid in report.get("unresolved_ids", []):
        out[iid] = {"solved": False, "status": "unresolved"}
    for iid in report.get("empty_patch_ids", []):
        out[iid] = {"solved": False, "status": "empty_patch"}
    for iid in report.get("error_ids", []) + report.get("incomplete_ids", []):
        out.setdefault(iid, {"solved": None, "status": "error"})
    return out


def load_scores(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def image_for(instance_id: str) -> str:
    return f"docker.io/swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest".lower()


def ensure_images(instance_ids: list[str]) -> None:
    """Pull with the docker CLI so DOCKER_DEFAULT_PLATFORM=linux/amd64 applies on Apple-chip
    Macs (swebench's own pull doesn't pass a platform and fails there)."""
    for iid in instance_ids:
        name = image_for(iid)
        if subprocess.run(["docker", "image", "inspect", name], capture_output=True).returncode != 0:
            print(f"  pulling {name}...", flush=True)
            pulled = subprocess.run(["docker", "pull", name], capture_output=True, text=True)
            if pulled.returncode != 0:
                raise RuntimeError(f"docker pull {name} failed: "
                                   f"{(pulled.stderr or pulled.stdout).strip()[-500:]}")


def score_file(preds_file: Path, *, logs_dir: Path, scores: dict, dataset: str, split: str,
               workers: int, overwrite: bool) -> dict:
    harness, config, repeat = parse_preds_name(preds_file)
    preds = json.loads(preds_file.read_text())
    todo = {iid: p for iid, p in preds.items()
            if overwrite or run_id_for(harness, config, iid, repeat) not in scores}
    if not todo:
        print(f"{preds_file.name}: already scored")
        return {}

    print(f"{preds_file.name}: scoring {len(todo)} run(s)", flush=True)
    work = logs_dir / "scoring"
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / f"{preds_file.stem}.jsonl"
    tmp.write_text("".join(json.dumps(p) + "\n" for p in todo.values()))
    model_name = next(iter(todo.values()))["model_name_or_path"]

    nonempty = [iid for iid, p in todo.items() if (p.get("model_patch") or "").strip()]
    ensure_images(nonempty)

    eval_id = f"{preds_file.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    cmd = [sys.executable, "-m", "swebench.harness.run_evaluation",
           "-d", dataset, "-s", split, "-p", str(tmp.resolve()), "-id", eval_id,
           "--max_workers", str(workers), "-n", "swebench",
           "--cache_level", "instance",      # keep task images; the agent runs need them too
           "--report_dir", str(work.resolve()), "-i", *todo]
    proc = subprocess.run(cmd, cwd=work, text=True)
    report_path = work / f"{model_name.replace('/', '__')}.{eval_id}.json"
    if proc.returncode != 0 or not report_path.exists():
        print(f"  SWE-bench evaluation failed for {preds_file.name} (exit {proc.returncode}); "
              f"see {work}/logs/run_evaluation/{eval_id}/")
        return {}

    new = {}
    for iid, outcome in outcomes_from_report(json.loads(report_path.read_text())).items():
        if iid in todo:
            new[run_id_for(harness, config, iid, repeat)] = outcome
    solved = sum(o["solved"] is True for o in new.values())
    print(f"  {solved}/{len(new)} solved")
    return new


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--preds", nargs="*", help="specific predictions files (default: logs/preds/*.json)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--overwrite", action="store_true", help="re-score runs already in scores.json")
    args = p.parse_args(argv)

    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text()) or {}
    dataset = base.get("dataset", "princeton-nlp/SWE-bench_Verified")
    split = base.get("split", "test")

    logs_dir = Path(args.logs_dir)
    files = [Path(f) for f in args.preds] if args.preds else sorted((logs_dir / "preds").glob("*.json"))
    if not files:
        raise SystemExit(f"No predictions in {logs_dir}/preds/ (run eval.run first)")

    scores_path = logs_dir / "scores.json"
    scores = load_scores(scores_path)
    for f in files:
        scores.update(score_file(f, logs_dir=logs_dir, scores=scores, dataset=dataset, split=split,
                                 workers=args.workers, overwrite=args.overwrite))
        scores_path.write_text(json.dumps(dict(sorted(scores.items())), indent=2))
    total = len(scores)
    print(f"Done: {sum(o['solved'] is True for o in scores.values())}/{total} solved overall "
          f"-> {scores_path}. Next: python -m eval.metrics")


if __name__ == "__main__":
    main()
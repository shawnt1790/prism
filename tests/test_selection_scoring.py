"""Task selection (eval.candidates, eval.select_tasks) and scoring (eval.score), no Docker or API."""

import json
from pathlib import Path

import pytest

from eval import candidates, score

# ---------- candidates ----------


def row(iid, repo, difficulty="15 min - 1 hour", tests=10):
    return {"instance_id": iid, "repo": repo, "difficulty": difficulty,
            "PASS_TO_PASS": json.dumps([f"t{i}" for i in range(tests - 1)]),
            "FAIL_TO_PASS": json.dumps(["f"])}


def test_candidates_spread_repos_skip_easy_and_keep_previous():
    rows = ([row(f"django__django-{i}", "django/django", tests=100 + i) for i in range(10)]
            + [row(f"sympy__sympy-{i}", "sympy/sympy", tests=50 + i) for i in range(10)]
            + [row("pytest-dev__pytest-1", "pytest-dev/pytest", tests=5)]
            + [row("easy__easy-1", "easy/easy", difficulty="<15 min fix", tests=999)])
    chosen = candidates.pick(rows, n=8, max_per_repo=3, always=["pytest-dev__pytest-1"])
    ids = [r["instance_id"] for r in chosen]
    assert ids[0] == "pytest-dev__pytest-1"                   # previously tried tasks kept first
    assert "easy__easy-1" not in ids                          # "<15 min fix" skipped
    assert sum(i.startswith("django") for i in ids) == 3      # per-repo cap
    assert sum(i.startswith("sympy") for i in ids) == 3
    assert "django__django-9" in ids                          # most tests first within a repo
    assert len(ids) == 7                                      # cap exhausted before n


def test_candidates_list_is_readable_by_the_runner(tmp_path):
    from eval.run import read_tasks
    out = tmp_path / "c.txt"
    candidates.write_list([row("a__b-1", "a/b", tests=3)], out, "ds")
    assert read_tasks(out) == ["a__b-1"]


# ---------- scoring ----------


def test_preds_names_old_and_new():
    assert score.parse_preds_name(Path("mini-none-r1.json")) == ("mini", "none", 1)
    assert score.parse_preds_name(Path("swe_agent-filter-r2.json")) == ("swe_agent", "filter", 2)
    assert score.parse_preds_name(Path("none-r1.json")) == ("mini", "none", 1)   # checkpoint files


def test_report_outcomes():
    out = score.outcomes_from_report({"resolved_ids": ["a"], "unresolved_ids": ["b"],
                                      "empty_patch_ids": ["c"], "error_ids": ["d"]})
    assert out == {"a": {"solved": True, "status": "resolved"},
                   "b": {"solved": False, "status": "unresolved"},
                   "c": {"solved": False, "status": "empty_patch"},
                   "d": {"solved": None, "status": "error"}}


def test_score_file_runs_swebench_and_maps_run_ids(tmp_path, monkeypatch):
    preds = tmp_path / "preds" / "mini-none-r1.json"
    preds.parent.mkdir()
    preds.write_text(json.dumps({
        "x__x-1": {"model_name_or_path": "prism-mini-none", "instance_id": "x__x-1", "model_patch": "diff"},
        "x__x-2": {"model_name_or_path": "prism-mini-none", "instance_id": "x__x-2", "model_patch": ""},
    }))
    calls = []

    def fake_run(cmd, cwd=None, text=None):
        calls.append(cmd)
        eval_id = cmd[cmd.index("-id") + 1]
        (Path(cwd) / f"prism-mini-none.{eval_id}.json").write_text(
            json.dumps({"resolved_ids": ["x__x-1"], "empty_patch_ids": ["x__x-2"]}))

        class P:
            returncode = 0
        return P()

    monkeypatch.setattr(score.subprocess, "run", fake_run)
    monkeypatch.setattr(score, "ensure_images", lambda ids: None)
    new = score.score_file(preds, logs_dir=tmp_path, scores={}, dataset="d", split="test",
                           workers=1, overwrite=False)
    assert new == {"mini-none-x__x-1-r1": {"solved": True, "status": "resolved"},
                   "mini-none-x__x-2-r1": {"solved": False, "status": "empty_patch"}}
    cmd = calls[0]
    assert "--cache_level" in cmd and cmd[cmd.index("--cache_level") + 1] == "instance"
    # already scored runs are skipped
    assert score.score_file(preds, logs_dir=tmp_path, scores=new, dataset="d", split="test",
                            workers=1, overwrite=False) == {}


# ---------- select_tasks + metrics (real runner, fake model) ----------

minisweagent = pytest.importorskip("minisweagent")


def baseline_run(tmp_path, task_id, command):
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel

    from eval import run
    usage = {"prompt_tokens": 100, "completion_tokens": 5}

    def reply(c):
        return {"role": "assistant", "content": c,
                "extra": {"actions": [{"command": c}], "response": {"usage": usage}}}

    model = DeterministicModel(outputs=[reply(command), reply("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")])
    return run.run_one(instance={"instance_id": task_id, "problem_statement": "x"}, config_name="none",
                       policy_cfg={"policy": "none"},
                       mini_config={"agent": {"system_template": "s", "instance_template": "{{task}}",
                                              "step_limit": 5},
                                    "model": {"model_name": "anthropic/claude-haiku-5-5"}},
                       repeat=1, cost_limit=0, logs_dir=tmp_path, env=LocalEnvironment(), model=model)


def test_select_tasks_ranks_by_largest_output_and_uses_scores(tmp_path, capsys):
    from eval import metrics, select_tasks
    baseline_run(tmp_path, "small__s-1", "seq 1 10")
    baseline_run(tmp_path, "big__b-1", "seq 1 5000")
    (tmp_path / "scores.json").write_text(json.dumps(
        {"mini-none-big__b-1-r1": {"solved": True, "status": "resolved"}}))

    row = metrics.summarize_run(tmp_path / "mini-none-big__b-1-r1.jsonl", metrics.load_scores(tmp_path))
    assert row["solved"] is True and row["harness"] == "mini"
    assert row["max_tool_output_tokens"] > 1000

    cands = tmp_path / "cands.txt"
    cands.write_text("small__s-1\nbig__b-1\nnever__run-1\n")
    out = tmp_path / "tasks.txt"
    select_tasks.main(["--logs-dir", str(tmp_path), "--candidates", str(cands),
                       "--n", "1", "--out", str(out)])
    from eval.run import read_tasks
    assert read_tasks(out) == ["big__b-1"]
    printed = capsys.readouterr().out
    assert "never__run-1" in printed          # reports candidates with no baseline yet
    metrics.main(["--logs-dir", str(tmp_path)])
    assert "1/1" in capsys.readouterr().out   # solved column picks up scores.json
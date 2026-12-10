"""eval.metrics: cost per solved task and the cost of follow-up reads."""

from prism.events import ModelCallEvent, RunResult, RunStart, ToolResultEvent, to_json_line
from eval import metrics


def write_run(path, run_id, config, solved, cost_per_call, commands):
    lines = [to_json_line(RunStart(run_id, "demo__demo-1", "mini", config, "claude-haiku-5-5", 1, "2.4.6", "abc"))]
    for step, cmd in enumerate(commands, start=1):
        lines.append(to_json_line(ModelCallEvent(run_id, step, "claude-haiku-5-5", 10, 0, 100, 5,
                                                 cost_per_call, 1.0)))
        lines.append(to_json_line(ToolResultEvent(run_id, step, 0, "bash", cmd, "out\n", 0, None, {})))
    lines.append(to_json_line(RunResult(run_id, "demo__demo-1", "mini", config, "claude-haiku-5-5", 1,
                                        solved, "submitted", len(commands), len(commands),
                                        cost_per_call * len(commands), 1.0)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_follow_up_cost_counts_calls_that_reread(tmp_path):
    write_run(tmp_path / "a.jsonl", "r1", "offload", True, 0.01,
              ["pytest", "sed -n '1,50p' /tmp/prism/r1/step1_call0.txt", "grep -n x /tmp/prism/r1/step1_call0.txt", "ls"])
    row = metrics.summarize_run(tmp_path / "a.jsonl")
    assert row["follow_up_reads"] == 2
    assert row["follow_up_cost_usd"] == 0.02


def test_cost_per_solved_uses_every_runs_cost(tmp_path):
    write_run(tmp_path / "a.jsonl", "r1", "filter", True, 0.01, ["a", "b"])
    write_run(tmp_path / "b.jsonl", "r2", "filter", False, 0.01, ["a", "b", "c", "d"])
    rows = [metrics.summarize_run(p) for p in sorted(tmp_path.glob("*.jsonl"))]
    (s,) = metrics.summarize_by_config(rows)
    assert abs(s["cost_per_solved_usd"] - 0.06) < 1e-9          # $0.06 spent for 1 solve


def test_follow_up_prefix_flag(tmp_path, capsys):
    write_run(tmp_path / "a.jsonl", "r1", "offload", True, 0.01, ["cat /data/off/r1/x.txt"])
    old = metrics.FOLLOW_UP_PREFIX
    try:
        metrics.main(["--logs-dir", str(tmp_path), "--follow-up-prefix", "/data/off"])
        assert "follow_up_reads" in capsys.readouterr().out
        assert metrics.summarize_run(tmp_path / "a.jsonl")["follow_up_reads"] == 1
    finally:
        metrics.FOLLOW_UP_PREFIX = old

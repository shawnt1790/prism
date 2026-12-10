"""eval.costmodel: removed tokens leave the prompt from the next call on, re-priced correctly."""

from pathlib import Path

import pytest

from eval import costmodel
from prism import pricing
from prism.events import ModelCallEvent, RunResult, RunStart, ToolResultEvent, to_json_line
from prism.policies.filter import FilterPolicy

MODEL = "claude-haiku-5-5"


def call(step, inp, cr, cw, out=10, run_id="r"):
    return ModelCallEvent(run_id=run_id, step=step, model=MODEL, input_tokens=inp, cache_read_tokens=cr,
                          cache_write_tokens=cw, output_tokens=out,
                          cost_usd=pricing.cost(MODEL, inp, cr, cw, out), latency_s=1.0)


def tool(step, output, run_id="r", call_idx=0):
    return ToolResultEvent(run_id=run_id, step=step, call_idx=call_idx, tool="bash", command="cat x",
                           output=output, exit_code=0, error=None, meta={})


def test_removed_text_leaves_cache_write_then_cache_reads():
    calls = [call(1, 5, 0, 1000), call(2, 2, 1000, 3000), call(3, 2, 4000, 200), call(4, 2, 4200, 100)]
    # 2000 tokens removed from the step-1 output; nothing from step 2
    adj = costmodel.adjusted_calls(calls, [(1, 2000), (2, 0)])
    assert adj[0] == (5, 0, 1000, 10)            # before the output exists: unchanged
    assert adj[1] == (2, 1000, 1000, 10)         # enters as a cache write
    assert adj[2] == (2, 2000, 200, 10)          # re-sent as cache reads
    assert adj[3] == (2, 2200, 100, 10)


def test_never_below_zero_and_overflow_goes_to_input():
    calls = [call(1, 0, 0, 100), call(2, 500, 100, 300)]
    adj = costmodel.adjusted_calls(calls, [(1, 700)])
    assert adj[1] == (100, 100, 0, 10)           # 300 from cache write, 400 from input
    adj = costmodel.adjusted_calls(calls, [(1, 10_000)])
    assert all(min(c) >= 0 for c in adj)


def test_carried_text_falls_back_when_cache_was_missed():
    calls = [call(1, 0, 0, 100), call(2, 0, 100, 2000), call(3, 2100, 0, 50)]   # call 3: cache miss
    adj = costmodel.adjusted_calls(calls, [(1, 1000)])
    assert adj[2] == (1150, 0, 0, 10)            # cache write, then input


def test_step_zero_calls_are_left_alone():
    calls = [call(0, 4, 0, 1900), call(1, 4, 0, 1800), call(2, 2, 1800, 5000)]
    adj = costmodel.adjusted_calls(calls, [(1, 1000)])
    assert adj[0] == (4, 0, 1900, 10) and adj[2] == (2, 1800, 4000, 10)


def test_no_cache_moves_everything_to_input():
    calls = [call(1, 5, 0, 1000), call(2, 2, 1000, 3000)]
    adj = costmodel.adjusted_calls(calls, [(1, 2000)], no_cache=True)
    assert adj == [(1005, 0, 0, 10), (2002, 0, 0, 10)]


def test_added_text_is_charged():
    calls = [call(1, 0, 0, 100), call(2, 0, 100, 300), call(3, 0, 400, 50)]
    adj = costmodel.adjusted_calls(calls, [(1, -40)])
    assert adj[1] == (0, 100, 340, 10) and adj[2] == (0, 440, 50, 10)


def test_price_tier_follows_the_smaller_prompt():
    # 110K prompt is in the expensive tier; removing 20K puts it in the cheap one
    big = [call(1, 0, 0, 1000), call(2, 0, 90_000, 20_000)]
    before = costmodel.price(MODEL, [(c.input_tokens, c.cache_read_tokens, c.cache_write_tokens,
                                      c.output_tokens) for c in big])
    after = costmodel.price(MODEL, costmodel.adjusted_calls(big, [(1, 20_000)]))
    assert after < before * 0.3


def write_run(path: Path, config: str, run_id: str, task="demo__demo-1", harness="mini", repeat=1,
              big_output=True):
    out = "\n".join(f"line {i} " + "x" * 70 for i in range(2000)) if big_output else "ok\n"
    calls = [call(1, 5, 0, 2000, run_id=run_id), call(2, 2, 2000, 45_000, run_id=run_id),
             call(3, 2, 47_000, 300, run_id=run_id)]
    lines = [to_json_line(RunStart(run_id, task, harness, config, MODEL, repeat, "2.4.6", "abc"))]
    lines += [to_json_line(calls[0]), to_json_line(tool(1, out, run_id)),
              to_json_line(calls[1]), to_json_line(tool(2, "done\n", run_id)), to_json_line(calls[2])]
    lines.append(to_json_line(RunResult(run_id, task, harness, config, MODEL, repeat, None, "submitted",
                                        3, 3, sum(c.cost_usd for c in calls), 10.0)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_model_run_matches_measured_and_predicts_a_saving(tmp_path):
    write_run(tmp_path / "a.jsonl", "none", "mini-none-demo__demo-1-r1")
    run = costmodel.load_run(tmp_path / "a.jsonl")
    row = costmodel.model_run(run, {"filter": FilterPolicy()})
    assert row["base_cost"] == pytest.approx(row["measured_cost"], abs=1e-6)
    assert row["removed_tokens_filter"] > 30_000
    assert 0 < row["pred_saving_filter"] < row["base_cost"]
    assert row["pred_cost_filter"] == pytest.approx(row["base_cost"] - row["pred_saving_filter"], abs=1e-6)


def test_alignment_check(tmp_path):
    write_run(tmp_path / "a.jsonl", "none", "r1")
    s = costmodel.alignment([costmodel.load_run(tmp_path / "a.jsonl")])["mini"]
    assert s["outputs"] == 2 and s["next_call_found"] == 2 and s["new_tokens_cover_output"] == 2


def test_compare_splits_mechanical_and_behavioral(tmp_path):
    for r in (1, 2):
        write_run(tmp_path / f"none{r}.jsonl", "none", f"mini-none-demo__demo-1-r{r}", repeat=r)
        # the filter run happened to need no big output at all: it is cheaper than predicted
        write_run(tmp_path / f"filter{r}.jsonl", "filter", f"mini-filter-demo__demo-1-r{r}", repeat=r,
                  big_output=False)
    runs = costmodel.load_runs(tmp_path)
    rows = [costmodel.model_run(r, {"filter": FilterPolicy()}) for r in runs if r["start"].config == "none"]
    (cmp,) = costmodel.compare(rows, runs, ["filter"])
    assert (cmp["none_runs"], cmp["policy_runs"]) == (2, 2)
    assert cmp["predicted_saving"] == pytest.approx(rows[0]["pred_saving_filter"], abs=1e-6)
    assert cmp["behavioral_effect"] == pytest.approx(cmp["measured_saving"] - cmp["predicted_saving"], abs=1e-6)


def test_cli_writes_csv(tmp_path, capsys):
    write_run(tmp_path / "a.jsonl", "none", "mini-none-demo__demo-1-r1")
    root = Path(__file__).resolve().parents[1]
    costmodel.main(["--logs-dir", str(tmp_path), "--configs", str(root / "configs" / "filter.yaml"),
                    str(root / "configs" / "offload.yaml")])
    header = (tmp_path / "costmodel.csv").read_text().splitlines()[0]
    assert "pred_saving_filter" in header and "pred_saving_offload" in header
    assert "Step check" in capsys.readouterr().out


def test_nocache_filter_config_matches_filter_config():
    import yaml
    root = Path(__file__).resolve().parents[1]
    filt = yaml.safe_load((root / "configs" / "filter.yaml").read_text())
    nocache = yaml.safe_load((root / "configs" / "nocache-filter.yaml").read_text())
    assert nocache["prompt_cache"] is False and nocache["params"] == filt["params"]
    assert yaml.safe_load((root / "configs" / "nocache-none.yaml").read_text())["prompt_cache"] is False


def test_runner_turns_cache_markers_off():
    pytest.importorskip("minisweagent")
    from eval.run import mini_swebench_config
    assert "set_cache_control" not in mini_swebench_config({}, "claude-haiku-5-5")["model"]
    assert mini_swebench_config({}, "claude-haiku-5-5", prompt_cache=False)["model"]["set_cache_control"] is None

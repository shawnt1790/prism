"""OpenHands adapter: full OpenHands conversations with a scripted LLM in a local folder.

No Docker and no API key: OpenHands' LocalWorkspace runs the same agent loop and the same
tool executors that the agent server runs inside the container. What only the VM can check is
the container plumbing (mounting /prism, OH_EXTRA_PYTHON_PATH, the server importing this
module); see docs/openhands.md.
"""

import json
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("openhands.sdk")

from openhands.sdk.llm import Message, MessageToolCall, TextContent  # noqa: E402
from openhands.sdk.testing import TestLLM  # noqa: E402
from openhands.sdk.workspace import LocalWorkspace  # noqa: E402

import adapters.openhands as oh  # noqa: E402
from eval import metrics  # noqa: E402
from eval import run_openhands as R  # noqa: E402
from prism.events import (CompressionRecord, ModelCallEvent, RunResult, ToolResultEvent,  # noqa: E402
                          from_json_line)

MODEL = "anthropic/claude-haiku-5-5"


class UsageTestLLM(TestLLM):
    """TestLLM that also records Anthropic-style token usage, like a real call does."""

    def completion(self, *args, **kwargs):
        response = super().completion(*args, **kwargs)
        self.metrics.add_token_usage(prompt_tokens=1500, completion_tokens=20, cache_read_tokens=1000,
                                     cache_write_tokens=200, context_window=0, response_id=response.id)
        return response


def call(n: int, name: str, args: dict) -> Message:
    return Message(role="assistant", content=[TextContent(text="thinking")],
                   tool_calls=[MessageToolCall(id=f"call_{n}", name=name, arguments=json.dumps(args),
                                               origin="completion")])


def say(text: str) -> Message:
    return Message(role="assistant", content=[TextContent(text=text)])


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    subprocess.run("git init -q && git config user.email t@t && git config user.name t && "
                   "echo x > a.txt && git add . && git commit -qm init", shell=True, cwd=path, check=True)
    return path


def run(tmp_path, repo, replies, policy_cfg, config="test", step_limit=10):
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    logs = tmp_path / "logs"
    llm = UsageTestLLM.from_messages(replies, model="claude-haiku-5-5", usage_id="agent")
    summary = R.run_one(
        instance={"instance_id": "demo__demo-1", "problem_statement": "count", "base_commit": base},
        config_name=config, policy_cfg=policy_cfg, model=MODEL, repeat=1, step_limit=step_limit,
        logs_dir=logs, workspace=LocalWorkspace(working_dir=str(repo)), llm=llm, repo_path=str(repo),
        server_log_dir=str(logs / "oh_server"))
    events = [from_json_line(l) for l in (logs / f"{summary['run_id']}.jsonl").read_text().splitlines()]
    traj = logs / "oh_traj" / f"{summary['run_id']}.events.json"
    shown = []
    if traj.exists():
        for ev in json.loads(traj.read_text()):
            if ev.get("kind") == "ObservationEvent":
                shown.append("".join(c.get("text", "") for c in ev["observation"]["content"]))
    return summary, events, shown, logs


def of(events, cls):
    return [e for e in events if isinstance(e, cls)]


def test_filter_run_logs_contract_and_model_sees_filtered_output(tmp_path, repo):
    summary, events, shown, logs = run(tmp_path, repo, [
        call(1, "terminal", {"command": "seq 1 5000"}),
        call(2, "file_editor", {"command": "view", "path": str(repo / "a.txt")}),
        call(3, "terminal", {"command": f"echo hi > {repo}/new.txt"}),
        call(4, "finish", {"message": "done"}),
    ], {"policy": "filter", "params": {"threshold_tokens": 500}}, config="filter")

    assert summary["exit_status"] == "submitted"
    calls, tools, comps = of(events, ModelCallEvent), of(events, ToolResultEvent), of(events, CompressionRecord)
    assert [c.step for c in calls] == [1, 2, 3, 4]
    assert (calls[0].input_tokens, calls[0].cache_read_tokens, calls[0].cache_write_tokens) == (300, 1000, 200)
    assert [(t.step, t.call_idx, t.tool) for t in tools] == [(1, 0, "terminal"), (2, 0, "file_editor"),
                                                              (3, 0, "terminal")]
    assert tools[0].command == "seq 1 5000" and tools[0].output.splitlines()[-1] == "5000"
    assert tools[0].exit_code == 0
    assert comps[0].tokens_before > 5000 and comps[0].tokens_after < 500
    assert shown[0].startswith("[prism filter") and "\n2500\n" not in shown[0]   # what the model saw
    result = of(events, RunResult)[0]
    assert result.n_model_calls == 4 and result.total_cost_usd and result.harness == "openhands"
    preds = json.loads((logs / "preds" / "openhands-filter-r1.json").read_text())
    assert "+hi" in preds["demo__demo-1"]["model_patch"]

    row = metrics.summarize_run(logs / f"{summary['run_id']}.jsonl")
    assert row["harness"] == "openhands" and row["tool_calls"] == 3 and row["compressions"] == 3


def test_none_changes_nothing(tmp_path, repo):
    _, events, shown, _ = run(tmp_path, repo, [
        call(1, "terminal", {"command": "seq 1 3000"}),
        call(2, "finish", {"message": "done"}),
    ], {"policy": "none"}, config="none")
    assert not of(events, CompressionRecord)
    assert of(events, ToolResultEvent)[0].output.splitlines()[-1] == "3000"
    assert "\n1500\n" in shown[0]


def test_offload_file_can_be_read_back_and_counts_as_follow_up(tmp_path, repo):
    from prism.policy import REGISTRY, register

    @register("toy_offload")
    class ToyOffload:
        requires = {"shell_fs"}

        def __init__(self, path_prefix="/tmp/prism"):
            pass

        def apply(self, ev, store):
            if len(ev.output) < 1000:
                return ev.output
            return f"[saved to {store.put(ev.run_id, ev.step, ev.call_idx, ev.output)}]"

    prefix = str(tmp_path / "offload")
    run_id = "openhands-offload-demo__demo-1-r1"
    saved = f"{prefix}/{run_id}/step1_call0.txt"
    try:
        _, events, shown, logs = run(tmp_path, repo, [
            call(1, "terminal", {"command": "seq 1 5000"}),
            call(2, "file_editor", {"command": "view", "path": saved, "view_range": [4999, 5000]}),
            call(3, "finish", {"message": "done"}),
        ], {"policy": "toy_offload", "params": {"path_prefix": prefix}}, config="offload")
    finally:
        REGISTRY.pop("toy_offload", None)

    assert shown[0] == f"[saved to {saved}]"
    assert Path(saved).read_text().splitlines()[-1] == "5000"
    assert "5000" in shown[1]                                    # the agent read it back
    assert of(events, CompressionRecord)[0].offload_path == saved
    old = metrics.FOLLOW_UP_PREFIX
    metrics.FOLLOW_UP_PREFIX = prefix
    try:
        assert metrics.summarize_run(logs / f"{run_id}.jsonl")["follow_up_reads"] == 1
    finally:
        metrics.FOLLOW_UP_PREFIX = old


def test_talking_instead_of_acting_gets_openhands_continue_reply(tmp_path, repo):
    summary, events, _, _ = run(tmp_path, repo, [
        say("I think I am done."),
        call(2, "finish", {"message": "done"}),
    ], {"policy": "none"})
    assert summary["exit_status"] == "submitted" and of(events, RunResult)[0].total_steps == 2
    # no tool ran, so both calls come from the conversation's totals: tokens are complete
    calls = of(events, ModelCallEvent)
    assert sum(c.input_tokens + c.cache_read_tokens + c.cache_write_tokens for c in calls) == 2 * 1500


def test_step_limit(tmp_path, repo):
    summary, _, _, _ = run(tmp_path, repo, [call(i, "terminal", {"command": "echo a"}) for i in range(1, 6)],
                           {"policy": "none"}, step_limit=2)
    assert summary["exit_status"] == "step_limit"


def test_wrapped_tools_look_exactly_like_stock_ones(tmp_path):
    from openhands.sdk.conversation.state import ConversationState  # noqa: F401
    from openhands.sdk.tool.registry import get_tool_module_qualnames
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.terminal import TerminalTool

    assert oh.PrismTerminalTool.name == TerminalTool.name == "terminal"
    assert oh.PrismFileEditorTool.name == FileEditorTool.name == "file_editor"
    # the client tells the agent server to import this module, which re-registers the tools there
    qualnames = get_tool_module_qualnames()
    assert qualnames["terminal"] == qualnames["file_editor"] == "adapters.openhands"


def test_adapter_module_only_needs_openhands_and_prism():
    """It is imported inside the agent server, which has neither mini-SWE-agent nor PyYAML."""
    import ast
    tree = ast.parse(Path(oh.__file__).read_text())
    modules = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    modules |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert {m.split(".")[0] for m in modules} <= {"json", "threading", "pathlib", "openhands", "prism"}
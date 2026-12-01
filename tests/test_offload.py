"""Policy B (offload): full output saved, preview + path shown, nothing lost."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from prism import tokens
from prism.capabilities import CapabilityError
from prism.events import CompressionRecord, ToolResultEvent
from prism.policies.filter import FilterPolicy
from prism.policies.offload import OffloadPolicy
from prism.policy import build_policy, compress, make_compress
from prism.store import StoreError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


class MemStore:
    path_prefix = "/tmp/prism"

    def __init__(self):
        self.files = {}

    def put(self, run_id, step, call_idx, text):
        path = f"{self.path_prefix}/{run_id}/step{step}_call{call_idx}.txt"
        self.files[path] = text
        return path


class FailingStore(MemStore):
    def put(self, run_id, step, call_idx, text):
        raise StoreError("disk full")


class ListLogger:
    def __init__(self):
        self.events = []

    def log(self, event):
        self.events.append(event)


def event(output, step=4, call_idx=0, run_id="mini-offload-demo__demo-1-r1"):
    return ToolResultEvent(run_id=run_id, step=step, call_idx=call_idx, tool="bash",
                           command="python -m pytest", output=output, exit_code=1, error=None, meta={})


def long_output():
    return (FIXTURES / "pytest_log.txt").read_text(encoding="utf-8")


def test_registered_and_built_from_config():
    cfg = yaml.safe_load((ROOT / "configs" / "offload.yaml").read_text())
    policy = build_policy(cfg)
    assert isinstance(policy, OffloadPolicy) and policy.name == "offload"
    assert policy.threshold_tokens == cfg["params"]["threshold_tokens"]


def test_short_output_passes_through_without_a_file():
    store = MemStore()
    assert OffloadPolicy().apply(event("3 passed\n"), store) == "3 passed\n"
    assert store.files == {}


def test_long_output_saved_in_full_and_preview_shows_path():
    store, raw = MemStore(), long_output()
    shown = OffloadPolicy().apply(event(raw), store)
    path = "/tmp/prism/mini-offload-demo__demo-1-r1/step4_call0.txt"
    assert store.files == {path: raw}                      # nothing lost
    assert shown.startswith("[prism offload:") and path in shown.splitlines()[0]
    assert tokens.count(shown) < tokens.count(raw) / 2
    # the preview is exactly Policy A's filter, so both policies show the same lines
    assert shown.split("\n", 1)[1] == FilterPolicy(threshold_tokens=0).filter(raw)


def test_preview_settings_come_from_config():
    store, raw = MemStore(), long_output()
    small = OffloadPolicy(preview={"head_lines": 5, "tail_lines": 5}).apply(event(raw), store)
    big = OffloadPolicy(preview={"head_lines": 50, "tail_lines": 50}).apply(event(raw), store)
    assert len(small) < len(big)


def test_nothing_to_hide_means_no_file():
    # Over the threshold, but fewer lines than head + tail: the preview would be the whole output.
    text = "\n".join(f"line {i} " + "x" * 60 for i in range(60)) + "\n"
    store = MemStore()
    assert OffloadPolicy(threshold_tokens=100).apply(event(text), store) == text
    assert store.files == {}


def test_never_longer_than_the_output():
    store = MemStore()
    for n in range(1, 400, 7):          # sizes around where the note stops paying off
        text = "\n".join(f"{i} " + "y" * 30 for i in range(n * 3)) + "\n"
        shown = OffloadPolicy(threshold_tokens=0, preview={"head_lines": 5, "tail_lines": 5}).apply(
            event(text), store)
        assert len(shown) <= len(text)


def test_failed_write_keeps_the_run_going():
    shown = OffloadPolicy().apply(event(long_output()), FailingStore())
    assert "could not be saved" in shown.splitlines()[0]
    assert "/tmp/prism" not in shown                       # no path to a file that doesn't exist


def test_deterministic():
    raw = long_output()
    assert OffloadPolicy().apply(event(raw), MemStore()) == OffloadPolicy().apply(event(raw), MemStore())


def test_each_call_gets_its_own_file():
    store, raw = MemStore(), long_output()
    policy = OffloadPolicy()
    policy.apply(event(raw, step=4, call_idx=0), store)
    policy.apply(event(raw, step=4, call_idx=1), store)
    policy.apply(event(raw, step=5, call_idx=0), store)
    assert len(store.files) == 3


def test_compression_record_has_offload_path():
    logger, raw = ListLogger(), long_output()
    compress(OffloadPolicy(), event(raw), MemStore(), logger)
    rec = logger.events[0]
    assert isinstance(rec, CompressionRecord) and rec.policy == "offload"
    assert rec.offload_path == "/tmp/prism/mini-offload-demo__demo-1-r1/step4_call0.txt"
    assert rec.tokens_after < rec.tokens_before

    logger = ListLogger()
    compress(OffloadPolicy(), event(raw), FailingStore(), logger)
    assert logger.events[0].offload_path is None


def test_needs_shell_fs():
    with pytest.raises(CapabilityError):
        make_compress({"policy": "offload"}, run_id="r", logger=ListLogger(), provides=set())


def _bash_works() -> bool:
    if not shutil.which("bash"):
        return False
    try:
        return subprocess.run(["bash", "-c", "echo ok"], capture_output=True, text=True,
                              timeout=10).stdout.strip() == "ok"
    except Exception:
        return False


@pytest.mark.skipif(not _bash_works(), reason="needs a working bash")
def test_offload_inside_prism_agent(tmp_path):
    """Policy B end to end in mini-SWE-agent: scripted model, local shell, the runner's real
    store. The agent's second command reads the saved file back and counts as a follow-up."""
    pytest.importorskip("minisweagent")
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel

    from adapters.mini_swe_agent import PrismAgent
    from eval import metrics, run
    from prism.events import from_json_line
    from prism.log import JsonlLogger

    prefix = f"{tmp_path.as_posix()}/offload"
    usage = {"prompt_tokens": 1500, "completion_tokens": 20,
             "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200}

    def reply(command):
        return {"role": "assistant", "content": command,
                "extra": {"actions": [{"command": command}], "response": {"usage": usage}}}

    cfg = yaml.safe_load((ROOT / "configs" / "offload.yaml").read_text())
    cfg["params"]["path_prefix"] = prefix
    run_id = "mini-offload-demo__demo-1-r1"
    saved = f"{prefix}/{run_id}/step1_call0.txt"
    log_path = tmp_path / f"{run_id}.jsonl"
    env = LocalEnvironment()
    with JsonlLogger(log_path) as logger:
        agent = PrismAgent(DeterministicModel(outputs=[
                               reply("seq 1 5000"),
                               reply(f"sed -n '2500,2501p' {saved}"),
                               reply("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")]),
                           env, run_id=run_id, prism_logger=logger,
                           compress=run.get_compress(cfg, run_id, logger, env),
                           model_name="claude-haiku-5-5", system_template="test",
                           instance_template="Task: {{task}}", step_limit=10, cost_limit=0)
        agent.run("count to 5000")

    events = [from_json_line(line) for line in log_path.read_text().splitlines()]
    tools = [e for e in events if isinstance(e, ToolResultEvent)]
    rec = next(e for e in events if isinstance(e, CompressionRecord))
    assert rec.offload_path == saved and rec.tokens_after < rec.tokens_before
    assert tools[1].output.split() == ["2500", "2501"]     # read back from the file
    old = metrics.FOLLOW_UP_PREFIX
    metrics.FOLLOW_UP_PREFIX = prefix
    try:
        assert metrics.summarize_run(log_path)["follow_up_reads"] == 1
    finally:
        metrics.FOLLOW_UP_PREFIX = old

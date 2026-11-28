"""ShellStore: offloaded outputs land intact where the agent's commands can read them.

Uses a local bash shell instead of Docker, so no container or API key is needed.
"""

import subprocess

import pytest

from prism.events import CompressionRecord, ToolResultEvent, from_json_line
from prism.log import JsonlLogger
from prism.policy import make_compress
from prism.store import CHUNK_CHARS, ShellStore, StoreError


def local_run(command: str) -> tuple[int, str]:
    r = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture
def store(tmp_path):
    return ShellStore(local_run, str(tmp_path / "prism"))


def read(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def test_put_writes_file_and_returns_path(store, tmp_path):
    path = store.put("mini-offload-demo__demo-1-r1", 4, 0, "line 1\nline 2\n")
    assert path == f"{tmp_path}/prism/mini-offload-demo__demo-1-r1/step4_call0.txt"
    assert path.startswith(store.path_prefix)       # so metrics counts reads of it
    assert read(path) == "line 1\nline 2\n"


@pytest.mark.parametrize("text", [
    "",
    "no trailing newline",
    "quotes ' \" `backticks` $HOME $(whoami) \\n literal; rm -rf nothing &",
    "unicode: café ✓ 日本語\n",
    "\n".join(f"{i} " + "x" * 80 for i in range(20_000)),   # ~1.7 MB, many chunks
])
def test_content_round_trips_exactly(store, text):
    path = store.put("run", 1, 0, text)
    assert read(path) == text


def test_large_output_is_split_into_short_commands(tmp_path):
    seen = []

    def spy(command):
        seen.append(command)
        return local_run(command)

    store = ShellStore(spy, str(tmp_path / "p"))
    store.put("run", 1, 0, "y" * 500_000)
    assert max(len(c) for c in seen) < 128 * 1024      # Linux per-argument limit
    assert sum("base64 -d" in c for c in seen) > 500_000 * 4 // 3 // CHUNK_CHARS


def test_each_call_gets_its_own_file(store):
    a = store.put("run", 3, 0, "first")
    b = store.put("run", 3, 1, "second")
    c = store.put("run", 4, 0, "third")
    assert len({a, b, c}) == 3
    assert [read(p) for p in (a, b, c)] == ["first", "second", "third"]
    assert store.n_puts == 3


def test_run_id_is_made_path_safe(store):
    path = store.put("weird id/with spaces;$(x)", 1, 0, "ok")
    assert "/weird_id_with_spaces___x_/" in path
    assert read(path) == "ok"


def test_failed_write_raises(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("a file where the folder should be")
    store = ShellStore(local_run, str(blocker))
    with pytest.raises(StoreError):
        store.put("run", 1, 0, "text")


def test_store_works_through_make_compress(tmp_path):
    """A toy offload policy wired through prism.policy: the CompressionRecord gets the path."""
    from prism.policy import REGISTRY, register

    @register("toy_offload")
    class ToyOffload:
        requires = {"shell_fs"}

        def apply(self, ev, store):
            path = store.put(ev.run_id, ev.step, ev.call_idx, ev.output)
            return f"[full output saved to {path}]"

    try:
        store = ShellStore(local_run, str(tmp_path / "prism"))
        ev = ToolResultEvent(run_id="r", step=2, call_idx=0, tool="bash", command="seq 1 3000",
                             output="\n".join(map(str, range(1, 3001))) + "\n",
                             exit_code=0, error=None, meta={})
        with JsonlLogger(tmp_path / "log.jsonl") as logger:
            fn = make_compress({"policy": "toy_offload"}, run_id="r", logger=logger,
                               provides={"shell_fs"}, store=store)
            shown = fn(ev)
        path = shown.split("saved to ")[1].rstrip("]")
        assert read(path) == ev.output
        record = from_json_line((tmp_path / "log.jsonl").read_text().splitlines()[0])
        assert isinstance(record, CompressionRecord) and record.offload_path == path
    finally:
        REGISTRY.pop("toy_offload", None)


def test_mini_agent_offloads_and_reads_back(tmp_path):
    """End to end in mini-SWE-agent: big output is offloaded, the model sees the path,
    then `cat`s the file, which metrics counts as a follow-up read."""
    pytest.importorskip("minisweagent")
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel

    from adapters.mini_swe_agent import PrismAgent, make_store
    from eval import metrics
    from prism.events import RunResult, RunStart
    from prism.policy import REGISTRY, register

    @register("toy_offload")
    class ToyOffload:
        requires = {"shell_fs"}

        def apply(self, ev, store):
            if len(ev.output) < 1000:
                return ev.output
            return f"[full output saved to {store.put(ev.run_id, ev.step, ev.call_idx, ev.output)}]"

    usage = {"prompt_tokens": 100, "completion_tokens": 10}
    prefix = str(tmp_path / "prism")
    env = LocalEnvironment()
    store = make_store(env, prefix)
    follow_up = f"tail -1 {store.path_for('run-x', 1, 0)}"

    def reply(cmd):
        return {"role": "assistant", "content": cmd,
                "extra": {"actions": [{"command": cmd}], "response": {"usage": usage}}}

    model = DeterministicModel(outputs=[reply("seq 1 5000"), reply(follow_up),
                                        reply("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")])
    log = tmp_path / "run-x.jsonl"
    try:
        with JsonlLogger(log) as logger:
            logger.log(RunStart(run_id="run-x", task_id="t", harness="mini", config="toy",
                                model="claude-haiku-5-5", repeat=1, harness_version="test",
                                prism_commit="test"))
            fn = make_compress({"policy": "toy_offload"}, run_id="run-x", logger=logger,
                               provides={"shell_fs"}, store=store)
            agent = PrismAgent(model, env, run_id="run-x", prism_logger=logger, compress=fn,
                               model_name="claude-haiku-5-5", system_template="t",
                               instance_template="{{task}}", step_limit=10, cost_limit=0)
            agent.run("count")
            logger.log(RunResult(run_id="run-x", task_id="t", harness="mini", config="toy",
                                 model="claude-haiku-5-5", repeat=1, solved=None,
                                 exit_status="submitted", total_steps=agent.n_calls,
                                 n_model_calls=agent.prism_n_model_calls, total_cost_usd=None,
                                 wall_clock_s=0.0))
    finally:
        REGISTRY.pop("toy_offload", None)

    observations = [str(m.get("content")) for m in agent.messages if m.get("role") == "user"][1:]
    assert "full output saved to" in observations[0] and "\n4999\n" not in observations[0]
    assert "5000" in observations[1]                    # the model read the file back

    tools = [e for e in map(from_json_line, log.read_text().splitlines())
             if isinstance(e, ToolResultEvent)]
    assert tools[0].output.endswith("5000\n")           # log keeps the raw output
    old = metrics.FOLLOW_UP_PREFIX
    metrics.FOLLOW_UP_PREFIX = prefix
    try:
        row = metrics.summarize_run(log)
    finally:
        metrics.FOLLOW_UP_PREFIX = old
    assert row["follow_up_reads"] == 1 and row["compressions"] == 2
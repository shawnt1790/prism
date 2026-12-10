"""prism.commands: the before_execute hook (RTK prototype)."""

import pytest

from prism.commands import identity, make_rewriter, split_sequence

RTK = make_rewriter({"prefix": "rtk", "commands": ["git", "ls", "grep"]})


@pytest.mark.parametrize("command, expected", [
    ("git status", "rtk git status"),
    ("cd /testbed && git diff", "cd /testbed && rtk git diff"),
    ("cd /testbed && grep -rn foo src | head -20", "cd /testbed && rtk grep -rn foo src | head -20"),
    ("cat f | grep x", "cat f | grep x"),                       # after a pipe: unchanged
    ("ls; git log -3 || true", "rtk ls; rtk git log -3 || true"),
    ("echo 'a && git push'", "echo 'a && git push'"),           # inside quotes: unchanged
    ('python -c "import x; ls"', 'python -c "import x; ls"'),
    ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A",
     "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && rtk git add -A"),
    ("  git status", "  rtk git status"),
    ("python reproduce.py", "python reproduce.py"),
])
def test_rewrite(command, expected):
    assert RTK(command) == expected


def test_split_keeps_every_character():
    cmd = r"cd /x && git diff | head; ls || echo 'a;b' \; done"
    assert "".join(sep + seg for sep, seg in split_sequence(cmd)) == cmd
    assert len(split_sequence(cmd)) == 4          # the quoted and escaped ';' don't split


def test_not_configured_is_identity():
    assert make_rewriter(None) is identity and make_rewriter({}) is identity


def test_hook_in_prism_agent():
    """The agent's command is rewritten before it runs; the log keeps both."""
    pytest.importorskip("minisweagent")
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel

    from adapters.mini_swe_agent import PrismAgent
    from prism.events import ToolResultEvent

    class RecordingEnv(LocalEnvironment):
        def __init__(self):
            super().__init__()
            self.ran = []

        def execute(self, action, *args, **kwargs):
            self.ran.append(action["command"])
            return {"output": "ok\n", "returncode": 0, "exception_info": ""}

    class ListLogger:
        def __init__(self):
            self.events = []

        def log(self, e):
            self.events.append(e)

    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    reply = {"role": "assistant", "content": "x",
             "extra": {"actions": [{"command": "cd /testbed && git status"}], "response": {"usage": usage}}}
    env, logger = RecordingEnv(), ListLogger()
    agent = PrismAgent(DeterministicModel(outputs=[reply]), env, run_id="r", prism_logger=logger,
                       before_execute=RTK, model_name="claude-haiku-5-5", system_template="test",
                       instance_template="Task: {{task}}", step_limit=1, cost_limit=0)
    try:
        agent.run("task")
    except Exception:
        pass
    assert env.ran == ["cd /testbed && rtk git status"]
    ev = next(e for e in logger.events if isinstance(e, ToolResultEvent))
    assert ev.command == "cd /testbed && rtk git status"
    assert ev.meta == {"original_command": "cd /testbed && git status"}

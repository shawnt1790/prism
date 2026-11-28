"""Adapter for OpenHands (software-agent-sdk v1.64.1, commit cf8158b).

Second harness for RQ1. OpenHands differs from mini-SWE-agent in where things run: for
SWE-bench, the agent loop and its tools run inside an *agent server* in the task's container,
and the Python process that starts the run only receives events over HTTP. So Prism's
compress() has to run inside the container too.

Hook point: the tool executor. OpenHands builds each tool from a registry entry
(openhands.sdk.tool.registry). This module re-registers the two tools that read the
environment, `terminal` and `file_editor`, with classes whose create() returns the stock
tools (same names, schemas and prompts) with their executor wrapped:

    stock executor -> Observation (raw text)   <- log ToolResultEvent, compress()
                   -> same Observation with its text replaced by what compress() returned
    then OpenHands formats it as usual (exit code, cwd, its own 30k-char truncation).

How the code gets into the container without changing OpenHands or its image:
  * the runner mounts the Prism repo at /prism and sets OH_EXTRA_PYTHON_PATH=/prism
    (an agent-server option for custom tools);
  * the client sends `tool_module_qualnames` for registered tools, so the server imports
    this module before building the agent's tools, which re-registers them here too;
  * Prism settings travel as a tool parameter (`prism=...`) in the agent's tool specs.
Inside the container the wrapper writes ToolResultEvents, CompressionRecords and
ModelCallEvents (from OpenHands' per-call token usage, with cache reads and writes) to
/prism-logs/<run_id>.server.jsonl, a mounted folder. A remote client only sees usage totals,
so the runner adds the run's last model call (usually `finish`, after the last tool) from them.

Steps: OpenHands tags every agent action and message with the id of the model response that
produced it, and records token usage under the same id, so step N = the agent's N-th model
response, for tool and model events alike; calls that are not agent steps (the agent server's
conversation-title call) get step 0. call_idx = position within that response (parallel calls).

This module is imported both by the runner and inside the agent server, so it only imports
openhands.sdk / openhands.tools and prism (stdlib only).
"""

import json
import threading
from pathlib import Path

from openhands.sdk.event import ActionEvent, MessageEvent
from openhands.sdk.llm import TextContent
from openhands.sdk.tool import ToolExecutor
from openhands.sdk.tool.registry import register_tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.terminal import TerminalTool

from prism import pricing
from prism.events import ModelCallEvent, ToolResultEvent
from prism.log import JsonlLogger
from prism.store import DEFAULT_PREFIX, FileStore

HARNESS_NAME = "openhands"
PROVIDES = {"shell_fs"}           # terminal + file_editor can read files in the container
WRAPPED_TOOLS = ("terminal", "file_editor")
SERVER_LOG_DIR = "/prism-logs"    # where the runner mounts its logs folder inside the container


def passthrough(event: ToolResultEvent) -> str:
    return event.output


# ---------- logging inside the agent server ----------

_LOGGERS: dict[str, "_LockedLogger"] = {}
_LOGGERS_LOCK = threading.Lock()
_SEEN: dict[str, set] = {}        # run_id -> tool_call_ids already handled


class _LockedLogger:
    """One JsonlLogger per file, shared by the tools of a run (they can run in parallel)."""

    def __init__(self, path: str):
        self._logger = JsonlLogger(path)
        self._lock = threading.Lock()

    def log(self, event) -> None:
        with self._lock:
            self._logger.log(event)


def _logger_for(path: str) -> _LockedLogger:
    with _LOGGERS_LOCK:
        if path not in _LOGGERS:
            _LOGGERS[path] = _LockedLogger(path)
        return _LOGGERS[path]


def server_log_path(run_id: str, log_dir: str = SERVER_LOG_DIR) -> str:
    return f"{log_dir}/{run_id}.server.jsonl"


def _local_write(path: str, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def make_compress_for(prism: dict, logger):
    """compress() for one run, built where the tools run (inside the container)."""
    policy_cfg = prism.get("policy_cfg") or {"policy": "none"}
    if policy_cfg.get("policy", "none") == "none":
        return passthrough
    from prism.policy import make_compress
    prefix = (policy_cfg.get("params") or {}).get("path_prefix", DEFAULT_PREFIX)
    store = FileStore(_local_write, prefix)   # the server is in the container: plain file writes
    return make_compress(policy_cfg, run_id=prism["run_id"], logger=logger,
                         provides=PROVIDES, harness=HARNESS_NAME, store=store)


# ---------- steps and model calls ----------

def agent_response_ids(conversation) -> list[str]:
    """Ids of the agent's model responses, in order. Step N = the N-th one. Every agent
    action and message carries the id of the response that produced it. (Model calls that
    are not agent steps, like the agent server's conversation-title call, have no events.)"""
    ids = []
    for ev in conversation.state.events:
        rid = None
        if isinstance(ev, ActionEvent):
            rid = ev.llm_response_id
        elif isinstance(ev, MessageEvent) and ev.source == "agent":
            rid = getattr(ev, "llm_response_id", None)
        if rid and rid not in ids:
            ids.append(rid)
    return ids


def locate_call(conversation, action, seen: set) -> tuple[int, int, str]:
    """(step, call_idx, tool_call_id) for the action being executed.
    The ActionEvent is emitted before its tool runs, so it is already in the event log."""
    actions = [e for e in conversation.state.events if isinstance(e, ActionEvent)]
    match = None
    for ev in reversed(actions):
        if ev.tool_call_id not in seen and ev.action == action:
            match = ev
            break
    if match is None:
        return 0, 0, ""
    same_response = [e for e in actions if e.llm_response_id == match.llm_response_id]
    call_idx = next(i for i, e in enumerate(same_response) if e.tool_call_id == match.tool_call_id)
    order = agent_response_ids(conversation)
    step = order.index(match.llm_response_id) + 1 if match.llm_response_id in order else 0
    return step, call_idx, match.tool_call_id


def agent_metrics(conversation):
    """The agent LLM's Metrics. Inside the server (or a local run) the LLM object has the
    per-call records; a remote client only gets totals through conversation_stats."""
    try:
        metrics = conversation.agent.llm.metrics
        if metrics.token_usages:
            return metrics
    except Exception:
        pass
    try:
        return conversation.conversation_stats.get_combined_metrics()
    except Exception:
        return None


def model_call_event(run_id: str, step: int, model: str, prompt: int, completion: int,
                     cache_read: int, cache_write: int, latency_s: float) -> ModelCallEvent:
    # litellm's prompt_tokens includes cached tokens; the contract wants uncached input only.
    input_tokens = max(prompt - cache_read - cache_write, 0)
    try:
        cost = pricing.cost(model, input_tokens, cache_read, cache_write, completion)
    except KeyError:
        cost = None
    return ModelCallEvent(run_id=run_id, step=step, model=model, input_tokens=input_tokens,
                          cache_read_tokens=cache_read, cache_write_tokens=cache_write,
                          output_tokens=completion, cost_usd=cost, latency_s=round(latency_s, 3))


_LOGGED_CALLS: dict[str, int] = {}   # run_id -> token-usage records already logged


def log_new_model_calls(conversation, run_id: str, model: str, logger) -> None:
    """Logs one ModelCallEvent per token-usage record not logged yet. Called before every tool
    result, so all calls but the last (usually `finish`) are logged in the server; the runner
    adds the last from the conversation's totals."""
    metrics = agent_metrics(conversation)
    if metrics is None:
        return
    usages = list(metrics.token_usages)
    latency = {r.response_id: r.latency for r in metrics.response_latencies}
    with _LOGGERS_LOCK:
        start = _LOGGED_CALLS.get(run_id, 0)
        _LOGGED_CALLS[run_id] = len(usages)
    if start >= len(usages):
        return
    order = agent_response_ids(conversation)
    for u in usages[start:]:
        step = order.index(u.response_id) + 1 if u.response_id in order else 0
        logger.log(model_call_event(run_id, step, model, int(u.prompt_tokens or 0),
                                    int(u.completion_tokens or 0), int(u.cache_read_tokens or 0),
                                    int(u.cache_write_tokens or 0),
                                    float(latency.get(u.response_id, 0.0))))


def describe_action(tool: str, action) -> str:
    """A readable command string; it includes any file path, so follow-up reads of
    offloaded files (paths under /tmp/prism) are counted for file_editor too."""
    command = getattr(action, "command", None)
    if tool == "terminal" and isinstance(command, str):
        return command
    data = action.model_dump(mode="json", exclude={"kind"}, exclude_none=True)
    return f"{tool} " + json.dumps(data, sort_keys=True)


# ---------- the executor wrapper ----------

class PrismExecutor(ToolExecutor):
    """Runs the stock executor, logs the raw output, and shows the model compress()'s text."""

    def __init__(self, inner: ToolExecutor, tool_name: str, prism: dict):
        self.inner = inner
        self.tool_name = tool_name
        self.prism = prism
        self.run_id = prism["run_id"]
        self.model = prism.get("model", "unknown")
        self.logger = _logger_for(prism.get("log_path") or server_log_path(self.run_id))
        self.compress = make_compress_for(prism, self.logger)
        with _LOGGERS_LOCK:
            self.seen = _SEEN.setdefault(self.run_id, set())

    def __call__(self, action, conversation=None):
        observation = self.inner(action, conversation)
        if conversation is not None:
            log_new_model_calls(conversation, self.run_id, self.model, self.logger)
        step, call_idx, tool_call_id = (locate_call(conversation, action, self.seen)
                                        if conversation is not None else (0, 0, ""))
        if tool_call_id:
            self.seen.add(tool_call_id)

        raw = observation.text
        event = ToolResultEvent(
            run_id=self.run_id, step=step, call_idx=call_idx, tool=self.tool_name,
            command=describe_action(self.tool_name, action), output=raw,
            exit_code=getattr(observation, "exit_code", None),
            error="tool reported an error" if observation.is_error else None,
            meta={"tool_call_id": tool_call_id},
        )
        self.logger.log(event)

        has_images = any(not isinstance(c, TextContent) for c in observation.content)
        if has_images:
            return observation        # only text outputs are compressed
        shown = self.compress(event)
        if shown == raw:
            return observation
        return observation.model_copy(update={"content": [TextContent(text=shown)]})

    def close(self) -> None:
        self.inner.close()

    def interrupt(self) -> None:
        self.inner.interrupt()


def _wrap(tools, tool_name: str, prism: dict | None):
    if not prism:
        return tools
    return [t.set_executor(PrismExecutor(t.executor, tool_name, prism)) for t in tools]


class PrismTerminalTool(TerminalTool):
    """`terminal` exactly as OpenHands ships it, with Prism around its executor."""

    name = "terminal"

    @classmethod
    def create(cls, conv_state, prism: dict | None = None, **params):
        return _wrap(TerminalTool.create(conv_state, **params), "terminal", prism)


class PrismFileEditorTool(FileEditorTool):
    """`file_editor` exactly as OpenHands ships it, with Prism around its executor."""

    name = "file_editor"

    @classmethod
    def create(cls, conv_state, prism: dict | None = None, **params):
        return _wrap(FileEditorTool.create(conv_state, **params), "file_editor", prism)


def register() -> None:
    register_tool("terminal", PrismTerminalTool)
    register_tool("file_editor", PrismFileEditorTool)


register()   # on import: in the runner, and in the agent server via tool_module_qualnames


# ---------- tool specs for the agent ----------

def tool_specs(*, run_id: str, policy_cfg: dict, model: str, log_dir: str = SERVER_LOG_DIR):
    """OpenHands' default SWE-bench tools (terminal, file_editor, task_tracker), with Prism
    settings on the two that read the environment."""
    from openhands.sdk import Tool
    from openhands.tools.task_tracker import TaskTrackerTool

    prism = {"run_id": run_id, "policy_cfg": policy_cfg, "model": model.split("/")[-1],
             "log_path": server_log_path(run_id, log_dir)}
    return [Tool(name="terminal", params={"prism": prism}),
            Tool(name="file_editor", params={"prism": prism}),
            Tool(name=TaskTrackerTool.name)]
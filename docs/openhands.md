# OpenHands adapter (second harness)

Prism's second harness is [OpenHands](https://github.com/OpenHands/software-agent-sdk)
(software-agent-sdk v1.64.1, commit `cf8158bc25f5552c50ad131a5f0ce2dbc297789b`).
Code: `adapters/openhands.py` (adapter) and `eval/run_openhands.py` (runner, same CLI and
outputs as `eval/run.py`). Run IDs are `openhands-<config>-<task>-r<N>`, so `eval.score`
and `eval.metrics` report mini and OpenHands runs side by side.

## How it hooks in

For SWE-bench, OpenHands runs an *agent server* inside each task's container. The agent loop
and the tools run there; the runner only sends the task and receives events. So Prism has to
run inside the container too. Nothing in OpenHands or its image is changed:

1. The runner mounts this repo at `/prism` (read-only) and sets `OH_EXTRA_PYTHON_PATH=/prism`,
   the agent server's option for loading custom tools.
2. `adapters/openhands.py` re-registers the two tools that read the environment, `terminal`
   and `file_editor`. `create()` returns the stock tools (same names, schemas, prompts) with
   their executor wrapped. The OpenHands client sends `tool_module_qualnames`, so the server
   imports the adapter before it builds the agent's tools.
3. The wrapper runs the stock executor, logs the raw output as a `ToolResultEvent`, calls
   `compress()`, and returns the observation with its text replaced. OpenHands then formats it
   as usual (exit code, working directory, its own 30,000-character truncation).
4. Events are written inside the container to `/prism-logs/<run_id>.server.jsonl`, which is
   the mounted folder `logs/oh_server/`. The runner merges them into `logs/<run_id>.jsonl`.

| Contract piece | mini-SWE-agent | OpenHands |
|---|---|---|
| Where the loop runs | runner process | agent server in the task container |
| Tool output hook | `DefaultAgent.execute_actions` (subclass) | tool executor (wrapped via the tool registry) |
| Getting Prism code to the hook | import | mounted at `/prism`, loaded by the server (`OH_EXTRA_PYTHON_PATH`, `tool_module_qualnames`) |
| Model usage | returned with each message | per-call token usage (with cache reads/writes) on the server's LLM object; logged before each tool result. A remote client only sees totals, so the runner adds the last call (normally `finish`) as totals minus what was logged |
| Step | model call number | the agent's N-th model response (every action carries its response id) |
| Offload store | `ShellStore` (`docker exec`) | `FileStore` with plain file writes (the server is in the container) |
| Cost cap | Prism cap | not enforced (OpenHands' own budget uses litellm prices); 100-step limit applies |

## Setup on the VM

```bash
cd ~ && git clone https://github.com/OpenHands/software-agent-sdk.git
cd software-agent-sdk && git checkout cf8158bc25f5552c50ad131a5f0ce2dbc297789b
cd ~/prism && source .venv/bin/activate
pip install -e ~/software-agent-sdk/openhands-sdk -e ~/software-agent-sdk/openhands-tools \
            -e ~/software-agent-sdk/openhands-workspace -e ~/software-agent-sdk/openhands-agent-server
pip install uv                      # the image build uses `uv build`
pip check && docker buildx version  # both should succeed
python -m pytest -q tests
```

The SDK must be installed from the clone (editable): the image build reads its Dockerfile and
source from there.

## Running

```bash
# 1. Build the agent-server image for each task (once; several minutes each, can run overnight)
python -m eval.run_openhands --config configs/none.yaml --tasks tasks/tasks.txt --build-only --workers 2
# 2. Run
python -m eval.run_openhands --config configs/none.yaml --tasks tasks/tasks.txt --workers 3
python -m eval.score --workers 4
python -m eval.metrics
```

Images are tagged `prism-oh-agent-server:<sdk sha>-sweb.eval.x86_64.<task>-source-minimal`.

## Setup choices (vs OpenHands' own SWE-bench runner, OpenHands/benchmarks)

Same: agent-server image built on the official SWE-bench image (target `source-minimal`), repo
copied from `/testbed` to `/workspace/<repo>`, default tools (terminal, file_editor,
task_tracker), `cli_mode` system prompt, the same instruction template, the same "please
continue" reply when the agent talks instead of acting (up to 10), docutils pin for
sphinx-doc tasks, patch = `git diff <base_commit> HEAD` after committing.

Different, on purpose:
- No LLM-summarizing condenser. It is context compression itself, and mini-SWE-agent has none.
- No downloaded public skills, and no preinstalled ACP agent CLIs in the image.

Behaviour to keep in mind when comparing harnesses (not configs within a harness):
- The agent server makes one extra model call per run to title the conversation. It is billed
  and logged (`step` 0), and is not an agent step.
- If a run ends with several calls after the last tool (e.g. "please continue" exchanges), those
  calls are logged as one combined call; token totals and cost stay exact.
- OpenHands truncates tool output at 30,000 characters; mini-SWE-agent at 10,000.

## Tests

`tests/test_openhands_adapter.py` runs whole OpenHands conversations with a scripted LLM in a
local folder (OpenHands' LocalWorkspace runs the same agent loop and tool executors). During
development the adapter was also run against a real agent server process with Prism loaded
through `OH_EXTRA_PYTHON_PATH` and a fake model server; the model's second request contained
the filtered output. Only the Docker parts (image build, mounts) are first exercised on the VM.

## RQ1 effort log

| Item | mini-SWE-agent | OpenHands |
|---|---|---|
| Adapter code lines (excl. comments/docstrings) | 104 | 185 |
| Runner code lines (excl. comments/docstrings/prompt text) | 195 (`eval/run.py`) | 247 (`eval/run_openhands.py`, reuses run.py helpers) |
| Hook points | 2 public methods | tool registry + executor; LLM usage from the server's LLM object |
| Harness or image modified | no | no (repo mounted into the container) |
| Hard parts | | agent runs in the container; per-call usage not visible to the client; title call; step ids |
| Time to first working run on a real task | | (fill in) |
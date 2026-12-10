"""Run config x tasks x repeats on OpenHands (the second harness). Same CLI and outputs as eval/run.py.

Usage (repo root, Docker running, OpenHands installed; see docs/openhands.md):
    python -m eval.run_openhands --config configs/none.yaml --tasks tasks/tasks.txt --build-only
    python -m eval.run_openhands --config configs/none.yaml --tasks tasks/tasks.txt --workers 3

For each run it writes:
    logs/<run_id>.jsonl                        Prism events (harness = "openhands"), same contract
    logs/oh_server/<run_id>.server.jsonl       tool + compression events written inside the container
    logs/oh_traj/<run_id>.events.json          OpenHands' own event history, for debugging
    logs/preds/openhands-<config>-r<N>.json    patches for eval/score.py
    logs/<run_id>.error.txt                    only if the run crashed

Setup follows OpenHands' own SWE-bench runner (OpenHands/benchmarks, benchmarks/swebench):
agent-server image built on the official SWE-bench image (target source-minimal), the repo
copied from /testbed to /workspace/<repo>, the default tools (terminal, file_editor,
task_tracker), cli_mode system prompt, the same instruction template and "please continue"
replies when the agent talks instead of acting. Two deliberate differences: no LLM
summarizing condenser (it is itself context compression, and mini-SWE-agent has none), and
no downloaded public skills.
"""

import argparse
import json
import os
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.run import (COST_LIMIT, ERROR, ROOT, STEP_LIMIT, SUBMITTED, _update_preds, ensure_image,  # noqa: F401
                      image_name, litellm_model_name, load_configs, preds_path, prism_commit,
                      read_tasks, say)

AGENT_IMAGE = "prism-oh-agent-server"
BUILD_TARGET = "source-minimal"
WRAPPED_REPOS = {"sphinx-doc"}    # OpenHands pins docutils<0.21 + roman for these (Dockerfile.swebench-deps)
MAX_FAKE_REPLIES = 10

# OpenHands/benchmarks benchmarks/swebench/prompts/default.j2 (MIT License, (c) 2025 All Hands AI)
INSTRUCTION = """I have access to a python code repository in the directory {repo_path} . You can explore and modify files using the available tools. Consider the following issue description:

<issue_description>
{problem_statement}
</issue_description>

Can you help me implement the necessary changes to the repository so that the requirements specified in the <issue_description> are met?
I've already taken care of all changes to any of the test files described in the <issue_description>. This means you DON'T have to modify the testing logic or any of the tests in any way!
Also the development Python environment is already set up for you (i.e., all dependencies already installed), so you don't need to install other packages.
Your task is to make the minimal changes to non-test files in the {repo_path} directory to ensure the <issue_description> is satisfied.

Follow these phases to resolve the issue:

Phase 1. READING: read the problem and reword it in clearer terms
   1.1 If there are code or config snippets. Express in words any best practices or conventions in them.
   1.2 Hightlight message errors, method names, variables, file names, stack traces, and technical details.
   1.3 Explain the problem in clear terms.
   1.4 Enumerate the steps to reproduce the problem.
   1.5 Hightlight any best practices to take into account when testing and fixing the issue

Phase 2. RUNNING: install and run the tests on the repository
   2.1 Activate the environment by running
       source /opt/miniconda3/etc/profile.d/conda.sh ; conda activate testbed
   2.2 Follow the readme
   2.3 Install the environment and anything needed
   2.4 Iterate and figure out how to run the tests

Phase 3. EXPLORATION: find the files that are related to the problem and possible solutions
   3.1 Use `grep` to search for relevant methods, classes, keywords and error messages.
   3.2 Identify all files related to the problem statement.
   3.3 Propose the methods and files to fix the issue and explain why.
   3.4 From the possible file locations, select the most likely location to fix the issue.

Phase 4. TEST CREATION: before implementing any fix, create a script to reproduce and verify the issue.
   4.1 Look at existing test files in the repository to understand the test format/structure.
   4.2 Create a minimal reproduction script that reproduces the located issue.
   4.3 Run the reproduction script to confirm you are reproducing the issue.
   4.4 Adjust the reproduction script as necessary.

Phase 5. FIX ANALYSIS: state clearly the problem and how to fix it
   5.1 State clearly what the problem is.
   5.2 State clearly where the problem is located.
   5.3 State clearly how the test reproduces the issue.
   5.4 State clearly the best practices to take into account in the fix.
   5.5 State clearly how to fix the problem.

Phase 6. FIX IMPLEMENTATION: Edit the source code to implement your chosen solution.
   6.1 Make minimal, focused changes to fix the issue.

Phase 7. VERIFICATION: Test your implementation thoroughly.
   7.1 Run your reproduction script to verify the fix works.
   7.2 Add edge cases to your test script to ensure comprehensive coverage.
   7.3 Run existing tests related to the modified code to ensure you haven't broken anything.

8. FINAL REVIEW: Carefully re-read the problem description and compare your changes with the base commit {base_commit}.
   8.1 Ensure you've fully addressed all requirements.
   8.2 Run any tests in the repository related to:
     8.2.1 The issue you are fixing
     8.2.2 The files you modified
     8.2.3 The functions you changed
   8.3 If any tests fail, revise your implementation until all tests pass

Be thorough in your exploration, testing, and reasoning. It's fine if your thinking process is lengthy - quality and completeness are more important than brevity."""

FAKE_REPLY = ("Please continue working on the task on whatever approach you think is suitable.\n"
              "When you think you have solved the question, please use the finish tool and "
              "include your final answer in the message parameter of the finish tool.\n"
              "IMPORTANT: YOU SHOULD NEVER ASK FOR HUMAN HELP.\n")
GIVE_UP = 'If you want to give up, use the "finish" tool to finish the interaction.\n'


# ---------- images ----------

def agent_image(instance: dict) -> str:
    """Builds (once) the OpenHands agent server on top of the task's SWE-bench image."""
    from openhands.agent_server.docker.build import BuildOptions, build

    base = image_name(instance)
    custom_tag = base.split("/")[-1].split(":")[0]          # sweb.eval.x86_64.<repo>_1776_<id>
    opts = BuildOptions(base_image=base, custom_tags=custom_tag, image=AGENT_IMAGE,
                        target=BUILD_TARGET, push=False, install_acp_providers="")
    tag = opts.all_tags[0]
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0:
        return tag
    ensure_image(instance)
    say(f"     building OpenHands agent server on {custom_tag} (first time only, several minutes)...")
    tags = build(opts)
    tag = tags[0] if tag not in tags else tag
    if instance["instance_id"].split("__")[0] in WRAPPED_REPOS:
        _wrap_docutils(tag)
    return tag


def _wrap_docutils(tag: str) -> None:
    dockerfile = (f"FROM {tag}\nUSER root\nSHELL [\"/bin/bash\", \"-c\"]\n"
                  "RUN conda run -n testbed pip install --no-deps --force-reinstall 'docutils<0.21' 'roman' "
                  "|| (source /opt/miniconda3/bin/activate testbed && pip install --no-deps --force-reinstall "
                  "'docutils<0.21' 'roman')\n"
                  "RUN pip install --no-deps --force-reinstall 'docutils<0.21' 'roman'\nUSER openhands\n")
    subprocess.run(["docker", "build", "-t", tag, "-"], input=dockerfile, text=True, check=True,
                   capture_output=True)


# ---------- one run ----------

def run_conversation(conversation) -> None:
    """conversation.run(), answering with OpenHands' "please continue" reply when the agent
    stops by talking instead of calling the finish tool (as OpenHands' SWE-bench runner does)."""
    from openhands.sdk.conversation.state import ConversationExecutionStatus
    from openhands.sdk.event import ActionEvent, MessageEvent
    from openhands.sdk.tool.builtins.finish import FinishAction

    for n in range(MAX_FAKE_REPLIES + 1):
        conversation.run()
        if conversation.state.execution_status != ConversationExecutionStatus.FINISHED:
            return
        last = None
        for ev in reversed(list(conversation.state.events)):
            if isinstance(ev, ActionEvent) or (isinstance(ev, MessageEvent) and ev.source == "agent"):
                last = ev
                break
        if isinstance(last, ActionEvent) and isinstance(last.action, FinishAction):
            return
        if not isinstance(last, MessageEvent) or n == MAX_FAKE_REPLIES:
            return
        conversation.send_message(FAKE_REPLY + (GIVE_UP if n >= 1 else ""))


def exit_status_for(conversation, finished_with_finish: bool, n_steps: int, step_limit: int) -> str:
    from openhands.sdk.conversation.state import ConversationExecutionStatus
    status = conversation.state.execution_status
    if status == ConversationExecutionStatus.FINISHED and finished_with_finish:
        return SUBMITTED
    if n_steps >= step_limit:
        return STEP_LIMIT
    if status == ConversationExecutionStatus.FINISHED:
        return SUBMITTED          # stopped talking after the last "please continue"; patch is scored
    return ERROR


def _finished_with_finish(conversation) -> bool:
    from openhands.sdk.event import ActionEvent
    from openhands.sdk.tool.builtins.finish import FinishAction
    for ev in reversed(list(conversation.state.events)):
        if isinstance(ev, ActionEvent):
            return isinstance(ev.action, FinishAction)
    return False


def _sh(workspace, command: str, check: bool = True):
    r = workspace.execute_command(command, timeout=600)
    if check and r.exit_code != 0:
        raise RuntimeError(f"{command!r} failed ({r.exit_code}): {(r.stderr or r.stdout)[-500:]}")
    return r


def run_one(*, instance: dict, config_name: str, policy_cfg: dict, model: str, repeat: int,
            step_limit: int, logs_dir: Path, workspace=None, llm=None, repo_path: str | None = None,
            server_log_dir: str | None = None) -> dict:
    """Run one task once. `workspace`, `llm`, `repo_path`, `server_log_dir` can be injected
    (tests use a local folder and a scripted LLM); otherwise a Docker agent server is started."""
    import openhands.sdk as oh_sdk
    from openhands.sdk import LLM, Agent, Conversation
    from pydantic import SecretStr

    import adapters.openhands as oh
    from prism.events import ModelCallEvent, RunResult, RunStart, from_json_line
    from prism.log import JsonlLogger

    task_id = instance["instance_id"]
    run_id = f"{oh.HARNESS_NAME}-{config_name}-{task_id}-r{repeat}"
    model_label = model.split("/")[-1]
    server_dir = logs_dir / "oh_server"
    server_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(server_dir, 0o777)       # the agent server runs as uid 10001 inside the container
    host_server_log = server_dir / f"{run_id}.server.jsonl"
    host_server_log.unlink(missing_ok=True)

    start = time.time()
    exit_status, raw_exit, patch, n_steps, totals = ERROR, "error", "", 0, None
    conversation, own_workspace = None, workspace is None
    try:
        if workspace is None:
            from openhands.workspace import DockerWorkspace
            os.environ["OH_EXTRA_PYTHON_PATH"] = "/prism"
            workspace = DockerWorkspace(
                server_image=agent_image(instance), working_dir="/workspace",
                volumes=[f"{ROOT}:/prism:ro", f"{server_dir.resolve()}:{oh.SERVER_LOG_DIR}"],
                forward_env=["OH_EXTRA_PYTHON_PATH"])
            repo_path = f"/workspace/{instance['repo'].split('/')[-1]}"
            _sh(workspace, f"mkdir -p {repo_path} ; cp -r /testbed/. {repo_path}")
            _sh(workspace, f"cd {repo_path} ; git reset --hard")
        if llm is None:
            llm = LLM(model=litellm_model_name(model), usage_id="agent",
                      api_key=SecretStr(os.environ["ANTHROPIC_API_KEY"]))
        agent = Agent(llm=llm, system_prompt_kwargs={"cli_mode": True}, condenser=None,
                      tools=oh.tool_specs(run_id=run_id, policy_cfg=policy_cfg, model=model,
                                          log_dir=server_log_dir or oh.SERVER_LOG_DIR))
        conversation = Conversation(agent=agent, workspace=workspace,
                                    max_iteration_per_run=step_limit, delete_on_close=True)
        conversation.send_message(INSTRUCTION.format(repo_path=repo_path,
                                                     problem_statement=instance["problem_statement"],
                                                     base_commit=instance.get("base_commit", "HEAD")))
        run_conversation(conversation)

        _sh(workspace, f"cd {repo_path} ; git add -A", check=False)
        _sh(workspace, f"cd {repo_path} && git -c user.email=eval@prism -c user.name=prism "
                       f"commit --no-verify -q -m patch", check=False)
        base = instance.get("base_commit") or "HEAD~1"
        patch = _sh(workspace, f"cd {repo_path} ; git --no-pager diff --no-color {base} HEAD").stdout

        n_steps = len(oh.agent_response_ids(conversation))
        metrics = oh.agent_metrics(conversation)
        totals = getattr(metrics, "accumulated_token_usage", None)
        finished = _finished_with_finish(conversation)
        raw_exit = conversation.state.execution_status.value + ("+finish" if finished else "")
        exit_status = exit_status_for(conversation, finished, n_steps, step_limit)

        traj = logs_dir / "oh_traj" / f"{run_id}.events.json"
        traj.parent.mkdir(parents=True, exist_ok=True)
        traj.write_text(json.dumps([e.model_dump(mode="json") for e in conversation.state.events]))
    except Exception as e:
        raw_exit = type(e).__name__
        (logs_dir / f"{run_id}.error.txt").write_text(traceback.format_exc())
        say(f"  ERROR in {run_id}: {e}")
    finally:
        if conversation is not None:
            try:
                conversation.close()
            except Exception:
                pass
        if own_workspace and workspace is not None:
            try:
                workspace.cleanup()     # stops the container
            except Exception:
                pass

    # Events written in the container: tool results, compressions, and every model call made
    # before the last tool ran. The rest (normally the final `finish` call) = totals - logged.
    server_events = []
    local_log = Path(server_log_dir) / f"{run_id}.server.jsonl" if server_log_dir else host_server_log
    if local_log.exists():
        server_events = [from_json_line(l) for l in local_log.read_text().splitlines() if l.strip()]
    calls = [e for e in server_events if isinstance(e, ModelCallEvent)]
    if totals is not None:
        logged_prompt = sum(c.input_tokens + c.cache_read_tokens + c.cache_write_tokens for c in calls)
        rest = dict(prompt=int(totals.prompt_tokens or 0) - logged_prompt,
                    completion=int(totals.completion_tokens or 0) - sum(c.output_tokens for c in calls),
                    cache_read=int(totals.cache_read_tokens or 0) - sum(c.cache_read_tokens for c in calls),
                    cache_write=int(totals.cache_write_tokens or 0) - sum(c.cache_write_tokens for c in calls))
        if rest["prompt"] > 0 or rest["completion"] > 0:
            last = oh.model_call_event(run_id, n_steps, model_label, latency_s=0.0, **rest)
            server_events.append(last)
            calls.append(last)
    costs = [c.cost_usd for c in calls]
    total_cost = round(sum(costs), 6) if calls and None not in costs else (0.0 if not calls else None)
    n_calls = len(calls)

    rank = {"ModelCallEvent": 0, "ToolResultEvent": 1, "CompressionRecord": 2}
    body = sorted(server_events, key=lambda e: (getattr(e, "step", 0), rank.get(type(e).__name__, 3)))
    log_path = logs_dir / f"{run_id}.jsonl"
    log_path.unlink(missing_ok=True)
    with JsonlLogger(log_path) as logger:
        logger.log(RunStart(run_id=run_id, task_id=task_id, harness=oh.HARNESS_NAME, config=config_name,
                            model=model_label, repeat=repeat,
                            harness_version=getattr(oh_sdk, "__version__", "unknown"),
                            prism_commit=prism_commit()))
        for ev in body:
            logger.log(ev)
        logger.log(RunResult(run_id=run_id, task_id=task_id, harness=oh.HARNESS_NAME, config=config_name,
                             model=model_label, repeat=repeat, solved=None, exit_status=exit_status,
                             total_steps=n_steps, n_model_calls=n_calls, total_cost_usd=total_cost,
                             wall_clock_s=round(time.time() - start, 1)))

    _update_preds(preds_path(logs_dir, oh.HARNESS_NAME, config_name, repeat), task_id,
                  f"prism-{oh.HARNESS_NAME}-{config_name}", patch)
    return {"run_id": run_id, "exit_status": exit_status, "steps": n_steps, "cost_usd": total_cost,
            "wall_clock_s": round(time.time() - start, 1), "raw_exit": raw_exit}


# ---------- CLI ----------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="e.g. configs/none.yaml")
    p.add_argument("--tasks", default="tasks/tasks.txt")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--model", help="override base.yaml's model")
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--build-only", action="store_true", help="only build the agent-server images")
    args = p.parse_args(argv)

    import minisweagent  # noqa: F401  (loads ANTHROPIC_API_KEY from mini-swe-agent's .env, set via mini-extra)

    import adapters.openhands as oh

    base, policy_cfg, config_name = load_configs(args.config)
    if not policy_cfg.get("prompt_cache", True):
        raise SystemExit("prompt_cache: false is only supported on mini-SWE-agent (eval/run.py).")
    if policy_cfg.get("command_rewrite"):
        raise SystemExit("command_rewrite (RTK) is only supported on mini-SWE-agent (eval/run.py).")
    model = litellm_model_name(args.model or base["model"])
    step_limit = int(base.get("step_limit", 100))
    task_ids = read_tasks(args.tasks)
    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    dataset = base.get("dataset", "princeton-nlp/SWE-bench_Verified")
    print(f"Loading {dataset} ({base.get('split', 'test')})...")
    instances = {row["instance_id"]: row for row in load_dataset(dataset, split=base.get("split", "test"))}
    missing = [t for t in task_ids if t not in instances]
    if missing:
        raise SystemExit(f"Not in {dataset}: {missing}")

    if args.build_only:
        def build_one(task_id):
            say(f"build {task_id}")
            tag = agent_image(instances[task_id])
            say(f"      {task_id} -> {tag}")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            list(pool.map(build_one, task_ids))
        print(f"Done: {len(task_ids)} images ready.")
        return

    print(f"harness={oh.HARNESS_NAME} config={config_name} model={model} tasks={len(task_ids)} "
          f"repeats={args.repeats} workers={args.workers}")
    todo = []
    for task_id in task_ids:
        for repeat in range(1, args.repeats + 1):
            run_id = f"{oh.HARNESS_NAME}-{config_name}-{task_id}-r{repeat}"
            if (logs_dir / f"{run_id}.jsonl").exists() and not args.overwrite:
                say(f"skip {run_id} (log exists; use --overwrite to redo)")
                continue
            todo.append((task_id, repeat, run_id))

    def one(item):
        task_id, repeat, run_id = item
        say(f"run  {run_id}")
        s = run_one(instance=instances[task_id], config_name=config_name, policy_cfg=policy_cfg,
                    model=model, repeat=repeat, step_limit=step_limit, logs_dir=logs_dir)
        say(f"     {run_id} -> {s['exit_status']} ({s['raw_exit']}), {s['steps']} steps, "
            f"cost {s['cost_usd']}, {s['wall_clock_s']}s")
        return s

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        summaries = list(pool.map(one, todo))
    errors = sum(s["exit_status"] == ERROR for s in summaries)
    print(f"Done: {len(summaries)} runs ({errors} errors). Next: python -m eval.score, then python -m eval.metrics")


if __name__ == "__main__":
    main()
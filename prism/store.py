"""Storage for offloaded outputs (Policy B writes files inside the task container).

Policy B saves the full tool output to a file and shows the model a short preview plus the
file's path. The model can then `cat`/`grep`/`sed -n` that file if it needs more; any command
that mentions `path_prefix` counts as a follow-up read (eval/metrics.py).

The file has to live where the *agent's* commands run (inside the task's Docker container),
not on the machine running Prism. So ShellStore writes through a shell-command callable that
each adapter supplies (see `make_store` in adapters/mini_swe_agent.py). That keeps this file
harness-agnostic: a new harness only has to say how to run one shell command.
"""

import base64
import re
import shlex
from collections.abc import Callable
from typing import Protocol

DEFAULT_PREFIX = "/tmp/prism"
# Each write is one shell command, and Linux caps a single argument at 128 KiB
# (MAX_ARG_STRLEN). 60,000 base64 chars per command stays well under that.
CHUNK_CHARS = 60_000

# A shell-command runner: takes a bash command, returns (exit code, combined output).
RunCmd = Callable[[str], tuple[int, str]]


class Store(Protocol):
    path_prefix: str        # e.g. "/tmp/prism"; follow-up reads are commands that reference it

    def put(self, run_id: str, step: int, call_idx: int, text: str) -> str:
        """Save the full output and return the path the model is told about."""
        ...


class StoreError(RuntimeError):
    pass


def _safe(name: str) -> str:
    """Run IDs go into a path; keep them to characters that need no shell quoting."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


class ShellStore:
    """Writes each offloaded output to <path_prefix>/<run_id>/step<step>_call<idx>.txt
    by running shell commands in the agent's environment.

    The text is sent base64-encoded in chunks, so any bytes (quotes, $, newlines, binary
    junk, very long outputs) arrive unchanged and no command gets too long.
    """

    def __init__(self, run_cmd: RunCmd, path_prefix: str = DEFAULT_PREFIX):
        self.run_cmd = run_cmd
        self.path_prefix = path_prefix.rstrip("/") or "/"
        self.n_puts = 0
        self.bytes_written = 0

    def path_for(self, run_id: str, step: int, call_idx: int) -> str:
        return f"{self.path_prefix}/{_safe(run_id)}/step{step}_call{call_idx}.txt"

    def put(self, run_id: str, step: int, call_idx: int, text: str) -> str:
        path = self.path_for(run_id, step, call_idx)
        q = shlex.quote(path)
        data = text.encode("utf-8", errors="replace")
        encoded = base64.b64encode(data).decode("ascii")

        self._run(f"mkdir -p {shlex.quote(path.rsplit('/', 1)[0])} && : > {q}", path)
        for i in range(0, len(encoded), CHUNK_CHARS):
            # base64 only uses [A-Za-z0-9+/=], so single quotes are safe here.
            self._run(f"printf %s '{encoded[i:i + CHUNK_CHARS]}' | base64 -d >> {q}", path)
        # Check the size so a silently failed write is caught now, not when the model reads it.
        code, out = self.run_cmd(f"wc -c < {q}")
        lines = out.strip().splitlines()      # last line only: a login shell may print banners first
        if code != 0 or not lines or lines[-1].strip() != str(len(data)):
            raise StoreError(f"offload write to {path} incomplete: expected {len(data)} bytes, "
                             f"got {out.strip()!r} (exit {code})")

        self.n_puts += 1
        self.bytes_written += len(data)
        return path

    def _run(self, cmd: str, path: str) -> None:
        code, out = self.run_cmd(cmd)
        if code != 0:
            raise StoreError(f"offload write to {path} failed (exit {code}): {out.strip()[-300:]}")


class FileStore:
    """Same paths as ShellStore, for harnesses that can write a file into the agent's
    environment directly (e.g. SWE-agent's env.write_file, which goes through SWE-ReX
    and creates parent folders). No shell quoting or size limits to worry about."""

    def __init__(self, write_file: Callable[[str, str], None], path_prefix: str = DEFAULT_PREFIX):
        self.write_file = write_file
        self.path_prefix = path_prefix.rstrip("/") or "/"
        self.n_puts = 0
        self.bytes_written = 0

    path_for = ShellStore.path_for

    def put(self, run_id: str, step: int, call_idx: int, text: str) -> str:
        path = self.path_for(run_id, step, call_idx)
        try:
            self.write_file(path, text)
        except Exception as e:
            raise StoreError(f"offload write to {path} failed: {e}") from e
        self.n_puts += 1
        self.bytes_written += len(text.encode("utf-8", errors="replace"))
        return path
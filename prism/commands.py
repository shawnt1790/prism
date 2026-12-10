"""Command rewriting before execution: the adapter hook `before_execute(command) -> command`.

Compression policies act on a tool's output after it ran. Some tools act before: RTK
(https://github.com/rtk-ai/rtk) runs a command through its own wrapper (`rtk git status`) and
prints a condensed result. An adapter that supports this calls `before_execute` on every command
the agent issues and runs what it returns; the ToolResultEvent records the command that ran,
with the agent's original in meta["original_command"].

Replay cannot evaluate this: a different command changes everything after it. So it is a live
prototype only.

Config (any policy config, e.g. configs/rtk.yaml):
    command_rewrite:
      prefix: rtk                       # the wrapper; must be on PATH in the task container
      commands: [git, ls, grep, find]   # first words that get wrapped

Only the first word of each command in a sequence (separated by &&, ||, ;) is checked,
outside quotes. Commands after a pipe are left alone: wrapping them would change what the
pipeline filters. Everything else (cd, python, echo, the submit command) runs unchanged.
"""

from collections.abc import Callable

# Commands to wrap by default. Check the list against `rtk --help` for the installed version.
DEFAULT_COMMANDS = ("git", "ls", "grep", "find", "tree")


def identity(command: str) -> str:
    return command


def split_sequence(command: str) -> list[tuple[str, str]]:
    """'cd /x && git diff | head; ls' -> [('', 'cd /x '), ('&&', ' git diff | head'), (';', ' ls')].
    Separators inside quotes or after a backslash don't count."""
    parts, sep, buf, quote, i = [], "", [], None, 0
    while i < len(command):
        ch = command[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < len(command):
                buf.append(command[i + 1])
                i += 1
            elif ch == quote:
                quote = None
        elif ch == "\\" and i + 1 < len(command):
            buf.append(ch + command[i + 1])
            i += 1
        elif ch in "'\"":
            quote = ch
            buf.append(ch)
        elif command.startswith(("&&", "||"), i):
            parts.append((sep, "".join(buf)))
            sep, buf = command[i:i + 2], []
            i += 1
        elif ch == ";" or ch == "\n":
            parts.append((sep, "".join(buf)))
            sep, buf = ch, []
        else:
            buf.append(ch)
        i += 1
    parts.append((sep, "".join(buf)))
    return parts


def make_rewriter(cfg: dict | None) -> Callable[[str], str]:
    """`command_rewrite` config -> before_execute hook (identity when not configured)."""
    if not cfg:
        return identity
    prefix = cfg.get("prefix", "rtk")
    commands = set(cfg.get("commands") or DEFAULT_COMMANDS)

    def rewrite(command: str) -> str:
        out = []
        for sep, segment in split_sequence(command):
            stripped = segment.lstrip()
            lead = segment[:len(segment) - len(stripped)]
            first = stripped.split(None, 1)[0] if stripped else ""
            if first in commands:
                segment = f"{lead}{prefix} {stripped}"
            out.append(sep + segment)
        return "".join(out)

    return rewrite

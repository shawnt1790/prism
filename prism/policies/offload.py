"""Policy B: offload and retrieve.

Outputs over threshold_tokens are saved in full with store.put() (a file inside the task's
container, under path_prefix). The model sees a note with the file's path, then a preview made
by Policy A's filter. Nothing is lost: the agent can `cat`/`grep`/`sed -n` the file, and every
command that mentions path_prefix counts as a follow-up read (eval/metrics.py).

Shorter outputs pass through unchanged, and so do outputs where note + preview would not be
shorter than the original (nothing worth hiding, so no file and no note).

If the write fails (StoreError), the run goes on with the preview and a note saying the full
output could not be saved; the CompressionRecord then has offload_path = None, so such cases
are visible in the logs.

Deterministic: the path depends only on (run_id, step, call_idx), and the preview is Policy A's,
so the same output always gives the same text and the prompt cache stays valid.
"""

from prism import tokens
from prism.policies.filter import FilterPolicy
from prism.policy import register
from prism.store import DEFAULT_PREFIX, StoreError


@register("offload")
class OffloadPolicy:
    requires: set[str] = {"shell_fs"}     # the agent must be able to read the saved file

    def __init__(self, threshold_tokens: int = 2000, preview: dict | None = None,
                 path_prefix: str = DEFAULT_PREFIX):
        # path_prefix is used by the runner to build the store; accepted here so the config's
        # params can be passed straight through.
        self.threshold_tokens = threshold_tokens
        self.path_prefix = path_prefix
        # threshold 0: once we decide to offload, the preview is always filtered.
        self.preview = FilterPolicy(**{**(preview or {}), "threshold_tokens": 0})

    def apply(self, ev, store) -> str:
        text = ev.output
        if tokens.count(text) <= self.threshold_tokens:
            return text
        preview = self.preview.filter(text)
        n_lines = text.count("\n") + (0 if text.endswith("\n") else 1)
        # Same length as the path the store will return (store.py's naming), so we can tell
        # before writing anything whether note + preview is actually shorter than the output.
        expected_path = f"{store.path_prefix}/{ev.run_id}/step{ev.step}_call{ev.call_idx}.txt"
        if len(_note(expected_path, n_lines, len(text))) + 1 + len(preview) >= len(text):
            return text              # nothing worth hiding: no file, no note

        try:
            path = store.put(ev.run_id, ev.step, ev.call_idx, text)
        except StoreError as e:
            note = (f"[prism offload: output too long ({n_lines} lines); showing a preview. "
                    f"The full output could not be saved ({type(e).__name__}).]")
            return f"{note}\n{preview}"
        return f"{_note(path, n_lines, len(text))}\n{preview}"


def _note(path: str, n_lines: int, n_chars: int) -> str:
    # Path given once to keep the note short; it is repeated on every later model call.
    return (f"[prism offload: full output ({n_lines} lines, {n_chars} chars) saved to {path}. "
            f"The preview below leaves lines out; to see them, read that file "
            f"(e.g. grep -n or sed -n 'START,ENDp').]")

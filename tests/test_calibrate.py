"""eval.calibrate_tokens: sampling only (counting needs Anthropic credentials)."""

from eval.calibrate_tokens import sample
from prism.events import ToolResultEvent


def ev(i, command, size=500):
    return ("t", ToolResultEvent(f"r{i}", i, 0, "bash", command, "x" * size, 0, None, {}))


def test_sample_spreads_over_command_types_and_skips_tiny_outputs():
    events = [ev(i, "python -m pytest tests") for i in range(20)] + \
             [ev(100 + i, "grep -rn foo .") for i in range(3)] + [ev(200, "cat a.py", size=10)]
    picked = sample(events, 6, seed=0)
    types = [t for t, _ in picked]
    assert len(picked) == 6 and types.count("search") == 3 and "read" not in types
    assert sample(events, 6, seed=0) == picked

"""Calibrate prism.tokens.count() (chars / 4) against Anthropic's token counter.

Usage (needs Anthropic credentials: `ant auth login`, or ANTHROPIC_API_KEY; count_tokens is free):
    python -m eval.calibrate_tokens                       # 50 outputs from logs/ `none` runs
    python -m eval.calibrate_tokens --n 100 --seed 0 --model claude-haiku-5-5

Samples tool outputs from baseline runs (spread over command types: test, read, search, ...),
counts each with `messages.count_tokens` for the run model, subtracts the count of a one-word
message (the fixed per-request overhead), and compares with ceil(len / 4). Prints the ratio per
command type and overall, and the value to pass as `--token-scale` to eval/costmodel.py:
    token_scale = real tokens / chars-4 estimate   (summed over the sample)
Writes logs/token_calibration.csv, one row per sampled output.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from eval.replay import classify_command, load_baseline_events
from prism import tokens


def sample(events, n: int, seed: int):
    """Up to n non-trivial outputs, round-robin over command types so rare types are included."""
    by_type = defaultdict(list)
    for _, ev in events:
        if len(ev.output) >= 200:
            by_type[classify_command(ev.command)].append(ev)
    rng = random.Random(seed)
    for evs in by_type.values():
        rng.shuffle(evs)
    picked, types = [], sorted(by_type)
    while len(picked) < n and any(by_type[t] for t in types):
        for t in types:
            if by_type[t] and len(picked) < n:
                picked.append((t, by_type[t].pop()))
    return picked


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--out", default=None, help="default: <logs-dir>/token_calibration.csv")
    args = p.parse_args(argv)

    import anthropic

    logs_dir = Path(args.logs_dir)
    picked = sample(load_baseline_events(logs_dir), args.n, args.seed)
    if not picked:
        raise SystemExit(f"No tool outputs from `none` runs in {logs_dir}/")

    client = anthropic.Anthropic()   # credentials from ANTHROPIC_API_KEY or `ant auth login`

    def count(text: str) -> int:
        return client.messages.count_tokens(model=args.model,
                                            messages=[{"role": "user", "content": text}]).input_tokens

    try:
        overhead = count("x") - 1
        rows = []
        for i, (ctype, ev) in enumerate(picked, 1):
            real = count(ev.output) - overhead
            rows.append({"run_id": ev.run_id, "step": ev.step, "call_idx": ev.call_idx,
                         "command_type": ctype, "chars": len(ev.output),
                         "estimate": tokens.count(ev.output), "real_tokens": real,
                         "chars_per_token": round(len(ev.output) / real, 3) if real else ""})
            print(f"\r{i}/{len(picked)} counted", end="", flush=True)
        print()
    except anthropic.AuthenticationError:
        raise SystemExit("No valid Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.NotFoundError:
        raise SystemExit(f"Model {args.model!r} not found for this account.")
    except anthropic.RateLimitError:
        raise SystemExit("Rate limited after retries; try again with a smaller --n.")
    except anthropic.APIConnectionError:
        raise SystemExit("Could not reach the Anthropic API.")

    out = Path(args.out) if args.out else logs_dir / "token_calibration.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["command_type"]].append(r)
        groups["all"].append(r)
    print(f"{'type':>8}  {'outputs':>7}  {'chars/token':>11}  {'token_scale':>11}")
    for t in sorted(groups, key=lambda t: (t == "all", t)):
        rs = groups[t]
        real = sum(r["real_tokens"] for r in rs)
        print(f"{t:>8}  {len(rs):>7}  {sum(r['chars'] for r in rs) / real:>11.2f}  "
              f"{real / sum(r['estimate'] for r in rs):>11.3f}")
    print(f"Wrote {out}. Pass the 'all' token_scale to eval/costmodel.py --token-scale.")


if __name__ == "__main__":
    main()

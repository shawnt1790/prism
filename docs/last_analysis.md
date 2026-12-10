# Analysis plan (Dec 2026)

What is built, what each piece needs, and what is still to run. Everything below except the
runs works on a laptop without Docker or an API key.

## Results so far (cached runs, archive `prism-all-results.tgz`)

25 tasks × 3 repeats × {none, filter, offload} × {mini, OpenHands}. Configs as run: commit
`687defd` (threshold 500 tokens, 50 head / 50 tail lines; confirmed by replaying the logged
outputs, which reproduces every logged compression exactly).

`python -m eval.stats` (cost change and solve-rate change vs `none`, 95% bootstrap interval over tasks):

| | cost | solve rate |
|---|---|---|
| mini, filter | −6.1% [−15.5, +5.1] | 69% → 67%, −2.7 pp [−6.7, 0.0] |
| mini, offload | +4.6% [−5.4, +17.9] | 69% → 69%, 0.0 pp [−4.0, +4.0] |
| OpenHands, filter | −2.4% [−18.9, +14.9] | 73% → 72%, −1.3 pp [−4.0, 0.0] |
| OpenHands, offload | −0.2% [−20.1, +29.2] | 73% → 72%, −1.3 pp [−4.0, 0.0] |

`python -m eval.costmodel` (sums over the 25 tasks, as % of baseline cost):

| | predicted (mechanical) | measured | behavioral (measured − predicted) |
|---|---|---|---|
| mini, filter | 1.5% cheaper | 6.1% cheaper | 4.6% cheaper |
| mini, offload | 1.3% cheaper | 4.6% more expensive | 6.0% more expensive |
| OpenHands, filter | 1.6% cheaper | 2.4% cheaper | 0.9% cheaper |
| OpenHands, offload | 1.3% cheaper | 0.2% cheaper | 1.1% more expensive |

What this says:
- **No cost change is statistically clear**: every interval includes zero. The mechanical saving
  the model predicts (1.3–1.6%) is far smaller than the run-to-run noise: the same task's cost
  varies by a median of 15% (mini) / 19% (OpenHands) across its 3 `none` repeats.
- **Behavior dominates mechanics.** Measured minus predicted is larger than the prediction itself
  in three of four cases, in both directions. With 3 repeats per task this is mostly noise, so the
  honest claim is "the behavioral effect is at least as large as the mechanical one", not a sign.
- **Why the mechanical saving is small:** ~25% of tool-output tokens are removed, but tool output
  is a small share of each prompt, most re-sent tokens are cache reads at 10% of the input price,
  and output tokens are ~49% (mini) / ~38% (OpenHands) of cost, untouched by compression.
- **Offload is almost never followed up:** 63 offloads on mini led to 2 follow-up reads
  ($0.0008); 132 on OpenHands led to 6 ($0.0083). The agents treat the preview as enough.
- **Solve rate:** at most one or two tasks lost; no evidence of a quality cost, but the intervals
  can't rule out a few points.

## 1. Cost model — `eval/costmodel.py` (built)

Re-prices each `none` run as if its tool outputs had been compressed:
removed tokens leave the next model call's cache write (then uncached input), and every later
call's cache reads (then cache write, then input), never below zero; each call is re-priced with
`prism.pricing.cost()`, so the 100K tier is handled. Output: `logs/costmodel.csv`.

**Step check (done on the baseline logs).** For mini-SWE-agent, a tool output at step *k* is
followed by a model call at step *k+1* in 836/842 cases (the rest are last steps), and that call's
new tokens (input + cache write) cover the output's estimate in 835/836. No off-by-one.
OpenHands: 1739/1775, all covered. OpenHands' new tokens per step are ~5× the output estimate
(mini ~3×) because each step also carries the agent's own message, tool-call JSON and OpenHands'
observation wrapper. Removing tokens only from what the output contributed is still right; the
extra is untouched. Step 0 (OpenHands' title call) is never adjusted.

**Re-priced baseline = measured cost** in all 159 baseline runs (checked).

**Predictions for other settings** (mechanical saving only, chars/4 tokens), for comparison:

| | mini, cached | OpenHands, cached | mini, no cache | OpenHands, no cache |
|---|---|---|---|---|
| 2000 / 50 lines (old configs) | 0.8% / 0.7% | 0.6% / 0.6% | 1.4% / 1.4% | 0.9% / 0.9% |
| **500 / 50 (as run)** | **1.4% / 1.2%** | **1.5% / 1.2%** | 2.6% / – | – |
| 500 / 20 | 4.3% / 3.9% | 4.4% / 4.2% | 7.4% / 6.7% | 6.9% / 6.4% |

(filter / offload). Keeping 20 instead of 50 lines from each end would roughly triple the
mechanical saving; it is the obvious next setting if there is another round of runs.

To reproduce: put all logs in one folder and run

    python -m eval.costmodel --logs-dir <logs> --configs configs/filter.yaml configs/offload.yaml

The policy configs' file names must match the config names of the measured runs (the runs of
`configs/filter.yaml` are named `filter`). It writes `costmodel_compare.csv`: per task,
predicted saving, measured saving (mean cost of `none` − mean cost of the policy), and
`behavioral_effect` = measured − predicted.

## 2. Statistics — `eval/stats.py` (built)

Per harness and task, repeats are averaged; then `filter − none` and `offload − none` for cost
(% change) and solve rate (percentage points), with a 10,000-resample bootstrap 95% interval over
tasks. Prints slide lines like `mini filter vs none: cost -4.3% [-6.1, -2.4] solve rate ...`.
Configs compare only within their family (`nocache-filter` vs `nocache-none`).

    python -m eval.stats --logs-dir <logs>
    python -m eval.stats --logs-dir <logs> --baseline nocache-none

## 3. Metrics additions — `eval/metrics.py` (built)

- `cost_per_solved_usd` per config: total cost of all runs / tasks solved.
- `follow_up_cost_usd`: cost of the model calls that issued a follow-up read (a command
  mentioning the offload prefix). `--follow-up-prefix` if `path_prefix` was changed.
- Logs are now read as UTF-8 (they failed on Windows before).

## 4. No-cache experiment (mini only)

- **Switch (found):** mini-SWE-agent's `get_model()` adds Anthropic cache markers
  (`set_cache_control: "default_end"`) for Claude models unless the model config already has a
  `set_cache_control` key. `eval/run.py` sets it to `None` when a config has
  `prompt_cache: false`. Configs: `configs/nocache-none.yaml`, `configs/nocache-filter.yaml`
  (same params as `filter.yaml`; a test keeps them in sync). `eval/run_openhands.py` refuses them.
- **Prediction (registered):** `predictions/nocache_mini.csv`, summary in `predictions/README.md`:
  $0.017 per uncached run, filter (500 / 50) saves 2.6%. Regenerate and commit it if
  `filter.yaml` changes before the runs.
- **To run (VM):**
  1. Pilot: `python -m eval.run --config configs/nocache-none.yaml --tasks <3 tasks>`; check that
     `cache_read_tokens` is 0 in `results.csv` and cost per run is near $0.017.
  2. Full: both configs × `tasks/tasks.txt` × `--repeats 3` (150 runs, ~$2.6).
  3. Compare: `eval.stats --baseline nocache-none`, and `eval.costmodel --baseline nocache-none`.

## 5. RTK prototype (hook built, demo pending)

`prism/commands.py` adds the adapter hook `before_execute(command) -> command`; the mini adapter
calls it before every command and logs the original in `meta["original_command"]`.
`configs/rtk.yaml` wraps `git`, `ls`, `grep`, `find`, `tree` as `rtk <cmd>` (outside quotes,
not after a pipe). **To demo (VM):** install the `rtk` binary into a task container, check the
command list against `rtk --help`, then run 1–2 tasks with `configs/rtk.yaml`. Replay can't
evaluate it; the deliverable is the interface plus the demo.

## 6. Token calibration — `eval/calibrate_tokens.py` (script built, not run)

Counts ~50 baseline outputs (spread over command types) with `messages.count_tokens` for
`claude-haiku-5-5` and prints the real/estimate ratio. Needs Anthropic credentials
(`ant auth login` or `ANTHROPIC_API_KEY`; counting is free). Feed the overall ratio to
`eval/costmodel.py --token-scale` and regenerate the registered prediction.

## Open items

- **Configs actually run:** done; `687defd` on main (500 / 50), matching the logs.
- **Noise:** with 3 repeats per task the cost intervals are ±15–25 points wide. Separating a
  1–2% mechanical saving would need far more repeats; the no-cache runs make the mechanical
  part about twice as large, which helps only a little.
- **Headroom:** wrapping it as `prism/policies/headroom.py` needs the package installed; not
  started.
- **OpenHands cost model:** the step check passes, but its prompts carry much more than the tool
  output; treat its predicted-vs-measured split with more caution than mini's.
- `eval/score.py`, `eval/run.py` and `eval/run_openhands.py` still read some files without an
  explicit encoding; fine on the Linux VM, can fail on Windows.

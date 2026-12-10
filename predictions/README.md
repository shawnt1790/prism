# Registered predictions

Predictions written **before** the runs they predict, so the comparison can't be fitted afterwards.
Each file is the output of `eval/costmodel.py` on the baseline (`none`) logs; the command and the
config it used are below. If a config changes before its runs start, regenerate the file, commit
it, and note the change here.

## nocache_mini.csv — no-cache experiment (mini-SWE-agent)

Command (cached `none` logs from Grace's VM, archive `prism-all-results.tgz`):

    python -m eval.costmodel --harness mini --tasks tasks/tasks.txt --no-cache \
        --configs configs/nocache-filter.yaml --out predictions/nocache_mini.csv

- Config: `configs/nocache-filter.yaml` (same params as `configs/filter.yaml` at commit
  `687defd`: threshold 500 tokens, 50 head / 50 tail lines), every prompt token priced as
  uncached input.
- Generated on commit `9704f10` + this branch, token scale 1.0 (chars / 4, not yet calibrated),
  after the cached `filter` / `offload` runs and before any no-cache run.

| | value |
|---|---|
| baseline runs used | 75 (25 tasks × 3 repeats) |
| predicted `nocache-none` cost | $1.2784 total, $0.0170 per run |
| predicted `nocache-filter` saving (mechanical only) | $0.0336, **2.6%** |

For reference, the same model predicted 1.5% for the cached runs (mini, filter); the measured
cached difference was 6.1% cheaper, with a 95% interval of [-15.5%, +5.1%] (see
docs/last_analysis.md).

Expected cost of the full experiment (150 runs): about $2.6, plus behavioral differences.
The measured result is compared with this file by
`python -m eval.costmodel --baseline nocache-none --configs configs/nocache-filter.yaml`
on the no-cache logs, and with the cached result through `eval/stats.py`.

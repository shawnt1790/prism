"""eval.stats: per-task paired differences and bootstrap intervals."""

import random

import pytest

from eval import stats


def row(task, config, cost, solved, harness="mini", status="submitted"):
    return {"harness": harness, "config": config, "task_id": task, "cost_usd": cost, "solved": solved,
            "exit_status": status}


def test_repeats_are_averaged_per_task():
    means = stats.task_means([row("t1", "none", 1.0, True), row("t1", "none", 3.0, False),
                              row("t1", "none", 9.0, True, status="error")])
    assert means[("mini", "none")]["t1"] == {"cost": 2.0, "solved": 0.5, "n": 2}


def test_constant_saving_has_a_tight_interval():
    rows = []
    for i in range(25):
        base = 1.0 + i * 0.1
        rows += [row(f"t{i}", "none", base, True), row(f"t{i}", "filter", base * 0.9, True)]
    (r,) = stats.compare(stats.task_means(rows), resamples=2000)
    assert r["tasks"] == 25
    assert r["cost_change_pct"] == pytest.approx(-10.0)
    assert r["cost_ci_low"] == pytest.approx(-10.0) and r["cost_ci_high"] == pytest.approx(-10.0)
    assert r["solve_diff_pp"] == 0 and r["solve_ci_low"] == 0


def test_noisy_effect_interval_contains_estimate_and_zero_when_no_effect():
    rng = random.Random(1)
    rows = []
    for i in range(25):
        base = rng.uniform(0.5, 1.5)
        rows += [row(f"t{i}", "none", base, rng.random() < 0.7),
                 row(f"t{i}", "offload", base * rng.uniform(0.8, 1.2), rng.random() < 0.7)]
    (r,) = stats.compare(stats.task_means(rows), resamples=2000)
    assert r["cost_ci_low"] <= r["cost_change_pct"] <= r["cost_ci_high"]
    assert r["cost_ci_low"] < 0 < r["cost_ci_high"]
    assert r["solve_ci_low"] <= r["solve_diff_pp"] <= r["solve_ci_high"]


def test_only_tasks_with_both_configs_and_per_harness():
    rows = [row("t1", "none", 1.0, True), row("t2", "none", 1.0, True), row("t3", "none", 1.0, True),
            row("t1", "filter", 0.5, True), row("t2", "filter", 0.5, True),
            row("t1", "filter", 0.5, True, harness="openhands")]
    results = stats.compare(stats.task_means(rows), resamples=100)
    assert [(r["harness"], r["config"], r["tasks"]) for r in results] == [("mini", "filter", 2)]


def test_deterministic_with_seed():
    rows = [row(f"t{i}", c, 1.0 + (i % 3) * (0.1 if c == "filter" else 0.2), True)
            for i in range(10) for c in ("none", "filter")]
    a = stats.compare(stats.task_means(rows), resamples=500, seed=7)
    b = stats.compare(stats.task_means(rows), resamples=500, seed=7)
    assert a == b
    assert "cost" in stats.slide_line(a[0]) and "pp" in stats.slide_line(a[0])


def test_nocache_configs_compare_only_with_nocache_baseline():
    rows = [row(f"t{i}", c, 1.0, True) for i in range(3)
            for c in ("none", "filter", "nocache-none", "nocache-filter")]
    means = stats.task_means(rows)
    assert [r["config"] for r in stats.compare(means, resamples=50)] == ["filter"]
    assert [r["config"] for r in stats.compare(means, baseline="nocache-none", resamples=50)] == ["nocache-filter"]

"""The simulation of false findings: thresholds, counting, and the stored result."""

from __future__ import annotations

import json
import math
from collections import Counter

import pytest

from flashspec.conformance.stats import chi_square_sf
from scripts import conformance_false_alarms as fa


def test_critical_value_is_where_the_p_value_reaches_alpha() -> None:
    """Statistics below it do not reject, statistics at it do."""
    for alpha, df in ((0.01, 506), (0.01 / 70, 59), (0.3, 1)):
        limit = fa.critical_value(alpha, df)
        assert chi_square_sf(limit, df) <= alpha < chi_square_sf(limit * (1 - 1e-6), df)


def test_the_rate_is_nominal_with_large_bins_and_not_with_tiny_ones() -> None:
    """The simulation shows an error of the approximation when there is one."""
    draws = 40_000
    large = fa.count_rejections([0.1] * 10, 100_000, [0.01, 0.05], draws, (1,))
    assert large[0] / draws == pytest.approx(0.01, abs=0.002)
    assert large[1] / draws == pytest.approx(0.05, abs=0.005)
    rare = [0.0001] * 100 + [0.99]  # 100 bins that expect 0.1 samples each
    assert fa.count_rejections(rare, 1_000, [0.01], draws, (1,))[0] / draws > 0.02


def test_every_draw_is_counted_once() -> None:
    """At alpha 1 every draw rejects, also in a last chunk shorter than the others."""
    draws = fa.CHUNK + 10
    n = 401  # not divisible by 4, so no draw fits the expected counts exactly
    assert fa.count_rejections([0.25] * 4, n, [1.0], draws, (1,)) == [draws]


def test_measure_uses_the_threshold_and_the_tests_of_each_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each run is judged at its alpha divided by its tests, with every test counted."""
    sets = [(400, [0.25] * 4), (900, [0.5, 0.3, 0.2])]
    runs = [
        {"config": "a", "tests": 5, "alpha_familywise": 0.5, "used": Counter({0: 3, 1: 1})},
        {"config": "b", "tests": 2, "alpha_familywise": 0.5, "used": Counter({1: 2})},
    ]
    monkeypatch.setattr(fa, "stored_runs", lambda: (runs, sets))
    result = fa.measure(draws=20_000, workers=1)
    assert [[x["alpha"] for x in s["rejections"]] for s in result["sets"]] == [[0.1], [0.1, 0.25]]
    a, b = (run["any_test"] for run in result["runs"])
    assert a == pytest.approx(1 - 0.9**4, abs=0.02)
    assert b == pytest.approx(1 - 0.75**2, abs=0.02)


def test_the_same_seed_gives_the_same_counts() -> None:
    """A result can be reproduced, and bin sets use different streams."""
    args = ([0.25] * 4, 400, [0.5], fa.CHUNK)
    first = fa.count_rejections(*args, (7, 0))
    assert first == fa.count_rejections(*args, (7, 0))
    assert first != fa.count_rejections(*args, (7, 1))


def test_combine_treats_tests_as_independent() -> None:
    """Two tests at 10% and one at 50% leave a 40.5% chance of no rejection."""
    any_test, error = fa.combine([(2, 0.1, 0.01), (1, 0.5, 0.0)])
    assert any_test == pytest.approx(1 - 0.9**2 * 0.5)
    assert error == pytest.approx(2 * 0.9 * 0.5 * 0.01)


def test_the_stored_result_covers_the_stored_runs() -> None:
    """Every frozen run with bins is in the file, and its rate follows from the counts."""
    stored = json.loads(fa.OUT.read_text(encoding="utf-8"))
    runs, sets = fa.stored_runs()
    assert [r["report"] for r in stored["runs"]] == [r["report"] for r in runs]
    assert [(s["n"], s["df"]) for s in stored["sets"]] == [(n, len(p) - 1) for n, p in sets]
    for run, today in zip(stored["runs"], runs, strict=True):
        assert run["tests"] == today["tests"]
        assert run["tests_per_set"] == {str(i): k for i, k in sorted(today["used"].items())}
        alpha = run["alpha_familywise"] / run["tests"]
        none = 1.0
        for i, tests in run["tests_per_set"].items():
            counts = {x["alpha"]: x["count"] for x in stored["sets"][int(i)]["rejections"]}
            none *= (1 - counts[alpha] / stored["draws"]) ** tests
        assert math.isclose(run["any_test"], 1 - none, rel_tol=1e-9)

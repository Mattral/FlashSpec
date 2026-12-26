"""Simulate how often a correct sampler gets a finding in the stored conformance runs.

    python scripts/conformance_false_alarms.py    # a few minutes on a laptop CPU

The kit takes p-values from the chi-square distribution, which is an approximation when bins
expect only a few samples. Holm at a family-wise alpha of 0.01 reports a finding for a correct
sampler with a probability of at most 0.01 if the p-values are exact. This script draws the bin
counts of each stored test from the exact bin probabilities, counts how often the smallest
threshold of its run (alpha divided by the number of tests) is reached, and combines the tests
of a run, which use different seeds, as independent.

It reads the frozen vLLM and SGLang reports that have a decision other than INVALID and store
their bin probabilities. Nothing here changes a verdict.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from flashspec.conformance.stats import chi_square_sf

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
OUT = RESULTS / "conformance_false_alarms.json"
SEED = 20261226
DRAWS = 1_000_000
CHUNK = 5_000


def critical_value(alpha: float, df: int) -> float:
    """Smallest statistic whose chi-square p-value is at most ``alpha``."""
    low, high = 0.0, float(df + 10)
    while chi_square_sf(high, df) > alpha:
        low, high = high, 2 * high
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if chi_square_sf(middle, df) > alpha else (low, middle)
    return high


def count_rejections(
    probs: list[float], n: int, alphas: list[float], draws: int, seed: tuple[int, ...]
) -> list[int]:
    """Draw ``draws`` samples of size ``n`` from ``probs``; count p <= alpha per threshold."""
    p = np.array(probs) / math.fsum(probs)
    df = len(probs) - 1
    limits = np.array([critical_value(a, df) for a in alphas])
    rng = np.random.default_rng(seed)
    hits = np.zeros(len(alphas), dtype=int)
    for start in range(0, draws, CHUNK):
        observed = rng.multinomial(n, p, size=min(CHUNK, draws - start))
        statistic = ((observed - n * p) ** 2 / (n * p)).sum(axis=1)
        hits += (statistic[:, None] >= limits).sum(axis=0)
    return [int(h) for h in hits]


def stored_runs() -> tuple[list[dict[str, Any]], list[tuple[int, list[float]]]]:
    """Return the runs with their tests per bin set, and the bin sets as (n, probabilities)."""
    runs: list[dict[str, Any]] = []
    sets: list[tuple[int, list[float]]] = []

    def index(n: int, probs: list[float]) -> int:
        """Find the set; the same bins differ by rounding between CPUs and torch versions."""
        for i, (known_n, known) in enumerate(sets):
            if (n, len(probs)) == (known_n, len(known)) and np.allclose(known, probs, 1e-3, 0):
                return i
        sets.append((n, probs))
        return len(sets) - 1

    for path in sorted(RESULTS.glob("conformance_*/*/*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if not report["meta"].get("frozen"):
            continue
        if report.get("decision", {}).get("verdict", "INVALID") == "INVALID":
            continue
        ran = [c for c in report["suite"]["cases"] if c["status"] == "ran"]
        tests = [c for c in ran if not c["control"] and not c["must_fail"]]
        if not all(c["gof"].get("bin_probs") for c in tests):
            continue  # an early report without the bins
        used: Counter[int] = Counter()
        for gof in (c["gof"] for c in tests):
            if gof["df"] > 0:  # with one bin the test cannot reject
                used[index(gof["n"], gof["bin_probs"])] += 1
        runs.append(
            {
                "report": str(path.relative_to(ROOT)),
                "config": report["suite"]["suite"],
                "started_utc": report["meta"]["started_utc"],
                "tests": len(tests),
                "alpha_familywise": report["suite"]["plan"]["alpha_familywise"],
                "used": used,
            }
        )
    return sorted(runs, key=lambda r: r["started_utc"]), sets


def combine(rates: list[tuple[int, float, float]]) -> tuple[float, float]:
    """Chance that any test rejects, and its standard error, from (tests, rate, error)."""
    none = math.prod((1 - rate) ** tests for tests, rate, _ in rates)
    spread = math.sqrt(sum((tests * error / (1 - rate)) ** 2 for tests, rate, error in rates))
    return 1 - none, none * spread


def measure(draws: int = DRAWS, workers: int = 4) -> dict[str, Any]:
    """Simulate every bin set once and combine the rates per run."""
    runs, sets = stored_runs()
    alphas = [
        sorted({r["alpha_familywise"] / r["tests"] for r in runs if i in r["used"]})
        for i in range(len(sets))
    ]
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(count_rejections, probs, n, alphas[i], draws, (SEED, i))
            for i, (n, probs) in enumerate(sets)
        ]
        counts = [job.result() for job in jobs]
    hits = [dict(zip(a, c, strict=True)) for a, c in zip(alphas, counts, strict=True)]
    out_runs = []
    for run in runs:
        alpha = run["alpha_familywise"] / run["tests"]
        rates = []
        used = run.pop("used")
        for i, tests in used.items():
            rate = hits[i][alpha] / draws
            rates.append((tests, rate, math.sqrt(rate * (1 - rate) / draws)))
        any_test, error = combine(rates)
        run["tests_per_set"] = {str(i): tests for i, tests in sorted(used.items())}
        out_runs.append(run | {"any_test": any_test, "standard_error": error})
    return {
        "seed": SEED,
        "draws": draws,
        "numpy": np.__version__,
        "sets": [
            {
                "n": n,
                "df": len(probs) - 1,
                "smallest_expected_count": n * min(probs),
                "rejections": [{"alpha": a, "count": c} for a, c in hits[i].items()],
            }
            for i, (n, probs) in enumerate(sets)
        ],
        "runs": out_runs,
    }


def main() -> None:
    """Write the result file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = measure(args.draws, args.workers)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for run in result["runs"]:
        print(
            f"{run['config']:26} {run['tests']:3} tests: any false finding "
            f"{run['any_test']:.4f} +- {run['standard_error']:.4f}"
        )


if __name__ == "__main__":
    main()

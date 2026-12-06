"""Render the validation block in docs/advisor.md from stored results.

    python scripts/advisor_report.py           # rewrite the block
    python scripts/advisor_report.py --check   # exit 1 if the block is stale

Every number comes from ``benchmarks/results/advisor/*.json``, written by
``benchmarks/advisor/validate.py``. ``tests/unit/test_advisor.py`` fails when
the block differs from what this script renders.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "advisor"
DOC = ROOT / "docs" / "advisor.md"
BEGIN = "<!-- BEGIN GENERATED: advisor-validation (scripts/advisor_report.py) -->"
END = "<!-- END GENERATED: advisor-validation -->"
BLOB = "https://github.com/Mattral/FlashSpec/blob/main/"

__all__ = ["BEGIN", "END", "assisted_time_errors", "render", "replace_block"]

#: Runs made with an earlier version of the cost model, kept as a record.
SUPERSEDED = {
    "advisor-validation-cpu-1": (
        "Made with the first cost model, which charged the first round's verify separately "
        "from the prefill and had no per-call term; superseded by the run below, kept as a "
        "record. It passed its rules, which measured error on the speedup; on assisted time "
        "its predictions were further off, as the time columns show."
    ),
}


def _pct(value: float) -> str:
    return f"{value:+.1%}"


def _verdict(advice: dict[str, Any]) -> str:
    return advice["recommended"] or "do not speculate"


def assisted_time_errors(pair: dict[str, Any]) -> dict[str, float]:
    """Predicted / measured assisted seconds - 1 per policy (no plain baseline involved)."""
    seconds = pair["measured"]["seconds_per_prompt"]
    return {
        p["policy"]: p["predicted_seconds"] / sum(seconds[p["policy"]]) - 1
        for p in pair["advice"]["predictions"]
        if p["policy"] in seconds
    }


def _pair_rows(pair: dict[str, Any]) -> list[str]:
    measured = pair["measured"]["speedup"]
    predicted = pair["predicted_speedup"]
    errors = {k: predicted[k] / measured[k] - 1 for k in measured}
    times = assisted_time_errors(pair)
    rows = []
    for name in predicted:
        rows.append(
            f"| {pair['name']} | {name} | {predicted[name]:.2f}x | {measured[name]:.2f}x | "
            f"{_pct(errors[name])} | {_pct(times[name])} |"
        )
    return rows


def _median_abs(values: list[float]) -> float:
    ordered = sorted(abs(v) for v in values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _report(report: dict[str, Any], path: Path) -> list[str]:
    plan, platform = report["plan"], report["platform"]
    source = report["source"]
    dirty = " (uncommitted changes)" if source.get("dirty") else ""
    prompts = sum(len(block["indices"]) for block in plan["prompts"])
    sets = ", ".join(dict.fromkeys(block["set"] for block in plan["prompts"]))
    basis = report["pairs"][0]["evaluation"].get("basis", "speedup") if report["pairs"] else ""
    rule = "assisted time" if basis == "assisted_seconds" else "speedup"
    note = [f"*{SUPERSEDED[plan['name']]}*", ""] if plan["name"] in SUPERSEDED else []
    lines = [
        *note,
        f"**`{plan['name']}`: {'pass' if report['pass'] else 'fail'}.** {platform['cpu']}, "
        f"{platform['threads']} threads, torch {platform['torch']}, transformers "
        f"{platform['transformers']}, at `{source['commit'][:7]}`{dirty}. {prompts} prompts "
        f"({sets}) held out from tuning, {plan['max_new_tokens']} new tokens, greedy. "
        "Rules and plan: "
        f"[`{plan_path(report)}`]({BLOB}{plan_path(report)}); result: "
        f"[`{path.relative_to(ROOT)}`]({BLOB}{path.relative_to(ROOT)}). Its accuracy rule is "
        f"on the {rule} error.",
        "",
        "| pair | advisor's choice | measured best | speedup error, median / worst | "
        "assisted-time error, median / worst | rules |",
        "|---|---|---|---|---|---|",
    ]
    for pair in report["pairs"]:
        measured = pair["measured"]["speedup"]
        best = max(measured, key=lambda k: measured[k])
        ev = pair["evaluation"]
        rules = "pass" if ev["pass"] else "fail"
        speed = [pair["predicted_speedup"][k] / measured[k] - 1 for k in measured]
        times = list(assisted_time_errors(pair).values())
        lines.append(
            f"| {pair['name']} | {_verdict(pair['advice'])} | {best} at {measured[best]:.2f}x | "
            f"{_median_abs(speed):.1%} / {max(abs(e) for e in speed):.1%} | "
            f"{_median_abs(times):.1%} / {max(abs(e) for e in times):.1%} | {rules} |"
        )
    lines += [
        "",
        "Predicted and measured speedup per policy (plain generation = 1.00x). Errors are "
        "predicted / measured - 1, of the speedup and of the assisted time; the speedups "
        "divide by two plain timings taken separately (the advisor's and the measurement's), "
        "the assisted times do not:",
        "",
        "| pair | policy | predicted | measured | speedup error | assisted-time error |",
        "|---|---|---|---|---|---|",
    ]
    for pair in report["pairs"]:
        lines += _pair_rows(pair)
    return lines


def plan_path(report: dict[str, Any]) -> str:
    """Repository path of the pre-registration the run used."""
    return str(report["config"]).removeprefix("./")


def render() -> str:
    """Return the block body for every stored validation result."""
    paths = sorted(RESULTS.glob("*.json"))
    if not paths:
        return "\nNo stored validation results yet.\n"
    out: list[str] = [""]
    for path in paths:
        out += _report(json.loads(path.read_text(encoding="utf-8")), path) + [""]
    return "\n".join(out)


def replace_block(text: str, body: str) -> str:
    """Replace the text between the markers with ``body``."""
    start = text.index(BEGIN) + len(BEGIN)
    return text[:start] + body + text[text.index(END) :]


def main() -> int:
    """Rewrite the block, or check that it is current."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = DOC.read_text(encoding="utf-8")
    updated = replace_block(text, render())
    if args.check:
        if updated != text:
            print("docs/advisor.md is stale: run python scripts/advisor_report.py")
            return 1
        return 0
    DOC.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

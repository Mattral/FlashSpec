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

__all__ = ["BEGIN", "END", "render", "replace_block"]


def _pct(value: float) -> str:
    return f"{value:+.1%}"


def _verdict(advice: dict[str, Any]) -> str:
    return advice["recommended"] or "do not speculate"


def _pair_rows(pair: dict[str, Any]) -> list[str]:
    measured = pair["measured"]["speedup"]
    predicted = pair["predicted_speedup"]
    errors = pair["evaluation"]["relative_error"]
    rows = []
    for name in predicted:
        rows.append(
            f"| {pair['name']} | {name} | {predicted[name]:.2f}x | {measured[name]:.2f}x | "
            f"{_pct(errors[name])} |"
        )
    return rows


def _report(report: dict[str, Any], path: Path) -> list[str]:
    plan, platform = report["plan"], report["platform"]
    source = report["source"]
    dirty = " (uncommitted changes)" if source.get("dirty") else ""
    prompts = sum(len(block["indices"]) for block in plan["prompts"])
    lines = [
        f"**`{plan['name']}`: {'pass' if report['pass'] else 'fail'}.** {platform['cpu']}, "
        f"{platform['threads']} threads, torch {platform['torch']}, transformers "
        f"{platform['transformers']}, at `{source['commit'][:7]}`{dirty}. {prompts} prompts "
        f"held out from tuning, {plan['max_new_tokens']} new tokens, greedy. Rules and plan: "
        f"[`{plan_path(report)}`]({BLOB}{plan_path(report)}); result: "
        f"[`{path.relative_to(ROOT)}`]({BLOB}{path.relative_to(ROOT)}).",
        "",
        "| pair | advisor's choice | measured best | median error | worst error | rules |",
        "|---|---|---|---|---|---|",
    ]
    for pair in report["pairs"]:
        measured = pair["measured"]["speedup"]
        best = max(measured, key=lambda k: measured[k])
        ev = pair["evaluation"]
        rules = "pass" if ev["pass"] else "fail"
        lines.append(
            f"| {pair['name']} | {_verdict(pair['advice'])} | {best} at {measured[best]:.2f}x | "
            f"{ev['median_abs_error']:.1%} | {ev['max_abs_error']:.1%} | {rules} |"
        )
    lines += [
        "",
        "Predicted and measured speedup per policy (plain generation = 1.00x; error is "
        "predicted / measured - 1):",
        "",
        "| pair | policy | predicted | measured | error |",
        "|---|---|---|---|---|",
    ]
    for pair in report["pairs"]:
        lines += _pair_rows(pair)
    return lines


def plan_path(report: dict[str, Any]) -> str:
    """Repository path of the pre-registration the run used."""
    return str(report["config"]).lstrip("./")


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

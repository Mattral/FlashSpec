"""Render the conformance results block in docs/conformance.md from stored reports.

    python scripts/conformance_report.py           # rewrite the block
    python scripts/conformance_report.py --check   # exit 1 if the block is stale

Every number comes from ``benchmarks/results/conformance/*.json``, written by
``python -m flashspec.conformance run``. ``tests/unit/test_conformance.py``
fails when the block differs from what this script renders.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "conformance"
DOC = ROOT / "docs" / "conformance.md"
BEGIN = "<!-- BEGIN GENERATED: conformance (scripts/conformance_report.py) -->"
END = "<!-- END GENERATED: conformance -->"

__all__ = ["BEGIN", "END", "render", "replace_block"]


def _sig(value: float, digits: int = 3) -> str:
    """Three significant figures, never scientific notation above 1e-4."""
    if value == 0:
        return "0"
    if abs(value) < 1e-4:
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}"


def _row(case: dict[str, Any]) -> str:
    name = f"`{case['name']}`"
    settings = case["settings_label"]
    if case["status"] != "ran":
        return f"| {name} | {settings} | unsupported | | |"
    gof = case["gof"]
    if gof["impossible_samples"]:
        p_text = f"0 ({gof['impossible_samples']} impossible samples)"
    else:
        p_text = _sig(gof["p_value"])
    tv = f"{_sig(gof['tv_binned'])} / {_sig(gof['tv_null_q99'])}"
    verdict = case["verdict"] + (" (control)" if case["control"] else "")
    if case.get("must_fail"):
        verdict += " (must-fail control)"
    return f"| {name} | {settings} | {verdict} | {p_text} | {tv} |"


def _report_block(report: dict[str, Any], path: Path) -> list[str]:
    plan, versions = report["plan"], report["versions"]
    source = report.get("source", {})
    commit = source.get("commit", "unknown")[:7]
    dirty = " (uncommitted changes)" if source.get("dirty") else ""
    lines = [
        f"**Suite `{report['suite']}`: {report['verdict']}.** "
        f"N = {plan['n_per_case']:,} per case, {plan['new_tokens']} new tokens, seed "
        f"{plan['seed']}, Holm at a family-wise alpha of {plan['alpha_familywise']}. "
        f"torch {versions['torch']}, transformers {versions['transformers']}, flashspec "
        f"{versions['flashspec']} at `{commit}`{dirty}; "
        f"[`{path.relative_to(ROOT)}`]({_link(path)}).",
        "",
        "| case | settings | verdict | p-value | TV / noise floor |",
        "|---|---|---|---|---|",
    ]
    lines += [_row(c) for c in report["cases"]]
    return lines


def _link(path: Path) -> str:
    return "https://github.com/Mattral/FlashSpec/blob/main/" + str(path.relative_to(ROOT))


def render() -> str:
    """Return the block body for every stored report, newest suite name order."""
    paths = sorted(RESULTS.glob("*.json"))
    if not paths:
        return "\nNo stored reports yet.\n"
    out: list[str] = [""]
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        out += _report_block(report, path) + [""]
    out.append(
        "TV is the total variation distance between observed and exact bin frequencies; "
        "the noise floor is its 99th percentile under exact sampling at the same N."
    )
    out.append("")
    return "\n".join(out)


def replace_block(text: str, body: str) -> str:
    """Replace the text between the markers with ``body``."""
    start = text.index(BEGIN) + len(BEGIN)
    end = text.index(END)
    return text[:start] + body + text[end:]


def main() -> int:
    """Rewrite the block, or check that it is current."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = DOC.read_text(encoding="utf-8")
    updated = replace_block(text, render())
    if args.check:
        if updated != text:
            print("docs/conformance.md is stale: run python scripts/conformance_report.py")
            return 1
        return 0
    DOC.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

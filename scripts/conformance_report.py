"""Render the conformance results block in docs/conformance.md from stored reports.

    python scripts/conformance_report.py           # rewrite the block
    python scripts/conformance_report.py --check   # exit 1 if the block is stale

Every number comes from ``benchmarks/results/conformance/*.json``, written by
``python -m flashspec.conformance run``, and from the frozen vLLM and SGLang runs in
``benchmarks/results/conformance_{vllm,sglang}/*/*/report.json``, written by
``scripts/conformance_vllm.py`` and ``scripts/conformance_sglang.py``.
``tests/unit/test_conformance.py`` fails when a block differs from what this script
renders.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "conformance"
DOC = ROOT / "docs" / "conformance.md"
BEGIN = "<!-- BEGIN GENERATED: conformance (scripts/conformance_report.py) -->"
END = "<!-- END GENERATED: conformance -->"

VLLM_RESULTS = ROOT / "benchmarks" / "results" / "conformance_vllm"
VLLM_BEGIN = "<!-- BEGIN GENERATED: conformance-vllm (scripts/conformance_report.py) -->"
VLLM_END = "<!-- END GENERATED: conformance-vllm -->"

SGLANG_RESULTS = ROOT / "benchmarks" / "results" / "conformance_sglang"
SGLANG_BEGIN = "<!-- BEGIN GENERATED: conformance-sglang (scripts/conformance_report.py) -->"
SGLANG_END = "<!-- END GENERATED: conformance-sglang -->"

FALSE_ALARMS = ROOT / "benchmarks" / "results" / "conformance_false_alarms.json"
FALSE_ALARMS_BEGIN = "<!-- BEGIN GENERATED: false-alarms (scripts/conformance_report.py) -->"
FALSE_ALARMS_END = "<!-- END GENERATED: false-alarms -->"

__all__ = [
    "BEGIN",
    "END",
    "FALSE_ALARMS_BEGIN",
    "FALSE_ALARMS_END",
    "SGLANG_BEGIN",
    "SGLANG_END",
    "VLLM_BEGIN",
    "VLLM_END",
    "render",
    "render_false_alarms",
    "render_sglang",
    "render_vllm",
    "replace_block",
]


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


def _family(case: dict[str, Any]) -> str:
    return "control" if case["control"] else "must_fail" if case.get("must_fail") else "test"


def _vllm_run(report: dict[str, Any], path: Path) -> list[str]:
    import yaml

    meta, suite, decision = report["meta"], report["suite"], report["decision"]
    config = yaml.safe_load(meta["config_text"])
    deltas = config["statistics"]["delta_per_setting"]
    cases = [c for c in suite["cases"] if c["status"] == "ran"]
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_family[_family(case)].append(case)
    tests, controls, must_fail = by_family["test"], by_family["control"], by_family["must_fail"]
    greedy = report["greedy"]

    def count(group: list[dict[str, Any]], verdict: str) -> str:
        return f"{sum(c['verdict'] == verdict for c in group)} of {len(group)}"

    patched = " (patched)" if meta.get("vllm_patched_file_sha256") else ""
    p_values = [c["gof"]["p_value"] for c in tests if c["gof"]["df"] > 0]
    one_bin = sum(c["gof"]["df"] <= 0 for c in tests)
    lines = [
        f"**`{config['name']}` on {meta['cuda_device']}: {decision['verdict']}.** "
        f"vLLM {meta['vllm']}{patched}, torch {meta['torch']}, N = {meta['n']:,} per case, seed "
        f"{suite['plan']['seed']}. Tests: {count(tests, 'pass')} pass after Holm"
        + (f", {one_bin} of them checked for impossible samples only" if one_bin else "")
        + (f" (smallest uncorrected p {_sig(min(p_values))})" if p_values else "")
        + f". Controls: {count(controls, 'pass')} pass. Must-fail controls: "
        f"{count(must_fail, 'fail')} fail"
        + (
            f" (smallest TV {_sig(min(c['gof']['tv_binned'] for c in must_fail))})"
            if must_fail
            else ""
        )
        + f". Greedy checks: {sum(g['status'] == 'match' for g in greedy)} of {len(greedy)} "
        f"match. [`{path.relative_to(ROOT)}`]({_link(path)}).",
    ]
    counters = report["spec_counters"]
    has_fused = any("fused_rows" in v for v in counters.values())

    def speculative(case: dict[str, Any]) -> bool:
        return config["methods"][case["name"].split("/")[1]]["spec"] is not None

    def fused(group: list[dict[str, Any]]) -> str:
        if not group:
            return "none"
        rows = sum(counters[c["name"]]["fused_rows"] for c in group)
        return f"{rows:,} of {sum(counters[c['name']]['tokens'] for c in group):,}"

    header = "| setting | tests | smallest p | largest test TV | delta |"
    rule = "|---|---|---|---|---|"
    if has_fused:
        header += " fused rows: plain tests | fused rows: speculative tests |"
        rule += "---|---|"
    lines += ["", header, rule]
    for setting, spec_delta in deltas.items():
        group = [c for c in tests if c["name"].rsplit("/", 1)[1] == setting]
        if not group:
            continue
        ps = [c["gof"]["p_value"] for c in group if c["gof"]["df"] > 0]
        delta = spec_delta["delta"]
        row = (
            f"| {group[0]['settings_label']} | {count(group, 'pass')} pass | "
            + (_sig(min(ps)) if ps else "one bin")
            + f" | {_sig(max(c['gof']['tv_binned'] for c in group))} | "
            + (_sig(delta) if delta is not None else "impossible samples only")
            + " |"
        )
        if has_fused:
            row += (
                f" {fused([c for c in group if not speculative(c)])} |"
                f" {fused([c for c in group if speculative(c)])} |"
            )
        lines.append(row)
    if "min_accept_share" in config or "expected_accept" in config:
        lines += _vllm_methods(report, config, tests)
    return lines


def _share(part: int, whole: int) -> str:
    """Return a percentage rounded down, so 100% means all."""
    if whole == 0:
        return "none recorded"
    return f"{10000 * part // whole / 100:g}%"


def _vllm_methods(
    report: dict[str, Any], config: dict[str, Any], tests: list[dict[str, Any]]
) -> list[str]:
    """One row per draft method and oracle pair, with the drafts accepted per request."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for case in tests:
        pair, method = case["name"].split("/")[:2]
        groups[pair, method].append(case)
    graphs = "min_graph_share" in config
    expected = config.get("expected_accept", {})
    lines = [
        "",
        "| method | draft model | tests | smallest p | accepted drafts per request, by position |"
        + (" largest difference from the prediction |" if expected else "")
        + (" batches on a graph | full / piecewise / none |" if graphs else ""),
        "|---|---|---|---|---|" + ("---|" if expected else "") + ("---|---|" if graphs else ""),
    ]
    for (pair, method), group in groups.items():
        spec = config["methods"][method]["spec"]
        accepted = [
            sum(report["spec_counters"][c["name"]]["accepted_tokens_per_pos"][i] for c in group)
            / (len(group) * report["meta"]["n"])
            for i in range(config["engine"]["num_speculative_tokens"] if spec else 0)
        ]
        draft_model = spec is not None and spec.get("method") is None
        lines.append(
            f"| `{method}` | {pair if draft_model else 'none'} | "
            f"{sum(c['verdict'] == 'pass' for c in group)} of {len(group)} pass | "
            f"{_sig(min(c['gof']['p_value'] for c in group))} | "
            + (" / ".join(_sig(x) for x in accepted) or "no drafts")
            + " |"
        )
        if expected:
            gaps = [
                abs(got / report["meta"]["n"] - want)
                for c in group
                for got, want in zip(
                    report["spec_counters"][c["name"]].get("accepted_tokens_per_pos", []),
                    expected.get(method, {}).get(c["name"].split("/")[3], []),
                    strict=False,  # no prediction: no gap
                )
            ]
            lines[-1] += f" {_sig(max(gaps)) if gaps else 'none stated'} |"
        if graphs:
            modes = [
                sum(
                    report["spec_counters"][c["name"]]["batches_by_graph_mode"].get(mode, 0)
                    for c in group
                )
                for mode in ("FULL", "PIECEWISE", "NONE")
            ]
            lines[-1] += (
                f" {_share(modes[0] + modes[1], sum(modes))} | "
                + " / ".join(f"{m:,}" for m in modes)
                + " |"
            )
    lines += [
        "",
        "Accepted drafts are vLLM's own count. It includes drafts accepted after a request had "
        "all its tokens, which are not in any output. Rows average over the settings each "
        "method ran"
        + (
            ", so `suffix` (6 settings) and `suffix-local` (2) are not directly comparable."
            if "suffix-local" in config["methods"]
            else "."
        )
        + (
            " The prediction is the config's, from a simulation of vLLM's verification; a "
            f"difference above {config['accept_tolerance']} in any setting voids the run."
            if expected
            else ""
        ),
    ]
    return lines


def _sglang_run(report: dict[str, Any], path: Path) -> list[str]:
    import yaml

    meta, suite, decision = report["meta"], report["suite"], report["decision"]
    config = yaml.safe_load(meta["config_text"])
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in suite["cases"]:
        by_family[_family(case)].append(case)
    tests, controls, must_fail = by_family["test"], by_family["control"], by_family["must_fail"]
    greedy, issue = report["greedy"], decision["known_issue"]
    one_bin = sum(c["gof"]["df"] <= 0 for c in tests)

    def count(group: list[dict[str, Any]], verdict: str) -> str:
        return f"{sum(c['verdict'] == verdict for c in group)} of {len(group)}"

    def p_text(p: float) -> str:
        return "below 1e-300" if p == 0 else _sig(p)

    def smallest(group: list[dict[str, Any]]) -> str:
        ps = [c["gof"]["p_value"] for c in group if c["gof"]["df"] > 0]
        return p_text(min(ps)) if ps else "one bin"

    patch = f" with {meta['sglang_patch']} applied" if meta["sglang_patch"] else ""
    lines = [
        f"**`{config['name']}` on {meta['cuda_device']}: {decision['verdict']}.** "
        f"SGLang {meta['sglang']}{patch}, torch {meta['torch']}, N = {meta['n']:,} per case, seed "
        f"{suite['plan']['seed']}. Tests: {count(tests, 'pass')} pass after Holm"
        + (f", {one_bin} of them checked for impossible samples only" if one_bin else "")
        + f". Failures attributed to {issue['issue']}: {len(issue['attributed'])}; other failures: "
        f"{len(decision['new_findings'])}. Controls: {count(controls, 'pass')} pass. Must-fail "
        f"controls: {count(must_fail, 'fail')} fail (smallest TV "
        f"{_sig(min(c['gof']['tv_binned'] for c in must_fail))}). Greedy checks: "
        f"{sum(g['status'] == 'match' for g in greedy)} of {len(greedy)} match. "
        f"[`{path.relative_to(ROOT)}`]({_link(path)}).",
        "",
        "| method | store | tests | smallest p | largest test TV |",
        "|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for case in tests:
        _, method, store, _, _ = case["name"].split("/")
        groups[(method, store)].append(case)
    for (method, store), group in groups.items():
        lines.append(
            f"| `{method}` | {store} | {count(group, 'pass')} pass | {smallest(group)} | "
            f"{_sig(max(c['gof']['tv_binned'] for c in group))} |"
        )
    exact = report["marginals"]["T1"]
    lines += [
        "",
        f"Probe for {issue['issue']}, one request per cache flush at T=1: **{issue['outcome']}**. "
        f"The exact share of token 0 at position 2 is {_sig(exact)}.",
        "",
        "| method | requests | share of token 0 at position 2 | p, exact reference "
        "| p, padding prediction |",
        "|---|---|---|---|---|",
    ]
    for method, probe in report["probes"].items():
        zeros = sum(c for k, c in probe["pair_counts"].items() if k.split(",")[1] == "0")
        lines.append(
            f"| `{method}` | {probe['n']:,} | {_sig(zeros / probe['n'])} | "
            f"{p_text(probe['p_reference'])} | {p_text(probe['p_predicted'])} |"
        )
    pooled = [c for c in tests if c["verdict"] == "pass" and c["gof"]["df"] > 0]
    excess = variance = 0.0
    for case in pooled:
        p = report["marginals"][case["name"].rsplit("/", 1)[1]]
        count_0 = report["counters"][case["name"]]["token_counts"][1].get("0", 0)
        excess += count_0 - meta["n"] * p
        variance += meta["n"] * p * (1 - p)
    lines += [
        "",
        f"Not planned before the run: pooled over the {len(pooled)} passing chi-square tests, the "
        f"share of token 0 at position 2 differs from the reference by "
        f"{excess / (len(pooled) * meta['n']):+.5f} "
        f"({excess / variance**0.5:+.2f} standard errors).",
    ]
    return lines


def _frozen_runs(
    results: Path,
) -> tuple[list[tuple[str, Path, dict[str, Any]]], list[Path]]:
    """Return the frozen runs with a decision, oldest first, and those without one."""
    reports, incomplete = [], []
    for path in sorted(results.glob("*/*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if not report["meta"].get("frozen"):
            continue
        if "decision" in report:
            reports.append((report["meta"]["started_utc"], path, report))
        else:
            incomplete.append(path)
    return sorted(reports, key=lambda item: item[0]), incomplete


def _incomplete(paths: list[Path]) -> list[str]:
    out: list[str] = []
    for path in paths:
        name = path.relative_to(ROOT)
        out += [f"Incomplete frozen run (no decision, so INVALID): [`{name}`]({_link(path)}).", ""]
    return out


def render_sglang() -> str:
    """Return the SGLang block body: one entry per frozen run with a decision."""
    reports, incomplete = _frozen_runs(SGLANG_RESULTS)
    if not reports and not incomplete:
        return "\nNo frozen SGLang runs yet.\n"
    out: list[str] = [""]
    for _, path, report in reports:
        out += _sglang_run(report, path) + [""]
    out += _incomplete(incomplete)
    out.append(
        "Each row pools the test cases of one method, over every setting, oracle pair and seed "
        "mode; p-values are before the Holm correction. A cold store is flushed before every "
        "group of requests, a warm one is not."
    )
    out.append("")
    return "\n".join(out)


def render_vllm() -> str:
    """Return the vLLM block body: one entry per frozen run with a decision."""
    reports, incomplete = _frozen_runs(VLLM_RESULTS)
    if not reports and not incomplete:
        return "\nNo frozen vLLM runs yet.\n"
    out: list[str] = [""]
    for _, path, report in reports:
        out += _vllm_run(report, path) + [""]
    out += _incomplete(incomplete)
    out.append(
        "Each row pools the test cases run under that setting, over every oracle pair and method; "
        "p-values are before the Holm correction. delta is the binned TV the test detects "
        "with about 90% power at the strictest Holm step. Fused rows are the draws made by "
        "FlashInfer's fused top-k/top-p sampler, out of all tokens drawn."
    )
    out.append("")
    return "\n".join(out)


def render_false_alarms() -> str:
    """Return the block on the simulated rate of false findings, one row per run."""
    result = json.loads(FALSE_ALARMS.read_text(encoding="utf-8"))
    lines = [
        "",
        "",
        "| run | tests | chance of a false finding from the sampling tests | nominal |",
        "|---|---|---|---|",
    ]
    for run in result["runs"]:
        lines.append(
            f"| `{run['config']}` | {run['tests']} | {run['any_test']:.2%} "
            f"(standard error {run['standard_error']:.2%}) | {run['alpha_familywise']:.0%} |"
        )
    lines += [
        "",
        f"Simulated with {result['draws']:,} draws per set of bins "
        f"([`{FALSE_ALARMS.relative_to(ROOT)}`]({_link(FALSE_ALARMS)}), written by "
        "`scripts/conformance_false_alarms.py`).",
        "",
    ]
    return "\n".join(lines)


def replace_block(text: str, body: str, begin: str = BEGIN, end_marker: str = END) -> str:
    """Replace the text between the markers with ``body``."""
    start = text.index(begin) + len(begin)
    end = text.index(end_marker)
    return text[:start] + body + text[end:]


def main() -> int:
    """Rewrite the block, or check that it is current."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = DOC.read_text(encoding="utf-8")
    updated = replace_block(text, render())
    if VLLM_BEGIN in updated:
        updated = replace_block(updated, render_vllm(), VLLM_BEGIN, VLLM_END)
    if SGLANG_BEGIN in updated:
        updated = replace_block(updated, render_sglang(), SGLANG_BEGIN, SGLANG_END)
    if FALSE_ALARMS_BEGIN in updated:
        updated = replace_block(
            updated, render_false_alarms(), FALSE_ALARMS_BEGIN, FALSE_ALARMS_END
        )
    if args.check:
        if updated != text:
            print("docs/conformance.md is stale: run python scripts/conformance_report.py")
            return 1
        return 0
    DOC.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

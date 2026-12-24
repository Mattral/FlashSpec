"""Apply the pre-registered Modal GPU rules to the stored result JSONs.

Usage::

    python scripts/gpu_compare_report.py                  # markdown to stdout
    python scripts/gpu_compare_report.py --json report.json --markdown report.md
    python scripts/gpu_compare_report.py --readme         # regenerate the README block

The rules are written in ``benchmarks/configs/qwen_modal_t4_control.yaml``
(Rules A and B, run-to-run, cross-GPU) and repeated in the A100 and H100
configs. This script reads ``benchmarks/results/gpu_modal/<label>/<commit>/``
(``scripts/ingest_modal_bundle.py``) and the Colab T4 bundles under
``benchmarks/results/gpu/``. It prints stored values and ratios of stored
values; it never edits a result.

Beyond the rules, the report carries informational fields that decide
nothing: the ratio of median throughputs next to Rule A's median of
per-prompt ratios, each run's host (from ``diagnostics/modal_env.json``),
output-hash identity between the two T4 runs, and the cross-GPU ratios over
``t4-control-2`` as well as the pre-registered baseline ``t4-control-1``.
``--readme`` writes a summary of the report into the README block between
the ``modal-gpus`` markers, so every number there comes from this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.ingest_gpu_bundle import _replace_block, mean_speedup_interval  # noqa: E402

MODAL_ROOT = Path("benchmarks/results/gpu_modal")
COLAB_ROOT = Path("benchmarks/results/gpu")
#: The 0.3.0 release run on a Colab T4.
COLAB_REFERENCE = "3c43e08"
#: Colab T4 bundles that ran the compiled HF baselines on the same prompts.
SPREAD_BUNDLES = ("52993e4", "8d036d7", "3c43e08")
CONTROLS = ("t4-control-1", "t4-control-2")
BASELINE = "t4-control-1"
#: Second baseline for the cross-GPU ratios: informational, not pre-registered.
INFO_BASELINE = "t4-control-2"
README = Path("README.md")
SUMMARY_BEGIN = "<!-- BEGIN GENERATED: modal-gpus (scripts/gpu_compare_report.py) -->"
SUMMARY_END = "<!-- END GENERATED: modal-gpus -->"
#: Significant figures in the README block (the JSON keeps full precision).
SIG = 3
_BLOB = "https://github.com/Mattral/FlashSpec/blob/main"
OTHERS = ("a100", "h100")
STRATEGY = "composite-g6-f2"
DATASETS = ("humaneval", "mt_bench")
MODES = ("greedy", "sample")
METHODS = {
    "greedy": (
        "flashspec_ucb",
        "flashspec_compiled",
        "hf_greedy",
        "hf_greedy_compiled",
        "hf_assisted",
    ),
    "sample": (
        "flashspec_ucb",
        "flashspec_compiled",
        "hf_sample",
        "hf_sample_compiled",
        "hf_assisted",
    ),
}

Cell = tuple[str, str]
Docs = dict[tuple[str, str, str], dict[str, Any]]

__all__ = [
    "HOST_FIELDS",
    "cross_gpu",
    "host",
    "hosts_distinct",
    "ratio_of_medians",
    "render_summary",
    "evaluate",
    "load_run",
    "main",
    "rel",
    "render",
    "rule_a",
    "rule_b",
    "run_to_run",
    "setup",
    "spread",
]


def _cells() -> list[Cell]:
    return [(dataset, mode) for dataset in DATASETS for mode in MODES]


def _cell_name(cell: Cell) -> str:
    return f"{cell[0]} {'greedy' if cell[1] == 'greedy' else 'T=0.7'}"


def _compiled_hf(mode: str) -> str:
    return "hf_greedy_compiled" if mode == "greedy" else "hf_sample_compiled"


def rel(x: float, y: float) -> float:
    """``|x - y| / min(x, y)``: the pre-registered relative difference."""
    return abs(x - y) / min(x, y)


def load_run(folder: Path) -> Docs:
    """Load one unpacked bundle's result documents, keyed by (dataset, mode, method)."""
    docs: Docs = {}
    for path in sorted(folder.glob("results/*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        mode = str((doc.get("decoding") or {}).get("mode"))
        docs[(str(doc.get("dataset")), mode, str(doc.get("method")))] = doc
    return docs


def _tps(docs: Docs, cell: Cell, method: str) -> float | None:
    doc = docs.get((cell[0], cell[1], method))
    value = ((doc or {}).get("metrics") or {}).get("tokens_per_second_median")
    return float(value) if isinstance(value, int | float) else None


def _ratio(docs: Docs, cell: Cell) -> float | None:
    doc = docs.get((cell[0], cell[1], "flashspec_compiled"))
    plain = "hf_greedy" if cell[1] == "greedy" else "hf_sample"
    value = ((doc or {}).get("metrics") or {}).get(f"speedup_vs_{plain}_compiled_median")
    return float(value) if isinstance(value, int | float) else None


def _gpu(docs: Docs) -> str | None:
    for doc in docs.values():
        return str((doc.get("hardware") or {}).get("gpu"))
    return None


def rule_a(docs: Docs) -> dict[str, Any]:
    """Rule A: is compiled FlashSpec faster than compiled HF in each cell on this GPU."""
    problems: list[str] = []
    for dataset, mode in _cells():
        for method in METHODS[mode]:
            if (dataset, mode, method) not in docs:
                problems.append(f"missing {dataset} {mode} {method}")
    for (dataset, mode, method), doc in sorted(docs.items()):
        compile_state = doc.get("compile") or {}
        if method == "flashspec_compiled":
            if compile_state.get("effective") is not True or compile_state.get("fallback_reason"):
                problems.append(f"{dataset} {mode} flashspec_compiled: compile not effective")
            resolved = (doc.get("drafter_strategy") or {}).get("resolved")
            if resolved != STRATEGY:
                problems.append(f"{dataset} {mode}: strategy resolved to {resolved!r}")
        if method in ("hf_greedy_compiled", "hf_sample_compiled"):
            if compile_state.get("effective") is not True:
                problems.append(f"{dataset} {mode} {method}: compile not effective")
    cells = {}
    for cell in _cells():
        ratio = _ratio(docs, cell)
        match = (docs.get((cell[0], cell[1], "flashspec_compiled")) or {}).get(
            "greedy_token_match_compiled"
        )
        cells[_cell_name(cell)] = {
            "speedup_vs_compiled_hf_median": ratio,
            "faster": ratio is not None and ratio > 1,
            "greedy_match_vs_compiled_hf": (
                [match.get("prompts_matched"), match.get("n_prompts")]
                if isinstance(match, dict)
                else None
            ),
        }
    faster = sum(1 for value in cells.values() if value["faster"])
    gpu = _gpu(docs)
    if problems:
        verdict = "invalid run: no verdict"
    elif faster == len(cells):
        verdict = f"faster than compiled HF on {gpu}"
    else:
        verdict = f"faster in {faster} of {len(cells)} cells on {gpu}"
    return {
        "gpu": gpu,
        "valid": not problems,
        "problems": problems,
        "cells": cells,
        "faster_cells": faster,
        "verdict": verdict,
    }


def spread(colab_root: Path = COLAB_ROOT) -> dict[str, Any]:
    """S: the largest compiled-HF rel between any two Colab T4 bundles in any cell."""
    runs = {commit: load_run(colab_root / commit) for commit in SPREAD_BUNDLES}
    pairs: list[dict[str, Any]] = []
    for cell in _cells():
        method = _compiled_hf(cell[1])
        keyed = {commit: docs.get((cell[0], cell[1], method)) for commit, docs in runs.items()}
        if any(doc is None for doc in keyed.values()):
            raise ValueError(f"a spread bundle lacks {cell} {method}")
        prompts = {json.dumps(doc.get("prompt_ids")) for doc in keyed.values() if doc}
        lengths = {
            (doc.get("decoding") or {}).get("max_new_tokens") for doc in keyed.values() if doc
        }
        if len(prompts) != 1 or len(lengths) != 1:
            raise ValueError(f"spread bundles differ in prompts or lengths for {cell}")
        commits = list(SPREAD_BUNDLES)
        for index, first in enumerate(commits):
            for second in commits[index + 1 :]:
                x = _tps(runs[first], cell, method)
                y = _tps(runs[second], cell, method)
                if x is None or y is None:
                    raise ValueError(f"no tokens_per_second_median for {cell} {method}")
                pairs.append({"cell": _cell_name(cell), "pair": [first, second], "rel": rel(x, y)})
    largest = max(pairs, key=lambda row: row["rel"])
    return {"S": largest["rel"], "at": largest, "pairs": pairs}


def _identity(run: Docs, reference: Docs, cell: Cell, method: str) -> list[int] | None:
    ours = (run.get((cell[0], cell[1], method)) or {}).get("outputs") or {}
    theirs = (reference.get((cell[0], cell[1], method)) or {}).get("outputs") or {}
    if not ours or not theirs:
        return None
    by_id = {entry.get("prompt_id"): entry.get("sha256") for entry in theirs.get("prompts", [])}
    same = sum(
        1
        for entry in ours.get("prompts", [])
        if by_id.get(entry.get("prompt_id")) == entry.get("sha256")
    )
    return [same, len(ours.get("prompts", []))]


def rule_b(run: Docs, reference: Docs, s: float) -> dict[str, Any]:
    """Rule B: is a Modal T4 control consistent with the Colab 0.3.0 bundle."""
    cells = {}
    consistent = True
    for cell in _cells():
        hf = _compiled_hf(cell[1])
        row: dict[str, Any] = {}
        for method in ("flashspec_compiled", hf):
            x, y = _tps(run, cell, method), _tps(reference, cell, method)
            value = rel(x, y) if x is not None and y is not None else None
            row[f"rel_{method}"] = value
            consistent = consistent and value is not None and value <= s
        ours, theirs = _ratio(run, cell), _ratio(reference, cell)
        same_side = ours is not None and theirs is not None and (ours > 1) == (theirs > 1)
        row["rule_a_ratio"] = [ours, theirs]
        row["same_side_of_1"] = same_side
        consistent = consistent and same_side
        row["identical_outputs"] = {
            method: _identity(run, reference, cell, method) for method in METHODS[cell[1]]
        }
        cells[_cell_name(cell)] = row
    return {"S": s, "consistent": consistent, "cells": cells}


def run_to_run(first: Docs, second: Docs) -> dict[str, Any]:
    """Per cell, rel between two runs of one config, for the Rule B quantities."""
    cells = {}
    for cell in _cells():
        row: dict[str, Any] = {}
        for method in ("flashspec_compiled", _compiled_hf(cell[1])):
            x, y = _tps(first, cell, method), _tps(second, cell, method)
            row[f"rel_{method}"] = rel(x, y) if x is not None and y is not None else None
        x, y = _ratio(first, cell), _ratio(second, cell)
        row["rel_rule_a_ratio"] = rel(x, y) if x is not None and y is not None else None
        cells[_cell_name(cell)] = row
    values = [value for row in cells.values() for value in row.values() if value is not None]
    identical = {
        _cell_name(cell): {
            method: _identity(first, second, cell, method) for method in METHODS[cell[1]]
        }
        for cell in _cells()
    }
    return {
        "cells": cells,
        "largest": max(values) if values else None,
        "identical_outputs": identical,
    }


def cross_gpu(baseline: Docs, other: Docs) -> dict[str, Any]:
    """Per cell and method, tokens_per_second_median over the Modal T4 baseline's."""
    cells = {}
    for cell in _cells():
        row = {}
        for method in METHODS[cell[1]]:
            x, y = _tps(other, cell, method), _tps(baseline, cell, method)
            row[method] = x / y if x is not None and y else None
        cells[_cell_name(cell)] = row
    return {"gpu": _gpu(other), "baseline_gpu": _gpu(baseline), "ratio_to_baseline": cells}


def _run_folders(modal_root: Path) -> dict[str, Path]:
    folders: dict[str, Path] = {}
    for label_dir in sorted(path for path in modal_root.glob("*") if path.is_dir()):
        commits = sorted(path for path in label_dir.glob("*") if path.is_dir())
        if len(commits) > 1:
            raise ValueError(f"{label_dir} holds more than one commit: {commits}")
        if commits:
            folders[label_dir.name] = commits[0]
    return folders


def _runs(modal_root: Path) -> dict[str, Docs]:
    return {label: load_run(folder) for label, folder in _run_folders(modal_root).items()}


def host(folder: Path) -> dict[str, Any]:
    """Informational: where a run ran, from its ``diagnostics/modal_env.json`` and manifest."""
    path = folder / "diagnostics" / "modal_env.json"
    environment = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    manifest_path = folder / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    modal = environment.get("modal") or {}
    cpu = environment.get("cpu_info") or {}
    smi = (environment.get("nvidia_smi") or [{}])[0]
    return {
        "commit": manifest.get("git_commit"),
        "bundle_seconds": manifest.get("duration_s"),
        "cloud": modal.get("MODAL_CLOUD_PROVIDER"),
        "region": modal.get("MODAL_REGION"),
        "cpu_model": environment.get("cpu_model"),
        "cpu_vendor": cpu.get("vendor_id"),
        "cpu_family": cpu.get("cpu family"),
        "cpu_model_number": cpu.get("model"),
        "cpu_mhz": cpu.get("cpu MHz"),
        "cpu_count": environment.get("cpu_count"),
        "gpu": smi.get("name"),
        "driver": smi.get("driver_version"),
    }


def mean_intervals(docs: Docs) -> dict[str, list[float] | None]:
    """Informational: per cell, the mean per-prompt speedup and its 95% interval."""
    out: dict[str, list[float] | None] = {}
    for cell in _cells():
        plain = "hf_greedy" if cell[1] == "greedy" else "hf_sample"
        doc = docs.get((cell[0], cell[1], "flashspec_compiled")) or {}
        found = mean_speedup_interval(doc, f"speedup_vs_{plain}_compiled")
        out[_cell_name(cell)] = None if found is None else list(found)
    return out


def ratio_of_medians(docs: Docs) -> dict[str, Any]:
    """Informational, outside Rule A: compiled FlashSpec median tok/s over compiled HF's.

    Rule A uses the median of per-prompt ratios. Each cell also says whether
    the two statistics fall on different sides of 1.
    """
    cells = {}
    for cell in _cells():
        flashspec = _tps(docs, cell, "flashspec_compiled")
        baseline = _tps(docs, cell, _compiled_hf(cell[1]))
        of_medians = flashspec / baseline if flashspec is not None and baseline else None
        median_of_ratios = _ratio(docs, cell)
        cells[_cell_name(cell)] = {
            "ratio_of_medians": of_medians,
            "median_of_ratios": median_of_ratios,
            "flashspec_compiled_tps_median": flashspec,
            "compiled_hf_tps_median": baseline,
            "disagree": (
                of_medians is not None
                and median_of_ratios is not None
                and (of_medians > 1) != (median_of_ratios > 1)
            ),
        }
    return cells


def setup(docs: Docs) -> dict[str, list[Any]]:
    """Informational: the run's prompt counts, new-token budgets and resolved strategies."""
    return {
        "n_samples": sorted({int(doc["n_samples"]) for doc in docs.values() if "n_samples" in doc}),
        "max_new_tokens": sorted(
            {
                int(doc["decoding"]["max_new_tokens"])
                for doc in docs.values()
                if "max_new_tokens" in (doc.get("decoding") or {})
            }
        ),
        "strategy": sorted(
            {
                str(doc["drafter_strategy"]["resolved"])
                for doc in docs.values()
                if "resolved" in (doc.get("drafter_strategy") or {})
            }
        ),
    }


HOST_FIELDS = (
    "cloud",
    "region",
    "cpu_vendor",
    "cpu_family",
    "cpu_model_number",
    "cpu_mhz",
    "cpu_count",
)


def hosts_distinct(hosts: dict[str, dict[str, Any]], labels: list[str]) -> bool:
    """Whether every run's recorded host fields differ (a run with no record never matches)."""
    keys = [tuple(hosts.get(label, {}).get(field) for field in HOST_FIELDS) for label in labels]
    known = [key for key in keys if any(value is not None for value in key)]
    return len(known) == len(labels) and len(set(known)) == len(known)


def _joined(values: list[Any]) -> str:
    return " or ".join(str(value) for value in values) if values else "an unrecorded number of"


def evaluate(modal_root: Path = MODAL_ROOT, colab_root: Path = COLAB_ROOT) -> dict[str, Any]:
    """Every rule over every ingested run; runs not ingested yet are listed as pending."""
    folders = _run_folders(modal_root)
    runs = {label: load_run(folder) for label, folder in folders.items()}
    s = spread(colab_root)
    reference = load_run(colab_root / COLAB_REFERENCE)
    report: dict[str, Any] = {
        "spread": s,
        "rule_a": {label: rule_a(docs) for label, docs in runs.items()},
        "rule_b": {
            label: rule_b(runs[label], reference, s["S"]) for label in CONTROLS if label in runs
        },
        "run_to_run": (
            run_to_run(runs[CONTROLS[0]], runs[CONTROLS[1]])
            if all(label in runs for label in CONTROLS)
            else None
        ),
        "cross_gpu": {
            label: cross_gpu(runs[BASELINE], runs[label])
            for label in OTHERS
            if label in runs and BASELINE in runs
        },
        "pending": [label for label in (*CONTROLS, *OTHERS) if label not in runs],
        "informational": {
            "ratio_of_medians": {label: ratio_of_medians(docs) for label, docs in runs.items()},
            "mean_speedup_intervals": {label: mean_intervals(docs) for label, docs in runs.items()},
            "cross_gpu_vs_t4_control_2": {
                label: cross_gpu(runs[INFO_BASELINE], runs[label])
                for label in OTHERS
                if label in runs and INFO_BASELINE in runs
            },
            "hosts": {label: host(folder) for label, folder in folders.items()},
            "setup": {label: setup(docs) for label, docs in runs.items()},
        },
    }
    return report


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    return repr(value) if isinstance(value, float) else str(value)


def render(report: dict[str, Any]) -> str:
    """Markdown view of :func:`evaluate`'s report; values unrounded."""
    s = report["spread"]
    lines = [
        f"S (largest compiled-HF rel among Colab T4 bundles {', '.join(SPREAD_BUNDLES)}): "
        f"{_fmt(s['S'])} ({s['at']['cell']}, {' vs '.join(s['at']['pair'])})",
        "",
        "## Rule A",
        "",
        "| run | GPU | verdict | " + " | ".join(_cell_name(cell) for cell in _cells()) + " |",
        "|" + "---|" * (3 + len(_cells())),
    ]
    for label, result in report["rule_a"].items():
        ratios = [
            _fmt(result["cells"][_cell_name(cell)]["speedup_vs_compiled_hf_median"])
            for cell in _cells()
        ]
        lines.append(
            f"| {label} | {result['gpu']} | {result['verdict']} | " + " | ".join(ratios) + " |"
        )
        for problem in result["problems"]:
            lines.append(f"- {label}: {problem}")
    lines += ["", "## Rule B (Modal T4 against Colab 3c43e08)", ""]
    for label, result in report["rule_b"].items():
        lines.append(f"- {label}: consistent = {result['consistent']} (S = {_fmt(result['S'])})")
        for name, row in result["cells"].items():
            lines.append(f"  - {name}: " + json.dumps(row, default=str))
    if report["run_to_run"] is not None:
        rtr = report["run_to_run"]
        lines += [
            "",
            "## Run-to-run on Modal T4",
            "",
            f"Largest rel {_fmt(rtr['largest'])} next to S = {_fmt(s['S'])}",
        ]
        for name, row in rtr["cells"].items():
            lines.append(f"- {name}: " + json.dumps(row))
    if report["cross_gpu"]:
        lines += ["", f"## Cross-GPU, tok/s median over {BASELINE}", ""]
        for label, result in report["cross_gpu"].items():
            lines.append(f"- {label} ({result['gpu']} over {result['baseline_gpu']}):")
            for name, row in result["ratio_to_baseline"].items():
                lines.append(f"  - {name}: " + json.dumps(row))
    info = report.get("informational") or {}
    if info.get("ratio_of_medians"):
        lines += [
            "",
            "## Informational: ratio of medians (not part of Rule A)",
            "",
            "Each cell: ratio of median tok/s (compiled FlashSpec over compiled HF); "
            "`!` marks a cell where it and Rule A's median of per-prompt ratios fall on "
            "different sides of 1.",
            "",
            "| run | " + " | ".join(_cell_name(cell) for cell in _cells()) + " |",
            "|" + "---|" * (1 + len(_cells())),
        ]
        for label, cells in info["ratio_of_medians"].items():
            values = [
                _fmt(cells[_cell_name(c)]["ratio_of_medians"])
                + (" !" if cells[_cell_name(c)]["disagree"] else "")
                for c in _cells()
            ]
            lines.append(f"| {label} | " + " | ".join(values) + " |")
    if info.get("cross_gpu_vs_t4_control_2"):
        lines += ["", f"## Informational: cross-GPU over {INFO_BASELINE}", ""]
        for label, result in info["cross_gpu_vs_t4_control_2"].items():
            lines.append(f"- {label} ({result['gpu']} over {result['baseline_gpu']}):")
            for name, row in result["ratio_to_baseline"].items():
                lines.append(f"  - {name}: " + json.dumps(row))
    if info.get("hosts"):
        lines += ["", "## Informational: hosts", ""]
        for label, row in info["hosts"].items():
            lines.append(f"- {label}: " + json.dumps(row))
    if report["pending"]:
        lines += ["", "Pending (not ingested): " + ", ".join(report["pending"])]
    notes = reader_notes(report)
    return "\n".join(lines) + "\n" + ("\n" + notes if notes else "")


def _g(value: float | None) -> str:
    """Format one stored value to :data:`SIG` significant figures (display only)."""
    if value is None:
        return "n/a"
    text = f"{value:#.{SIG}g}"  # keep trailing zeros: 3.00, 1.10
    return text.rstrip(".")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{_g(100 * value)}%"


def _span(values: list[float]) -> str:
    """``low–high`` of stored values, or one value when they round the same."""
    if not values:
        return "n/a"
    low, high = _g(min(values)), _g(max(values))
    return low if low == high else f"{low}–{high}"


def _host_text(row: dict[str, Any]) -> str:
    cloud = str(row.get("cloud") or "")
    cloud = cloud.removeprefix("CLOUD_PROVIDER_")
    cloud = "cloud not reported" if cloud in ("", "UNSPECIFIED") else cloud
    mhz = row.get("cpu_mhz")
    try:
        clock = f"{float(str(mhz)):.0f} MHz" if mhz is not None else "MHz not reported"
    except ValueError:
        clock = f"{mhz} MHz"
    return (
        f"{cloud}, {row.get('region') or 'region not reported'}; "
        f"{row.get('cpu_vendor') or '?'} family {row.get('cpu_family') or '?'} "
        f"model {row.get('cpu_model_number') or '?'}, {clock}, {row.get('cpu_count') or '?'} CPUs"
    )


def _sum_identity(rows: list[list[int] | None]) -> tuple[int, int]:
    present = [row for row in rows if row is not None]
    return sum(row[0] for row in present), sum(row[1] for row in present)


def _context(report: dict[str, Any]) -> dict[str, Any] | None:
    """Values the README block and the report's reader notes share, all from the report."""
    info = report.get("informational") or {}
    hosts = info.get("hosts") or {}
    labels = [label for label in (*CONTROLS, *OTHERS) if label in report["rule_a"]]
    if not labels:
        return None
    setups = info.get("setup") or {}

    def _union(key: str) -> list[Any]:
        return sorted({x for label in labels for x in setups.get(label, {}).get(key, [])})

    n_runs = {
        gpu: sum(1 for label in labels if report["rule_a"][label]["gpu"] == gpu)
        for gpu in sorted(
            {str(report["rule_a"][label]["gpu"]) for label in labels},
            key=lambda gpu: (-sum(1 for x in labels if report["rule_a"][x]["gpu"] == gpu), gpu),
        )
    }
    parts = [f"{count} run{'s' if count > 1 else ''} on {gpu}" for gpu, count in n_runs.items()]
    per_gpu = (", ".join(parts[:-1]) + " and " + parts[-1]) if len(parts) > 1 else parts[0]
    return {
        "info": info,
        "hosts": hosts,
        "labels": labels,
        "commits": sorted({str(hosts.get(label, {}).get("commit")) for label in labels}),
        "prompts": _joined(_union("n_samples")),
        "new_tokens": _joined(_union("max_new_tokens")),
        "strategies": _union("strategy"),
        "per_gpu": per_gpu,
        "distinct": hosts_distinct(hosts, labels),
        "s_value": report["spread"]["S"],
    }


def _cloud_region(row: dict[str, Any]) -> str:
    cloud = str(row.get("cloud") or "").removeprefix("CLOUD_PROVIDER_")
    cloud = "not reported" if cloud in ("", "UNSPECIFIED") else cloud
    return f"{cloud}, {row.get('region') or 'region not reported'}"


def _cpu_family(row: dict[str, Any]) -> str:
    return (
        f"{row.get('cpu_vendor') or '?'} family {row.get('cpu_family') or '?'} "
        f"model {row.get('cpu_model_number') or '?'}, {row.get('cpu_count') or '?'} CPUs"
    )


def _mhz(row: dict[str, Any]) -> str:
    mhz = row.get("cpu_mhz")
    if mhz is None:
        return "not reported"
    try:
        return f"{float(str(mhz)):.0f}"
    except ValueError:
        return str(mhz)


def _interval_note(intervals: dict[str, Any], labels: list[str]) -> list[str]:
    """One paragraph naming the cells whose 95% interval includes 1."""
    known = [
        (label, name, value)
        for label in labels
        for name, value in (intervals.get(label) or {}).items()
        if value is not None
    ]
    if not known:
        return []
    unclear = [
        f"{label} {name} ({low:.2f} to {high:.2f})"
        for label, name, (_, low, high) in known
        if low <= 1 <= high
    ]
    text = "The 95% t-interval of the mean per-prompt speedup "
    if unclear:
        text += (
            f"includes 1 in {len(unclear)} of {len(known)} cells, which therefore show no clear "
            f"difference: {'; '.join(unclear)}."
        )
    else:
        text += f"excludes 1 in all {len(known)} cells."
    return ["", text]


def render_summary(report: dict[str, Any], figure: dict[str, Any] | None = None) -> str:
    """README block: a short lead, the Rule A table, hosts, Rule B and the figure.

    Every number is the report's, at :data:`SIG` significant figures. The rest
    (Rule B per cell, run-to-run, output identity, cross-GPU ratios) is in
    ``report.md``, which the block links. ``figure`` is
    :func:`scripts.modal_figure.figure_data`; when given, the block shows the
    figure with its generated caption.
    """
    ctx = _context(report)
    if ctx is None:
        return "No Modal run has been ingested yet.\n"
    info, hosts, labels = ctx["info"], ctx["hosts"], ctx["labels"]
    of_medians = info.get("ratio_of_medians") or {}
    strategy = (
        ", ".join(f"`{x}`" for x in ctx["strategies"])
        if ctx["strategies"]
        else "an unrecorded strategy"
    )
    hosts_clause = (
        "each landed on a different host"
        if ctx["distinct"]
        else "the recorded host fields do not differ for every run"
    )
    lines = [
        "The 0.3.0 release config ran unchanged on Modal at git "
        + ", ".join(f"`{commit}`" for commit in ctx["commits"])
        + f": {ctx['per_gpu']}, with the decision rules written into "
        f"[the configs]({_BLOB}/benchmarks/configs/qwen_modal_t4_control.yaml) before any run. "
        f"Each is a single run of {ctx['prompts']} prompts per set ({ctx['new_tokens']} new "
        f"tokens, {strategy}), and {hosts_clause}, so none is a general result for its GPU, and "
        "at batch 1 a difference between GPUs is also a difference between hosts. Each cell is "
        "the median of per-prompt speedups of compiled FlashSpec over compiled HuggingFace "
        "`generate` (Rule A), with the ratio of median "
        f"throughputs in brackets, rounded to {SIG} significant figures.",
        "",
        "| run (GPU) | " + " | ".join(_cell_name(cell) for cell in _cells()) + " |",
        "|" + "---|" * (1 + len(_cells())),
    ]
    disagreements = []
    for label in labels:
        result = report["rule_a"][label]
        cells = []
        for cell in _cells():
            name = _cell_name(cell)
            row = (of_medians.get(label) or {}).get(name) or {}
            cells.append(
                f"{_g(result['cells'][name]['speedup_vs_compiled_hf_median'])} "
                f"({_g(row.get('ratio_of_medians'))})"
            )
            if row.get("disagree"):
                disagreements.append((label, name, row))
        invalid = "" if result["valid"] else ", invalid run"
        lines.append(f"| {label} ({result['gpu']}{invalid}) | " + " | ".join(cells) + " |")
    lines += _interval_note(info.get("mean_speedup_intervals") or {}, labels)
    lines += [
        "",
        "Hosts (the sandbox masks the CPU model name):",
        "",
        "| run | cloud and region | CPU family | MHz |",
        "|---|---|---|---|",
        *(
            f"| {label} | {_cloud_region(hosts.get(label) or {})} | "
            f"{_cpu_family(hosts.get(label) or {})} | {_mhz(hosts.get(label) or {})} |"
            for label in labels
        ),
        "",
    ]
    for label, name, row in disagreements:
        lines += [
            f"In {label}, {name}, the two statistics disagree: the median of per-prompt ratios "
            f"is {_g(row['median_of_ratios'])}, but the median throughputs are "
            f"{_g(row['flashspec_compiled_tps_median'])} tok/s for compiled FlashSpec and "
            f"{_g(row['compiled_hf_tps_median'])} tok/s for compiled HF (ratio "
            f"{_g(row['ratio_of_medians'])}), so that cell is not evidence either way.",
            "",
        ]
    rule_b = report.get("rule_b") or {}
    if rule_b:
        failed = [label for label, result in rule_b.items() if not result["consistent"]]
        values = _rule_b_values(rule_b)
        above = sum(1 for value in values if value > ctx["s_value"])
        if failed:
            lines.append(
                f"**Rule B failed**: {len(failed)} of {len(rule_b)} Modal T4 runs did not "
                f"reproduce the Colab run (`{COLAB_REFERENCE}`) within S = {_pct(ctx['s_value'])}, "
                f"the largest compiled-HF difference between earlier Colab T4 sessions ({above} of "
                f"{len(values)} median-throughput differences exceed it). So the Modal rows are "
                "not comparable with the Colab T4 table above, and GPUs are compared only within "
                "Modal."
            )
        else:
            lines.append(
                f"Rule B held: every Modal T4 run reproduced the Colab run (`{COLAB_REFERENCE}`) "
                f"within S = {_pct(ctx['s_value'])}, the largest compiled-HF difference between "
                "earlier Colab T4 sessions. The Modal T4 rows can be read next to the Colab T4 "
                "table above."
            )
        lines.append("")
    if figure is not None:
        from scripts.modal_figure import markdown

        lines.append(markdown(figure))
    lines.append(
        "Everything else (Rule B per cell, run-to-run spread, output identity with the Colab "
        "run, cross-GPU throughput ratios, full-precision values) is in "
        f"[report.md]({_BLOB}/benchmarks/results/gpu_modal/report.md)."
    )
    return "\n".join(lines) + "\n"


def _rule_b_values(rule_b: dict[str, Any]) -> list[float]:
    """Every relative median-throughput difference Rule B compared with S."""
    return [
        value
        for result in rule_b.values()
        for row in result["cells"].values()
        for key, value in row.items()
        if key in ("rel_flashspec_compiled", "rel_hf_greedy_compiled", "rel_hf_sample_compiled")
        and value is not None
    ]


def reader_notes(report: dict[str, Any]) -> str:
    """Plain-language notes for ``report.md``: what the README block leaves out."""
    ctx = _context(report)
    if ctx is None:
        return ""
    info, hosts = ctx["info"], ctx["hosts"]
    s_value, per_gpu, prompts, distinct = (
        ctx["s_value"],
        ctx["per_gpu"],
        ctx["prompts"],
        ctx["distinct"],
    )
    lines: list[str] = [
        "## Summary (rounded to " + str(SIG) + " significant figures)",
        "",
    ]
    rule_b = report.get("rule_b") or {}
    if rule_b:
        failed = [label for label, result in rule_b.items() if not result["consistent"]]
        flashspec_rel = [
            row["rel_flashspec_compiled"]
            for result in rule_b.values()
            for row in result["cells"].values()
            if row.get("rel_flashspec_compiled") is not None
        ]
        hf_rel = [
            value
            for result in rule_b.values()
            for row in result["cells"].values()
            for key, value in row.items()
            if key in ("rel_hf_greedy_compiled", "rel_hf_sample_compiled") and value is not None
        ]
        above = sum(1 for value in [*flashspec_rel, *hf_rel] if value > s_value)
        verdict = (
            f"**Rule B failed** for {len(failed)} of {len(rule_b)} Modal T4 runs"
            if failed
            else f"Rule B held for all {len(rule_b)} Modal T4 runs"
        )
        lines.append(
            f"{verdict}. Rule B asked whether a Modal T4 reproduces the Colab 0.3.0 run "
            f"(`{COLAB_REFERENCE}`) within S = {_pct(s_value)}, the largest compiled-HF "
            "difference between earlier Colab T4 sessions. Median throughput differed from "
            f"`{COLAB_REFERENCE}` by {_span([100 * v for v in flashspec_rel])}% for compiled "
            f"FlashSpec and {_span([100 * v for v in hf_rel])}% for compiled HF (relative "
            f"difference, |x − y| / min(x, y)); {above} of {len(flashspec_rel) + len(hf_rel)} "
            "values exceed S."
        )
        lines.append("")
        rtr = report.get("run_to_run")
        if rtr is not None:
            ratio_rel = [
                row["rel_rule_a_ratio"]
                for row in rtr["cells"].values()
                if row.get("rel_rule_a_ratio") is not None
            ]
            same, total = _sum_identity(
                [value for row in rtr["identical_outputs"].values() for value in row.values()]
            )
            clocks = " and ".join(
                f"{label} ({_host_text(hosts.get(label) or {})})"
                for label in CONTROLS
                if label in hosts
            )
            largest_ratio = _pct(max(ratio_rel)) if ratio_rel else "n/a"
            lines.append(
                f"The two Modal T4 runs differed from each other in median throughput by up to "
                f"{_pct(rtr['largest'])}: {clocks}. Their Rule A ratios differed by at most "
                f"{largest_ratio}, and {same} of {total} prompt outputs were identical between "
                "them."
            )
            lines.append("")
        lines.append(
            "What that means: the Modal T4 numbers are not interchangeable with the Colab T4 "
            "tables in the README, and on Modal the host varies more from run to run than the "
            "Colab sessions did. GPUs are compared only within Modal, and each comparison is of a "
            "container (GPU and host CPU together), not of the GPU alone."
        )
        lines.append("")
        greedy = [
            value
            for result in rule_b.values()
            for name, row in result["cells"].items()
            if "greedy" in name
            for value in row["identical_outputs"].values()
        ]
        sampled_fs = [
            row["identical_outputs"].get(method)
            for result in rule_b.values()
            for name, row in result["cells"].items()
            if "greedy" not in name
            for method in ("flashspec_ucb", "flashspec_compiled")
        ]
        sampled_hf = [
            value
            for result in rule_b.values()
            for name, row in result["cells"].items()
            if "greedy" not in name
            for method, value in row["identical_outputs"].items()
            if method.startswith("hf_")
        ]
        g_same, g_total = _sum_identity(greedy)
        f_same, f_total = _sum_identity(sampled_fs)
        h_same, h_total = _sum_identity(sampled_hf)
        lines.append(
            f"Output identity with `{COLAB_REFERENCE}` over both Modal T4 runs: greedy "
            f"{g_same}/{g_total} prompts for every method, FlashSpec at T = 0.7 "
            f"{f_same}/{f_total}, HuggingFace at T = 0.7 {h_same}/{h_total}. The cause of the "
            "HuggingFace sampled difference is not identified: the harness code is unchanged "
            f"between `{COLAB_REFERENCE}` and the measured commit, and the prompts, generation "
            "settings and method order recorded in the JSONs are the same."
        )
        lines.append("")
    cross = report.get("cross_gpu") or {}
    cross_info = info.get("cross_gpu_vs_t4_control_2") or {}
    if cross:
        lines += [
            f"Median throughput over the Modal T4, as ranges across the four cells and both T4 "
            f"runs as baseline (`{BASELINE}` is the pre-registered one, `{INFO_BASELINE}` is "
            "shown because the hosts differed). Each ratio compares one container with "
            "another, so at batch 1 it is partly a host-CPU comparison.",
            "",
            "| run | GPU | compiled FlashSpec | compiled HF | eager HF |",
            "|---|---|---|---|---|",
        ]
        groups = {
            "compiled FlashSpec": ("flashspec_compiled",),
            "compiled HF": ("hf_greedy_compiled", "hf_sample_compiled"),
            "eager HF": ("hf_greedy", "hf_sample"),
        }
        for label in OTHERS:
            if label not in cross:
                continue
            blocks = [cross[label]] + ([cross_info[label]] if label in cross_info else [])
            spans = []
            for methods in groups.values():
                values = [
                    value
                    for block in blocks
                    for row in block["ratio_to_baseline"].values()
                    for method, value in row.items()
                    if method in methods and value is not None
                ]
                spans.append(_span(values) + "×")
            lines.append(f"| {label} | {cross[label]['gpu']} | " + " | ".join(spans) + " |")
        lines.append("")
    lines += [
        f"Caveats: {per_gpu}; {prompts} prompts per set; "
        + (
            "every run on a different host with the CPU model masked"
            if distinct
            else "hosts not shown to differ for every run, CPU model masked"
        )
        + "; one model pair at batch 1. These rows do not show that FlashSpec is faster "
        "than compiled HuggingFace on any of these GPUs in general, and the Llama-3-8B H100 "
        "figures elsewhere in the docs remain design targets.",
    ]
    return "\n".join(lines) + "\n"


def write_readme(
    report: dict[str, Any], readme: Path = README, figure: dict[str, Any] | None = None
) -> None:
    """Replace the README block between the ``modal-gpus`` markers with the summary."""
    text = readme.read_text(encoding="utf-8")
    readme.write_text(
        _replace_block(text, render_summary(report, figure), SUMMARY_BEGIN, SUMMARY_END),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modal-root", type=Path, default=MODAL_ROOT)
    parser.add_argument("--colab-root", type=Path, default=COLAB_ROOT)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    parser.add_argument("--readme", action="store_true", help="regenerate the README block")
    args = parser.parse_args(argv)
    report = evaluate(args.modal_root, args.colab_root)
    text = render(report)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.write_text(text, encoding="utf-8")
    if args.readme:
        from scripts.modal_figure import figure_data

        write_readme(report, figure=figure_data(args.modal_root, args.colab_root))
        print(f"Regenerated the modal-gpus block in {README}")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

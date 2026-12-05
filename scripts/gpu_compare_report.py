"""Apply the pre-registered Modal GPU rules to the stored result JSONs.

Usage::

    python scripts/gpu_compare_report.py                  # markdown to stdout
    python scripts/gpu_compare_report.py --json report.json

The rules are written in ``benchmarks/configs/qwen_modal_t4_control.yaml``
(Rules A and B, run-to-run, cross-GPU) and repeated in the A100 and H100
configs. This script reads ``benchmarks/results/gpu_modal/<label>/<commit>/``
(``scripts/ingest_modal_bundle.py``) and the Colab T4 bundles under
``benchmarks/results/gpu/``. It prints stored values and ratios of stored
values; it never edits a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

MODAL_ROOT = Path("benchmarks/results/gpu_modal")
COLAB_ROOT = Path("benchmarks/results/gpu")
#: The 0.3.0 release run on a Colab T4.
COLAB_REFERENCE = "3c43e08"
#: Colab T4 bundles that ran the compiled HF baselines on the same prompts.
SPREAD_BUNDLES = ("52993e4", "8d036d7", "3c43e08")
CONTROLS = ("t4-control-1", "t4-control-2")
BASELINE = "t4-control-1"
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
    "cross_gpu",
    "evaluate",
    "load_run",
    "main",
    "rel",
    "render",
    "rule_a",
    "rule_b",
    "run_to_run",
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
    return {"cells": cells, "largest": max(values) if values else None}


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


def _runs(modal_root: Path) -> dict[str, Docs]:
    runs: dict[str, Docs] = {}
    for label_dir in sorted(path for path in modal_root.glob("*") if path.is_dir()):
        commits = sorted(path for path in label_dir.glob("*") if path.is_dir())
        if len(commits) > 1:
            raise ValueError(f"{label_dir} holds more than one commit: {commits}")
        if commits:
            runs[label_dir.name] = load_run(commits[0])
    return runs


def evaluate(modal_root: Path = MODAL_ROOT, colab_root: Path = COLAB_ROOT) -> dict[str, Any]:
    """Every rule over every ingested run; runs not ingested yet are listed as pending."""
    runs = _runs(modal_root)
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
    if report["pending"]:
        lines += ["", "Pending (not ingested): " + ", ".join(report["pending"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modal-root", type=Path, default=MODAL_ROOT)
    parser.add_argument("--colab-root", type=Path, default=COLAB_ROOT)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    report = evaluate(args.modal_root, args.colab_root)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

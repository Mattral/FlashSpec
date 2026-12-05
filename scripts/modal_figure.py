"""Draw the README figure for the Modal runs from the stored result JSONs.

    python scripts/modal_figure.py

Two panels, one point or bar per run and cell, for the Colab T4 bundle
``3c43e08`` and every ingested Modal run:

- left: compiled FlashSpec against compiled HuggingFace ``generate``. The
  filled dot is the stored ``speedup_vs_hf_{greedy|sample}_compiled_median``
  (median of per-prompt ratios, the Rule A statistic); the open diamond beside
  it is the ratio of the two stored ``tokens_per_second_median`` values
  (informational, outside Rule A). A dashed line marks 1.
- right: compiled FlashSpec ``metrics.tokens_per_second_median``.

Nothing is typed by hand and no value is printed on the chart; the values are
in the README tables and in ``benchmarks/results/gpu_modal/report.json``.

Writes ``docs/images/modal_gpus.png``. The PNG carries a SHA-256 of the
plotted data in a text chunk, so a test can tell whether the committed image
is stale without drawing it (see :func:`png_text`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

from scripts.gpu_compare_report import (
    COLAB_REFERENCE,
    COLAB_ROOT,
    HOST_FIELDS,
    MODAL_ROOT,
    _cell_name,
    _cells,
    _gpu,
    _ratio,
    _run_folders,
    evaluate,
    host,
    hosts_distinct,
    load_run,
    ratio_of_medians,
)

__all__ = [
    "DIGEST_KEY",
    "FIGURE",
    "RAW_URL",
    "caption",
    "data_digest",
    "figure_data",
    "main",
    "markdown",
    "png_text",
    "render",
]

FIGURE = Path("docs/images/modal_gpus.png")
RAW_URL = f"https://raw.githubusercontent.com/Mattral/FlashSpec/main/{FIGURE.as_posix()}"
DIGEST_KEY = "flashspec-figure-data-sha256"

#: Run colours, one per run in plot order (Colab T4, t4-control-1, t4-control-2,
#: a100, h100): the reference categorical palette's slots 1, 2, 3, 7 and 5. Slot 4
#: (yellow) sat too close to t4-control-1's orange, so the A100 takes violet.
_COLOURS = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac")
_MODAL_ORDER = ("t4-control-1", "t4-control-2", "a100", "h100")
_CELL_LABELS = {
    "humaneval greedy": "HumanEval\ngreedy",
    "humaneval T=0.7": "HumanEval\nT=0.7",
    "mt_bench greedy": "MT-Bench\ngreedy",
    "mt_bench T=0.7": "MT-Bench\nT=0.7",
}
_SURFACE = "#fcfcfb"
_TEXT = "#0b0b0b"
_TEXT_2 = "#52514e"
_GRID = "#e4e3df"


def _samples(docs: dict[Any, dict[str, Any]]) -> list[int]:
    return sorted({int(doc["n_samples"]) for doc in docs.values() if "n_samples" in doc})


def figure_data(modal_root: Path = MODAL_ROOT, colab_root: Path = COLAB_ROOT) -> dict[str, Any]:
    """Every plotted value, read from the stored JSONs, in plot order."""
    sources: list[tuple[str, str, Path, dict[str, Any] | None]] = [
        (f"Colab T4 ({COLAB_REFERENCE})", "colab", colab_root / COLAB_REFERENCE, None)
    ]
    folders = _run_folders(modal_root)
    for label in _MODAL_ORDER:
        if label in folders:
            sources.append((label, "modal", folders[label], host(folders[label])))
    runs: list[dict[str, Any]] = []
    for label, source, folder, host_record in sources:
        docs = load_run(folder)
        informational = ratio_of_medians(docs)
        cells = {}
        for cell in _cells():
            name = _cell_name(cell)
            cells[name] = {
                "median_of_ratios": _ratio(docs, cell),
                "ratio_of_medians": informational[name]["ratio_of_medians"],
                "flashspec_compiled_tps_median": informational[name][
                    "flashspec_compiled_tps_median"
                ],
            }
        commits = sorted({str(doc.get("git_commit", ""))[:7] for doc in docs.values()})
        runs.append(
            {
                "label": label,
                "source": source,
                "gpu": _gpu(docs),
                "commits": commits,
                "n_samples": _samples(docs),
                "host": None
                if host_record is None
                else [host_record.get(key) for key in HOST_FIELDS],
                "cells": cells,
            }
        )
    modal_labels = [str(run["label"]) for run in runs if run["source"] == "modal"]
    report = evaluate(modal_root, colab_root)
    rule_b = report.get("rule_b") or {}
    return {
        "rule_b_failed": sorted(
            label for label, result in rule_b.items() if not result["consistent"]
        ),
        "runs": runs,
        "n_samples": sorted({n for run in runs for n in run["n_samples"]}),
        "modal_runs": len(modal_labels),
        "modal_hosts_distinct": hosts_distinct(report["informational"]["hosts"], modal_labels),
        "modal_commits": sorted(
            {c for run in runs if run["source"] == "modal" for c in run["commits"]}
        ),
    }


def data_digest(data: dict[str, Any]) -> str:
    """SHA-256 of the plotted data, as embedded in the PNG."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def caption(data: dict[str, Any]) -> str:
    """Build the caveat caption from the data (no number typed by hand)."""
    prompts = " or ".join(str(n) for n in data["n_samples"])
    hosts = (
        "each Modal run landed on a different host (cloud, region and CPU clock differ; "
        "the CPU model is masked)"
        if data["modal_hosts_distinct"]
        else "the Modal runs did not all land on different hosts"
    )
    modal = ", ".join(f"`{c}`" for c in data["modal_commits"])
    return (
        f"Left: compiled FlashSpec over compiled HuggingFace `generate` per cell; the filled dot "
        f"is the median of per-prompt ratios (Rule A), the open diamond beside it the ratio of "
        f"median throughputs (informational), and the dashed line marks 1. Right: compiled "
        f"FlashSpec median tokens per second. Every point is a single run of {prompts} prompts "
        f"per set, and {hosts}, so at batch 1 a difference between GPUs is also a difference "
        f"between hosts. The Colab T4 is bundle `{COLAB_REFERENCE}`; the Modal runs are at "
        f"{modal}."
        + (
            " Rule B failed, so the Colab T4 is shown for reference, not as a baseline for "
            "the Modal runs."
            if data["rule_b_failed"]
            else ""
        )
    )


def _footer(data: dict[str, Any]) -> str:
    prompts = " or ".join(str(n) for n in data["n_samples"])
    hosts = "each on a different host" if data["modal_hosts_distinct"] else "hosts repeat"
    return (
        f"Single runs, {prompts} prompts per set, Modal runs {hosts} (CPU model masked). "
        + (
            "Rule B failed: the Colab T4 is a reference, not a baseline. "
            if data["rule_b_failed"]
            else ""
        )
        + "Not a general GPU result."
    )


def _legend_name(run: dict[str, Any]) -> str:
    if run["source"] == "colab":
        return str(run["label"])
    return f"{run['label']} ({run['gpu']})"


def render(data: dict[str, Any], out: Path = FIGURE) -> None:
    """Draw the two-panel figure to ``out`` (PNG) with the data digest embedded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = data["runs"]
    cells = list(_CELL_LABELS)
    n = len(runs)
    step = 0.15
    offsets = [(index - (n - 1) / 2) * step for index in range(n)]
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 5.4), dpi=150)
    figure.patch.set_facecolor(_SURFACE)
    for axis in (left, right):
        axis.set_facecolor(_SURFACE)
        axis.set_xticks(range(len(cells)))
        axis.set_xticklabels([_CELL_LABELS[c] for c in cells], color=_TEXT, fontsize=9)
        axis.tick_params(axis="x", length=0)
        axis.tick_params(axis="y", colors=_TEXT_2, labelsize=9, length=0)
        axis.grid(axis="y", color=_GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(_GRID)
        axis.set_xlim(-0.5, len(cells) - 0.5)

    values = []
    for run, colour, offset in zip(runs, _COLOURS, offsets, strict=False):
        for x, cell in enumerate(cells):
            point = run["cells"][cell]
            if point["median_of_ratios"] is not None:
                values.append(point["median_of_ratios"])
                left.plot(
                    x + offset - 0.035, point["median_of_ratios"], "o", markersize=7,
                    markerfacecolor=colour, markeredgecolor=_SURFACE, markeredgewidth=1.5,
                    zorder=3,
                )  # fmt: skip
            if point["ratio_of_medians"] is not None:
                values.append(point["ratio_of_medians"])
                left.plot(
                    x + offset + 0.035, point["ratio_of_medians"], "D", markersize=5.5,
                    markerfacecolor=_SURFACE, markeredgecolor=colour, markeredgewidth=1.6,
                    zorder=3,
                )  # fmt: skip
            tps = point["flashspec_compiled_tps_median"]
            if tps is not None:
                right.bar(x + offset, tps, width=step - 0.02, color=colour, linewidth=0, zorder=2)
    low, high = min([*values, 1.0]), max([*values, 1.0])
    pad = (high - low) * 0.08
    left.set_ylim(low - pad, high + pad)
    left.axhline(1.0, color=_TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    left.set_ylabel("compiled FlashSpec / compiled HF generate", color=_TEXT_2, fontsize=9)
    left.set_title("Speedup over compiled HF generate", color=_TEXT, fontsize=10.5, loc="left")
    right.set_ylabel("tokens per second (median)", color=_TEXT_2, fontsize=9)
    right.set_title(
        "Compiled FlashSpec throughput"
        + (" (each on a different host)" if data["modal_hosts_distinct"] else ""),
        color=_TEXT,
        fontsize=10.5,
        loc="left",
    )

    run_handles = [
        Line2D([], [], marker="s", linestyle="", markersize=8, markerfacecolor=c,
               markeredgewidth=0)
        for c in _COLOURS[: len(runs)]
    ]  # fmt: skip
    stat_handles = [
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=_TEXT_2,
               markeredgewidth=0),
        Line2D([], [], marker="D", linestyle="", markersize=5.5, markerfacecolor=_SURFACE,
               markeredgecolor=_TEXT_2, markeredgewidth=1.6),
    ]  # fmt: skip
    common: dict[str, Any] = {
        "loc": "upper center",
        "frameon": False,
        "fontsize": 8.5,
        "labelcolor": _TEXT,
        "handletextpad": 0.4,
        "columnspacing": 1.6,
    }
    figure.legend(
        run_handles,
        [_legend_name(run) for run in runs],
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(runs),
        **common,
    )
    figure.legend(
        stat_handles,
        ["median of per-prompt ratios (Rule A)", "ratio of median tok/s (informational)"],
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        **common,
    )
    figure.text(0.01, 0.015, _footer(data), color=_TEXT_2, fontsize=8.5, ha="left")
    figure.tight_layout(rect=(0, 0.04, 1, 0.91))
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        out, facecolor=_SURFACE, metadata={"Software": None, DIGEST_KEY: data_digest(data)}
    )
    plt.close(figure)


def png_text(path: Path) -> dict[str, str]:
    """Read the PNG's ``tEXt`` chunks without matplotlib or Pillow."""
    blob = path.read_bytes()
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    chunks: dict[str, str] = {}
    offset = 8
    while offset < len(blob):
        (length,) = struct.unpack(">I", blob[offset : offset + 4])
        kind = blob[offset + 4 : offset + 8]
        body = blob[offset + 8 : offset + 8 + length]
        if kind == b"tEXt":
            key, _, value = body.partition(b"\x00")
            chunks[key.decode("latin-1")] = value.decode("latin-1")
        if kind == b"IEND":
            break
        offset += 12 + length
    return chunks


def markdown(data: dict[str, Any]) -> str:
    """Return the README image line and its caption for the generated block."""
    alt = (
        "Two panels. Left: compiled FlashSpec over compiled HuggingFace generate per dataset and "
        "mode, for the Colab T4 and each Modal run, with a dashed line at 1. Right: compiled "
        "FlashSpec median tokens per second for the same runs. The values are in the tables "
        "in this section."
    )
    return f"![{alt}]({RAW_URL})\n\n*{caption(data)}*\n"


def main(argv: list[str] | None = None) -> int:
    """Draw the figure from the stored runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modal-root", type=Path, default=MODAL_ROOT)
    parser.add_argument("--colab-root", type=Path, default=COLAB_ROOT)
    parser.add_argument("--out", type=Path, default=FIGURE)
    args = parser.parse_args(argv)
    render(figure_data(args.modal_root, args.colab_root), args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

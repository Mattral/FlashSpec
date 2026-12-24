"""The pre-registered Modal rules and the Modal bundle ingest.

The committed 0.3.0 Colab bundle (``benchmarks/results/gpu/3c43e08``) is the
fixture: it is copied into ``tmp_path`` and only the copies are edited.
These tests assert relations (a run equals itself, a perturbation crosses
the threshold), never a measured value.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest

from gpu_runs import runner
from scripts import gpu_compare_report as report
from scripts import modal_figure
from scripts.ingest_gpu_bundle import BundleError
from scripts.ingest_modal_bundle import ingest_modal, validate_modal_bundle
from tests.unit.test_gpu_bundle import _TOY_YAML

_COLAB = Path("benchmarks/results/gpu")
_REFERENCE = _COLAB / report.COLAB_REFERENCE


def _copy_run(destination: Path) -> Path:
    shutil.copytree(_REFERENCE, destination)
    return destination


def _edit(folder: Path, method: str, change: Any) -> None:  # noqa: ANN401
    for path in folder.glob(f"results/*_{method}_*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        change(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")


def test_spread_is_the_largest_pairwise_compiled_hf_difference() -> None:
    """S is recomputed from the stored Colab bundles and is the max over its pairs."""
    result = report.spread(_COLAB)
    assert len(result["pairs"]) == 4 * 3
    assert result["S"] == max(row["rel"] for row in result["pairs"])
    assert result["S"] > 0


def test_rel_is_symmetric() -> None:
    """``rel`` uses the smaller value as the denominator."""
    assert report.rel(2.0, 1.0) == report.rel(1.0, 2.0) == 1.0


def test_rule_a_on_the_reference_run() -> None:
    """The 0.3.0 bundle is a valid run: 20 files, compile effective, composite-g6-f2."""
    result = report.rule_a(report.load_run(_REFERENCE))
    assert result["valid"], result["problems"]
    assert len(result["cells"]) == 4
    faster = sum(cell["faster"] for cell in result["cells"].values())
    assert result["faster_cells"] == faster
    assert result["verdict"].startswith(
        "faster than compiled HF" if faster == 4 else f"faster in {faster} of 4"
    )


@pytest.mark.parametrize(
    ("method", "change", "needle"),
    [
        (
            "flashspec_compiled",
            lambda d: d["drafter_strategy"].update(resolved="composite-g4"),
            "strategy",
        ),
        ("flashspec_compiled", lambda d: d["compile"].update(effective=False), "compile"),
        ("hf_greedy_compiled", lambda d: d["compile"].update(effective=False), "compile"),
    ],
)
def test_rule_a_invalid_runs(tmp_path: Path, method: str, change: Any, needle: str) -> None:  # noqa: ANN401
    """A run outside the pre-registered conditions gets no verdict."""
    folder = _copy_run(tmp_path / "run")
    _edit(folder, method, change)
    result = report.rule_a(report.load_run(folder))
    assert not result["valid"]
    assert result["verdict"] == "invalid run: no verdict"
    assert any(needle in problem for problem in result["problems"])


def test_rule_a_missing_file(tmp_path: Path) -> None:
    """A missing result file makes the run invalid."""
    folder = _copy_run(tmp_path / "run")
    next(folder.glob("results/*_hf_assisted_*.json")).unlink()
    assert not report.rule_a(report.load_run(folder))["valid"]


def test_rule_b_reference_is_consistent_with_itself() -> None:
    """Zero difference, same side of 1, every output identical."""
    docs = report.load_run(_REFERENCE)
    result = report.rule_b(docs, docs, report.spread(_COLAB)["S"])
    assert result["consistent"]
    for row in result["cells"].values():
        assert row["rel_flashspec_compiled"] == 0
        for same, total in row["identical_outputs"].values():
            assert same == total


def test_rule_b_detects_a_shift_beyond_s(tmp_path: Path) -> None:
    """Scaling FlashSpec's median beyond S makes the control inconsistent."""
    s = report.spread(_COLAB)["S"]
    folder = _copy_run(tmp_path / "run")

    def scale(doc: dict[str, Any]) -> None:
        doc["metrics"]["tokens_per_second_median"] *= 1 + 2 * s

    _edit(folder, "flashspec_compiled", scale)
    reference = report.load_run(_REFERENCE)
    result = report.rule_b(report.load_run(folder), reference, s)
    assert not result["consistent"]


def test_evaluate_with_some_runs_pending(tmp_path: Path) -> None:
    """Ingested labels are evaluated; the rest are listed as pending."""
    modal = tmp_path / "gpu_modal"
    _copy_run(modal / "t4-control-1" / "abc1234")
    _copy_run(modal / "t4-control-2" / "abc1234")
    _copy_run(modal / "a100" / "abc1234")
    result = report.evaluate(modal, _COLAB)
    assert result["pending"] == ["h100"]
    assert result["run_to_run"]["largest"] == 0
    assert set(result["cross_gpu"]) == {"a100"}
    for row in result["cross_gpu"]["a100"]["ratio_to_baseline"].values():
        assert set(row.values()) == {1.0}
    text = report.render(result)
    assert "Rule A" in text and "Pending (not ingested): h100" in text


def test_evaluate_refuses_two_commits_under_one_label(tmp_path: Path) -> None:
    """One label holds one run."""
    modal = tmp_path / "gpu_modal"
    _copy_run(modal / "a100" / "abc1234")
    _copy_run(modal / "a100" / "def5678")
    with pytest.raises(ValueError, match="more than one commit"):
        report.evaluate(modal, _COLAB)


# ---- ingest ---------------------------------------------------------------------------------


def _head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def _modal_bundle(tmp_path: Path, label: str, *, gpu_seen: str = "Fixture GPU") -> Path:
    """Build a toy CPU bundle relabelled as a pre-registered Modal run (a fixture)."""
    toy = tmp_path / "toy.yaml"
    toy.write_text(_TOY_YAML, encoding="utf-8")
    source, code = runner.build(Path(".").resolve(), str(toy), "local-test", tmp_path / "out")
    assert code == 0
    with zipfile.ZipFile(source) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(members.pop("manifest.json"))
    for name in list(members):
        if name.startswith("results/"):
            doc = json.loads(members[name])
            doc["measurement_kind"] = "end_to_end"
            doc["dataset"] = "mt_bench"
            doc["hardware"] = {**doc["hardware"], "gpu": "Fixture GPU"}
            members[name] = json.dumps(doc).encode()
    environment = json.loads(members["diagnostics/modal_env.json"])
    environment.update(label=label, cuda={"device_name": gpu_seen})
    members["diagnostics/modal_env.json"] = json.dumps(environment).encode()
    config = runner.RUNS[label][0] if label in runner.RUNS else "x.yaml"
    stored = subprocess.run(
        ["git", "show", f"HEAD:{config}"], capture_output=True, check=False
    ).stdout
    manifest["tracked_files_modified"] = False
    manifest["configs"] = [
        {
            "path": config,
            "sha256": hashlib.sha256(stored).hexdigest(),
            "status": "ok",
            "files": [],
        }
    ]
    manifest["files"] = {name: hashlib.sha256(data).hexdigest() for name, data in members.items()}
    path = tmp_path / f"{label}.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def test_modal_bundle_is_accepted_and_unpacked_by_label(tmp_path: Path) -> None:
    """The label names the folder; a second ingest of the same run is refused."""
    bundle = _modal_bundle(tmp_path, "a100")
    label, manifest, _docs = validate_modal_bundle(bundle, base=_head())
    assert label == "a100"
    destination = tmp_path / "gpu_modal"
    written = ingest_modal([bundle], destination=destination, base=_head())
    assert written == [destination / "a100" / str(manifest["git_commit"])]
    assert (written[0] / "diagnostics" / "modal_env.json").is_file()
    with pytest.raises(BundleError, match="never overwritten"):
        ingest_modal([bundle], destination=destination, base=_head())


@pytest.mark.parametrize(
    ("label", "kwargs", "needle"),
    [
        ("not-a-run", {}, "not in RUNS"),
        ("h100", {"gpu_seen": "Other GPU"}, "environment record saw"),
    ],
)
def test_modal_bundle_rejections(
    tmp_path: Path,
    label: str,
    kwargs: dict[str, str],
    needle: str,
) -> None:
    """Unknown labels and GPU mismatches are refused, and nothing is written."""
    bundle = _modal_bundle(tmp_path, label, **kwargs)
    destination = tmp_path / "gpu_modal"
    with pytest.raises(BundleError, match=needle):
        ingest_modal([bundle], destination=destination, base=_head())
    assert not destination.exists()


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    """A dry run returns the target and writes nothing."""
    bundle = _modal_bundle(tmp_path, "t4-control-1")
    destination = tmp_path / "gpu_modal"
    targets = ingest_modal([bundle], destination=destination, base=_head(), dry_run=True)
    assert targets[0].parent.name == "t4-control-1"
    assert not destination.exists()


def _readme_headline() -> dict[str, str]:
    """Read the README status table's "vs compiled HF" column (rounded), keyed like Rule A."""
    text = Path("README.md").read_text(encoding="utf-8")
    block = text.split("<!-- BEGIN GENERATED: status", 1)[1].split("<!-- END GENERATED: status", 1)[
        0
    ]
    cells: dict[str, str] = {}
    for line in block.splitlines():
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) == 6 and parts[0] in report.DATASETS:
            cells[f"{parts[0]} {parts[1]}"] = parts[4].split()[0].strip("*")
    return cells


def test_rule_a_ratios_on_the_reference_run_match_the_readme_headline() -> None:
    """Every cell has a ratio, and it is the README's "vs compiled HF" cell for 3c43e08."""
    result = report.rule_a(report.load_run(_REFERENCE))
    ratios = {name: cell["speedup_vs_compiled_hf_median"] for name, cell in result["cells"].items()}
    assert len(ratios) == 4
    assert all(value is not None for value in ratios.values())
    assert "Measured at git `3c43e08`" in Path("README.md").read_text(encoding="utf-8")
    assert _readme_headline() == {name: report._g(value) for name, value in ratios.items()}


def test_ratio_of_medians_is_informational_and_outside_rule_a() -> None:
    """It is compiled FlashSpec's median over compiled HF's; Rule A's output does not carry it."""
    docs = report.load_run(_REFERENCE)
    cells = report.ratio_of_medians(docs)
    assert len(cells) == 4
    for (dataset, mode), name in zip(
        [(d, m) for d in report.DATASETS for m in report.MODES], cells, strict=True
    ):
        hf = "hf_greedy_compiled" if mode == "greedy" else "hf_sample_compiled"
        flashspec = docs[(dataset, mode, "flashspec_compiled")]["metrics"]
        baseline = docs[(dataset, mode, hf)]["metrics"]
        expected = flashspec["tokens_per_second_median"] / baseline["tokens_per_second_median"]
        assert cells[name]["ratio_of_medians"] == expected
        assert cells[name]["disagree"] is False
    result = report.rule_a(docs)
    assert all("ratio_of_medians" not in cell for cell in result["cells"].values())


def test_ratio_of_medians_flags_a_disagreement(tmp_path: Path) -> None:
    """A cell whose median tok/s falls below compiled HF while Rule A's ratio stays above 1."""
    folder = _copy_run(tmp_path / "run")

    def slow_median(doc: dict[str, Any]) -> None:
        if doc["decoding"]["mode"] == "greedy" and doc["dataset"] == "mt_bench":
            doc["metrics"]["tokens_per_second_median"] = 1.0

    _edit(folder, "flashspec_compiled", slow_median)
    docs = report.load_run(folder)
    cell = report.ratio_of_medians(docs)["mt_bench greedy"]
    assert cell["disagree"] is True
    assert report.rule_a(docs)["cells"]["mt_bench greedy"]["faster"] is True
    summary = report.render_summary(
        {
            **report.evaluate(tmp_path / "empty", _COLAB),
            "rule_a": {"t4-control-1": report.rule_a(docs)},
            "informational": {"ratio_of_medians": {"t4-control-1": report.ratio_of_medians(docs)}},
        }
    )
    assert "the two statistics disagree" in summary


def test_summary_without_environment_records(tmp_path: Path) -> None:
    """Runs without modal_env.json still render; hosts show as unknown, nothing raises."""
    modal = tmp_path / "gpu_modal"
    for label in ("t4-control-1", "t4-control-2", "a100", "h100"):
        _copy_run(modal / label / "abc1234")
    result = report.evaluate(modal, _COLAB)
    text = report.render_summary(result)
    assert "Rule B held: every Modal T4 run reproduced" in text
    assert "region not reported" in text
    notes = report.reader_notes(result)
    assert "Rule B held for all 2 Modal T4 runs" in notes
    assert "200 of 200 prompt outputs were identical" in notes
    assert "1.00×" in notes


def test_committed_report_and_readme_block_match_the_script() -> None:
    """report.json and the README block are exactly what the script makes from the stored runs."""
    fresh = report.evaluate()
    stored = json.loads(Path("benchmarks/results/gpu_modal/report.json").read_text("utf-8"))
    assert stored == json.loads(json.dumps(fresh))
    assert Path("benchmarks/results/gpu_modal/report.md").read_text("utf-8") == report.render(fresh)
    readme = Path("README.md").read_text(encoding="utf-8")
    block = readme.split(report.SUMMARY_BEGIN, 1)[1].split(report.SUMMARY_END, 1)[0]
    assert block == "\n" + report.render_summary(fresh, modal_figure.figure_data())


def test_committed_figure_matches_the_stored_runs() -> None:
    """The PNG's embedded digest is the digest of what the script plots from the stored JSONs.

    Regenerate with ``python scripts/modal_figure.py`` when a run is added.
    """
    data = modal_figure.figure_data()
    chunks = modal_figure.png_text(modal_figure.FIGURE)
    assert chunks.get(modal_figure.DIGEST_KEY) == modal_figure.data_digest(data)
    readme = Path("README.md").read_text(encoding="utf-8")
    block = readme.split(report.SUMMARY_BEGIN, 1)[1].split(report.SUMMARY_END, 1)[0]
    assert modal_figure.RAW_URL in block
    assert modal_figure.caption(data) in block


def test_figure_plots_the_stored_rule_a_and_tok_s_values() -> None:
    """Every plotted value is the field Rule A, the report and the README read."""
    data = modal_figure.figure_data()
    fresh = report.evaluate()
    labels = [run["label"] for run in data["runs"]]
    assert labels[0].startswith("Colab T4") and sorted(labels[1:]) == sorted(fresh["rule_a"])
    assert data["rule_b_failed"] == sorted(
        label for label, result in fresh["rule_b"].items() if not result["consistent"]
    )
    colab = report.load_run(report.COLAB_ROOT / report.COLAB_REFERENCE)
    for run in data["runs"]:
        docs = (
            colab
            if run["source"] == "colab"
            else report.load_run(report._run_folders(report.MODAL_ROOT)[run["label"]])
        )
        for cell in report._cells():
            name = report._cell_name(cell)
            point = run["cells"][name]
            assert point["median_of_ratios"] == report._ratio(docs, cell)
            assert point["flashspec_compiled_tps_median"] == report._tps(
                docs, cell, "flashspec_compiled"
            )
            if run["source"] == "modal":
                info = fresh["informational"]["ratio_of_medians"][run["label"]][name]
                assert point["ratio_of_medians"] == info["ratio_of_medians"]
    assert data["n_samples"] == sorted(
        {int(doc["n_samples"]) for doc in colab.values() if "n_samples" in doc}
    )


def test_figure_caption_follows_the_data() -> None:
    """Caption numbers come from the data: prompt counts and whether hosts repeat."""
    data: dict[str, Any] = {
        "n_samples": [7],
        "modal_hosts_distinct": False,
        "modal_commits": ["abc1234"],
        "rule_b_failed": [],
    }
    text = modal_figure.caption(data)
    assert "7 prompts per set" in text
    assert "did not all land on different hosts" in text
    assert "`abc1234`" in text
    assert "Rule B failed" not in text
    data["modal_hosts_distinct"] = True
    data["rule_b_failed"] = ["t4-control-1"]
    text = modal_figure.caption(data)
    assert "each Modal run landed on a different host" in text
    assert "Rule B failed" in text


def test_png_text_reads_text_chunks_and_rejects_other_files(tmp_path: Path) -> None:
    """The staleness check reads tEXt chunks without matplotlib."""
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    png = tmp_path / "x.png"
    png.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
        + chunk(b"tEXt", b"key\x00value")
        + chunk(b"IEND", b"")
    )
    assert modal_figure.png_text(png) == {"key": "value"}
    other = tmp_path / "x.txt"
    other.write_text("not a png", encoding="utf-8")
    with pytest.raises(ValueError, match="not a PNG"):
        modal_figure.png_text(other)


def test_summary_intro_and_caveats_follow_the_data() -> None:
    """Prompt count, new tokens, runs per GPU and host distinctness come from the stored runs."""
    import copy

    fresh = json.loads(json.dumps(report.evaluate()))
    text = report.render_summary(fresh)
    setups = fresh["informational"]["setup"]
    assert {n for s in setups.values() for n in s["n_samples"]} == {10}
    assert "10 prompts per set (128 new tokens, `composite-g6-f2`)" in text
    assert "2 runs on Tesla T4" in text and "each landed on a different host" in text
    assert "every run on a different host" in report.reader_notes(fresh)

    changed = copy.deepcopy(fresh)
    for label in changed["informational"]["setup"]:
        changed["informational"]["setup"][label]["n_samples"] = [7]
        changed["informational"]["setup"][label]["max_new_tokens"] = [64]
        changed["informational"]["setup"][label]["strategy"] = ["model-g4"]
    hosts = changed["informational"]["hosts"]
    hosts["t4-control-2"] = dict(hosts["t4-control-1"])
    del changed["rule_a"]["t4-control-2"]
    text = report.render_summary(changed)
    assert "7 prompts per set (64 new tokens, `model-g4`)" in text
    assert "10 prompts" not in text and "128 new tokens" not in text
    assert "1 run on Tesla T4" in text and "2 runs on Tesla T4" not in text
    assert "each landed on a different host" in text  # the duplicate host's run was dropped

    changed["rule_a"]["t4-control-2"] = fresh["rule_a"]["t4-control-2"]
    text = report.render_summary(changed)
    assert "each landed on a different host" not in text
    assert "every run on a different host" not in report.reader_notes(changed)
    assert "do not differ for every run" in text


def test_hosts_distinct_needs_a_record_for_every_run() -> None:
    """A run with no host record, or two runs with the same fields, are not distinct hosts."""
    a = dict.fromkeys(report.HOST_FIELDS, "x")
    b = {**a, "region": "y"}
    assert report.hosts_distinct({"p": a, "q": b}, ["p", "q"])
    assert not report.hosts_distinct({"p": a, "q": dict(a)}, ["p", "q"])
    assert not report.hosts_distinct({"p": a}, ["p", "q"])

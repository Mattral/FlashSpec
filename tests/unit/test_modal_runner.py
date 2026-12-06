"""The Modal launcher's pure parts: configs, run table, guard, environment record, bundle.

Nothing here talks to Modal or spends anything. ``gpu_runs/modal_app.py``
imports ``modal``, which CI does not install, so its constants are read
with ``ast``.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from benchmarks.harness import load_benchmark_config
from gpu_runs import runner

_CONFIGS = Path("benchmarks/configs")
_NEW = ("qwen_modal_t4_control.yaml", "qwen_modal_a100.yaml", "qwen_modal_h100.yaml")


@pytest.mark.parametrize("name", _NEW)
def test_modal_configs_equal_the_030_release_config(name: str) -> None:
    """Only the file name and comments differ from the 0.3.0 release run."""
    release = load_benchmark_config(_CONFIGS / "qwen_t4_release_030.yaml")
    assert load_benchmark_config(_CONFIGS / name) == release


@pytest.mark.parametrize("name", _NEW)
def test_modal_configs_carry_the_rules(name: str) -> None:
    """Rule A and the cross-GPU baseline are written in every config before any run."""
    text = (_CONFIGS / name).read_text(encoding="utf-8")
    assert "Rule A" in text
    assert "speedup_vs_hf_greedy_compiled_median" in text
    assert "t4-control-1" in text
    if name == "qwen_modal_t4_control.yaml":
        assert "Rule B" in text
        assert all(commit in text for commit in ("52993e4", "8d036d7", "3c43e08"))


def test_run_table() -> None:
    """Every label is path-safe, its config exists, and the GPU strings stop substitution."""
    assert set(runner.RUNS) == {"t4-control-1", "t4-control-2", "a100", "h100"}
    for label, (config, gpu, timeout) in runner.RUNS.items():
        assert runner.LABEL_PATTERN.match(label)
        assert Path(config).is_file()
        assert gpu in {"T4", "A100-40GB", "H100!"}
        assert 0 < timeout <= 5400
    assert runner.RUNS["t4-control-1"][0] == runner.RUNS["t4-control-2"][0]


def test_every_timeout_is_at_least_1_5x_the_colab_release_run() -> None:
    """Each cap leaves 50 % headroom over the 0.3.0 Colab T4 run's own total."""
    log = Path("benchmarks/results/gpu/3c43e08/run.log").read_text(encoding="utf-8")
    match = re.search(r"^Total: ([0-9.]+) s$", log, re.MULTILINE)
    assert match is not None
    total = float(match.group(1))
    for label, (_config, _gpu, timeout) in runner.RUNS.items():
        assert timeout >= 1.5 * total, label


def _module_constant(path: Path, name: str) -> object:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def test_modal_app_caches_the_runner_models() -> None:
    """The image caches exactly the pair the configs load."""
    assert _module_constant(Path("gpu_runs/modal_app.py"), "MODELS") == runner.MODELS
    config = load_benchmark_config(_CONFIGS / "qwen_modal_t4_control.yaml")
    assert runner.MODELS == (config["model"], config["drafter"])


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def history(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Build a tiny repository: base, config-only, engine commits and a side branch."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")

    def commit(path: str, text: str, message: str) -> str:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        _git(repo, "add", path)
        _git(repo, "commit", "-q", "-m", message)
        return _git(repo, "rev-parse", "HEAD")

    shas = {"base": commit("flashspec/engine.py", "a = 1\n", "base")}
    commit("benchmarks/harness.py", "h = 1\n", "harness")
    shas["base"] = _git(repo, "rev-parse", "HEAD")
    shas["config"] = commit("benchmarks/configs/new.yaml", "x: 1\n", "config")
    commit("benchmarks/results/gpu_modal/a/r.json", "{}\n", "result")
    shas["results"] = _git(repo, "rev-parse", "HEAD")
    shas["engine"] = commit("flashspec/engine.py", "a = 2\n", "engine")
    _git(repo, "checkout", "-q", "-b", "side", shas["base"] + "~1")
    shas["side"] = commit("benchmarks/harness.py", "h = 2\n", "side")
    return repo, shas


def test_guard_allows_configs_and_results_only(history: tuple[Path, dict[str, str]]) -> None:
    """Configs and results may change; the engine and harness may not."""
    repo, shas = history
    assert runner.changed_guarded_files(repo, shas["config"], shas["base"]) == []
    assert runner.changed_guarded_files(repo, shas["results"], shas["base"]) == []
    assert runner.changed_guarded_files(repo, shas["engine"], shas["base"]) == [
        "flashspec/engine.py"
    ]
    with pytest.raises(ValueError, match="does not descend"):
        runner.changed_guarded_files(repo, shas["side"], shas["base"])


def test_checkout_refuses_an_engine_change(
    history: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """The container clone enforces the guard on its own copy."""
    repo, shas = history
    _git(repo, "checkout", "-q", "main")
    full = runner.checkout(str(repo), shas["config"], tmp_path / "ok", base=shas["base"])
    assert full == shas["config"]
    with pytest.raises(ValueError, match="guarded files differ"):
        runner.checkout(str(repo), shas["engine"], tmp_path / "bad", base=shas["base"])
    with pytest.raises(ValueError, match="not on origin/main"):
        runner.checkout(str(repo), shas["side"], tmp_path / "side", base=shas["base"])


def test_environment_record_keeps_only_allowlisted_modal_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token in the container environment never reaches the committed record."""
    monkeypatch.setenv("MODAL_TASK_ID", "ta-test")
    monkeypatch.setenv("MODAL_IDENTITY_TOKEN", "secret")
    record = runner.host_environment("t4-control-1")
    assert record["label"] == "t4-control-1"
    assert record["modal"] == {"MODAL_TASK_ID": "ta-test"}
    assert "secret" not in json.dumps(record)
    assert set(record) >= {"cpu_model", "nvidia_smi", "cuda", "versions", "model_snapshots"}


def test_build_attaches_the_environment(tmp_path: Path) -> None:
    """A toy CPU bundle carries diagnostics/modal_env.json with the label."""
    config = tmp_path / "toy.yaml"
    config.write_text(
        Path("benchmarks/configs/tiny_cpu.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    zip_path, code = runner.build(Path(".").resolve(), str(config), "local-test", tmp_path / "out")
    assert code == 0
    assert zip_path.name.endswith("_local-test.zip")
    with zipfile.ZipFile(zip_path) as archive:
        environment = json.loads(archive.read("diagnostics/modal_env.json"))
    assert environment["label"] == "local-test"
    with pytest.raises(ValueError, match="label"):
        runner.build(Path("."), str(config), "Bad/Label", tmp_path / "bad")


def test_environment_record_has_the_gcc_version() -> None:
    """The host compiler is recorded (``None`` only when gcc is absent)."""
    record = runner.host_environment("t4-control-1")
    assert "gcc" in record
    if shutil.which("gcc"):
        assert record["gcc"]


def test_triton_probe_is_valid_python() -> None:
    """The probe kernel parses; it is launched only on a GPU."""
    tree = ast.parse(runner._TRITON_PROBE)
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert names == ["add_one"]


def test_smoke_check_without_cuda_imports_the_harness_and_fails_overall() -> None:
    """Without CUDA the GPU checks are skipped, the harness import runs, and ok is False."""
    import torch

    if torch.cuda.is_available():
        pytest.skip("this test covers the CPU path")
    result = runner.smoke_check((), Path(".").resolve())
    assert result["cuda_available"] is False
    assert set(result["checks"]) == {"harness_import"}
    assert result["checks"]["harness_import"]["ok"] is True
    assert result["ok"] is False


_CPUINFO = """processor\t: 0
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 85
model name\t: {name}
stepping\t: 7
cpu MHz\t\t: 2500.000
flags\t\t: fpu sse avx2 avx512f

processor\t: 1
model name\t: second processor, ignored
"""


@pytest.mark.parametrize(
    ("lscpu", "proc_name", "model", "source"),
    [
        ("Real CPU", "Real CPU", "Real CPU", "lscpu"),
        ("unknown", "Proc CPU", "Proc CPU", "/proc/cpuinfo"),
        ("unknown", "unknown", None, None),
        (None, "Proc CPU", "Proc CPU", "/proc/cpuinfo"),
    ],
)
def test_cpu_identity_falls_back_and_keeps_the_raw_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lscpu: str | None,
    proc_name: str,
    model: str | None,
    source: str | None,
) -> None:
    """A sandbox that says "unknown" still leaves family, model and stepping on record."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(_CPUINFO.format(name=proc_name), encoding="utf-8")
    monkeypatch.setattr(runner, "_lscpu_model", lambda: lscpu)
    identity = runner._cpu_identity(cpuinfo)
    assert identity["cpu_model"] == model
    assert identity["cpu_model_source"] == source
    info = identity["cpu_info"]
    assert info["lscpu_model_name"] == lscpu
    assert (info["vendor_id"], info["cpu family"], info["model"], info["stepping"]) == (
        "GenuineIntel",
        "6",
        "85",
        "7",
    )
    assert info["model name"] == proc_name
    assert info["avx512f"] is True
    assert info["flags_count"] == 4


def test_cpu_identity_without_cpuinfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing /proc/cpuinfo is recorded as nothing, not an error."""
    monkeypatch.setattr(runner, "_lscpu_model", lambda: None)
    identity = runner._cpu_identity(tmp_path / "absent")
    assert identity == {
        "cpu_model": None,
        "cpu_model_source": None,
        "cpu_info": {"lscpu_model_name": None},
    }


def test_host_environment_survives_a_failing_cpu_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any exception in the CPU probe becomes nulls plus the error text, never a raise."""

    def broken(cpuinfo: Path = Path("/proc/cpuinfo")) -> dict[str, object]:
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(runner, "_cpu_identity", broken)
    record = runner.host_environment("t4-control-1")
    assert record["cpu_model"] is None
    assert record["cpu_model_source"] is None
    assert record["cpu_info"] is None
    assert record["cpu_probe_error"] == "RuntimeError: probe exploded"
    assert record["label"] == "t4-control-1"


def test_host_environment_records_no_probe_error_when_the_probe_works() -> None:
    """The error field is present and null on the normal path."""
    record = runner.host_environment("t4-control-1")
    assert record["cpu_probe_error"] is None
    assert isinstance(record["cpu_info"], dict)


def test_ledger_billed_cells_are_the_stored_billing_reports() -> None:
    """Each settled Billed cell sums its app's rows in gpu_runs/billing/; so does the total.

    A cell may say ``pending`` only while no stored report covers that app.
    """
    from collections import defaultdict
    from decimal import Decimal

    root = Path(__file__).resolve().parents[2] / "gpu_runs"
    billed: dict[str, Decimal] = defaultdict(Decimal)
    for report in sorted((root / "billing").glob("*.json")):
        for row in json.loads(report.read_text(encoding="utf-8")):
            billed[row["object_id"]] += Decimal(row["cost"])
    total = Decimal(0)
    rows = 0
    for line in (root / "ledger.md").read_text(encoding="utf-8").splitlines():
        cells = line.split(" | ")
        if not (line.startswith("| ") and len(cells) == 11 and cells[3].startswith("ap-")):
            continue
        rows += 1
        app, cell = cells[3], cells[8]
        if cell == "pending":
            assert app not in billed, f"{app} has a stored bill; fill its cell"
        else:
            assert Decimal(cell) == billed[app], app
            total += Decimal(cell)
    assert rows >= 6
    ledger = (root / "ledger.md").read_text(encoding="utf-8")
    assert f"Total settled: ${total} " in ledger

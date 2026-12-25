"""``wait_or_stop`` of gpu_runs/modal_conformance_vllm.py: a dead engine must not hold the GPU."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

APP = Path(__file__).resolve().parents[2] / "gpu_runs" / "modal_conformance_vllm.py"


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the app with a stand-in for Modal, which CI does not install."""
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    spec = importlib.util.spec_from_file_location("modal_conformance_vllm", APP)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _start(code: str, log: Path) -> subprocess.Popen[bytes]:
    with open(log, "w") as out:
        return subprocess.Popen(
            [sys.executable, "-u", "-c", code], stdout=out, start_new_session=True
        )


def test_stops_the_driver_and_its_children(app: ModuleType, tmp_path: Path) -> None:
    """The message arrives in two pieces; the driver and its child sleep on."""
    log = tmp_path / "run.log"
    half = len(app.ENGINE_DIED) // 2
    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print('CHILD', child.pid)\n"
        f"sys.stdout.write({app.ENGINE_DIED[:half]!r}); sys.stdout.flush(); time.sleep(0.6)\n"
        f"print({app.ENGINE_DIED[half:]!r})\n"
        "time.sleep(60)\n"
    )
    proc = _start(code, log)
    start = time.monotonic()
    assert app.wait_or_stop(proc, log, lambda: None, poll=0.1, grace=0.2) is True
    assert time.monotonic() - start < 20
    assert proc.returncode == -9
    child = int(log.read_text().split()[1])
    time.sleep(0.3)
    state = Path(f"/proc/{child}/stat")
    assert not state.exists() or state.read_text().split()[2] == "Z"


def test_leaves_a_healthy_driver_alone(app: ModuleType, tmp_path: Path) -> None:
    """It waits for the driver's own end and keeps its exit code."""
    ticks: list[int] = []
    proc = _start("import time; print('fine'); time.sleep(1); raise SystemExit(3)", tmp_path / "l")
    stopped = app.wait_or_stop(proc, tmp_path / "l", lambda: ticks.append(1), poll=0.1, tick=0.2)
    assert stopped is False
    assert proc.returncode == 3
    assert ticks


def test_the_message_is_vllms_own(app: ModuleType) -> None:
    """The text matches the log of the crashed trial."""
    logs = APP.parents[1] / "benchmarks/results/conformance_vllm/a10g-3-smoke"
    text = next(logs.glob("*/run.log")).read_text(errors="replace")
    assert app.ENGINE_DIED in text
    assert os.linesep not in app.ENGINE_DIED

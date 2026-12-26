"""scripts/vllm_patch.py: only the stated file is patched, and only the patched file may run."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts import conformance_vllm as drv
from scripts.vllm_patch import apply, require_patched

CONFIG = Path(__file__).resolve().parents[2] / "benchmarks" / "configs" / "conformance_vllm_3.yaml"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture()
def patch(tmp_path: Path) -> dict[str, Any]:
    """Install a two-line file at ``tmp_path`` and return a patch of it."""
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    return {
        "file": "a.py",
        "sha256": {"before": _sha("x = 1\ny = 2\n"), "after": _sha("x = 1\ny = 3\n")},
        "edits": [{"old": "y = 2\n", "new": "y = 3\n"}],
    }


def test_patches_once_and_then_passes_the_check(tmp_path: Path, patch: dict[str, Any]) -> None:
    """The check fails before the patch and passes after it; a second call changes nothing."""
    with pytest.raises(SystemExit, match="not the patched file"):
        require_patched(tmp_path, patch)
    assert apply(tmp_path, patch) is True
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 3\n"
    assert require_patched(tmp_path, patch) == patch["sha256"]["after"]
    assert apply(tmp_path, patch) is False


def test_leaves_a_hard_linked_copy_alone(tmp_path: Path, patch: dict[str, Any]) -> None:
    """An installer's cache can share the file; a reinstall must still give the original."""
    cache = tmp_path / "cache.py"
    os.link(tmp_path / "a.py", cache)
    (tmp_path / "a.py").chmod(0o640)
    assert apply(tmp_path, patch) is True
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 3\n"
    assert cache.read_text() == "x = 1\ny = 2\n"
    assert (tmp_path / "a.py").stat().st_mode & 0o777 == 0o640
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.py", "cache.py"]


def test_refuses_another_file_or_another_result(tmp_path: Path, patch: dict[str, Any]) -> None:
    """Nothing is written when the file or the outcome differs from the config."""
    wrong = {**patch, "edits": [{"old": "y = 2\n", "new": "y = 4\n"}]}
    with pytest.raises(SystemExit, match="do not give the file"):
        apply(tmp_path, wrong)
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 2\n"
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n# other version\n")
    with pytest.raises(SystemExit, match="not the file the patch was written for"):
        apply(tmp_path, patch)
    assert (tmp_path / "a.py").read_text().endswith("# other version\n")


def test_the_driver_stops_before_any_engine_without_the_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """conformance_vllm_3 states a patch, so an unpatched vLLM must not be sampled."""
    from tests.unit.test_conformance_vllm_driver import _FakeLLM, _install_fake_vllm

    _install_fake_vllm(monkeypatch, tmp_path, config=CONFIG)
    file = tmp_path / "vllm" / yaml.safe_load(CONFIG.read_text())["engine"]["patch"]["file"]
    file.parent.mkdir(parents=True)
    file.write_text("unpatched\n")
    with pytest.raises(SystemExit, match="not the patched file"):
        drv.main()
    assert _FakeLLM.built == []

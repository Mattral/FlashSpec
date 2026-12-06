"""The harness refuses ``batch_size`` other than 1 (issue #60).

Nothing in the harness batches prompts, so a config with ``batch_size: 4``
used to run batch 1 and write results labelled as if it were batch 4.
"""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import pytest

from benchmarks.harness import load_benchmark_config, run_paired_generations

CONFIGS = sorted(
    Path(__file__).resolve().parents[2].joinpath("benchmarks", "configs").glob("*.yaml")
)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_checked_in_config_still_loads(path: Path) -> None:
    """All existing configs say batch 1 (or nothing), so they stay valid."""
    config = load_benchmark_config(path)
    assert config.get("batch_size", 1) == 1


@pytest.mark.parametrize("value", ["4", "0", "true"])
def test_yaml_with_another_batch_size_is_refused(tmp_path: Path, value: str) -> None:
    """A config asking for another batch size fails at load time."""
    path = tmp_path / "batched.yaml"
    path.write_text(f"model: toy\nbatch_size: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="batch_size=.* is not supported"):
        load_benchmark_config(path)


def test_the_fallback_parser_is_checked_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without PyYAML the subset parser path refuses the same config."""
    real_import = builtins.__import__

    def no_yaml(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name == "yaml":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_yaml)
    path = tmp_path / "batched.yaml"
    path.write_text("model: toy\nbatch_size: 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="batch_size=4"):
        load_benchmark_config(path)
    path.write_text("model: toy\nbatch_size: 1\n", encoding="utf-8")
    assert load_benchmark_config(path)["batch_size"] == 1


def test_programmatic_configs_are_checked_before_any_work() -> None:
    """``run_paired_generations`` refuses before resolving a device or a model."""
    with pytest.raises(ValueError, match="batch_size=2"):
        run_paired_generations({"batch_size": 2, "device": "cuda:99", "model": "no/such-model"})

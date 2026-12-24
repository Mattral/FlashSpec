"""The reading of logs and the decision rule of scripts/vllm_stale_padding.py (no vLLM needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("vsp", ROOT / "scripts" / "vllm_stale_padding.py")
assert _spec is not None and _spec.loader is not None
vsp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vsp)
ARMS = yaml.safe_load((ROOT / "benchmarks/configs/vllm_stale_padding_1.yaml").read_text())["arms"]


def _row(requests: int, padded: int, rows: list[int]) -> str:
    return "ROWS " + json.dumps({"requests": requests, "padded": padded, "rows": rows})


def _log(*lines: str) -> str:
    return "\n".join([_row(1, 2, [-1]), "CALL first", "DONE first", "CALL second", *lines])


CRASH = _log(_row(3, 4, [-1]), "k.py:36: Assertion `index out of bounds: 0 <= tmp1 < 9` failed.")


def _as_predicted() -> dict[str, dict[str, Any]]:
    padded, exact = _log(_row(3, 4, [7]), "DONE second"), _log(_row(4, 4, []), "DONE second")
    logs = {"user": CRASH, "spy": CRASH, "cleared": padded, "alone": padded}
    logs |= {"exact": exact, "eager": exact}
    return {name: vsp.outcome(logs[name], 1 if logs[name] == CRASH else 0) for name in ARMS}


def test_outcome_ignores_warm_up_and_reads_the_end() -> None:
    """Rows logged before the first call do not count."""
    results = _as_predicted()
    assert results["spy"]["end"] == "crash" and results["spy"]["stale_drafts"] == 1
    assert results["cleared"]["end"] == "ok" and results["cleared"]["stale_drafts"] == 0
    assert vsp.outcome(CRASH, None)["end"] == "crash"  # a dead engine that left its caller waiting


@pytest.mark.parametrize("log,code", [(_log(), None), (_log("DONE second"), 1), ("", 1)])
def test_any_other_end_is_neither(log: str, code: int | None) -> None:
    """A time limit, an error code or an empty log is not a prediction met."""
    assert vsp.outcome(log, code)["end"] == "other"


def test_confirmed_only_when_every_arm_matches() -> None:
    """One arm or one logged fact off is enough to miss."""
    assert vsp.judge(ARMS, _as_predicted()) == {"verdict": "CONFIRMED", "reasons": []}
    for name in ARMS:
        wrong = _as_predicted()
        wrong[name]["end"] = "other"
        assert vsp.judge(ARMS, wrong)["verdict"] == "NOT_CONFIRMED"
    for name, field, value in [
        ("spy", "stale_drafts", 0),
        ("exact", "stale_drafts", 1),
        ("cleared", "padded_drafts", 0),
        ("eager", "drafts", 0),
    ]:
        wrong = _as_predicted()
        wrong[name][field] = value
        assert vsp.judge(ARMS, wrong)["verdict"] == "NOT_CONFIRMED", (name, field)

"""Tests for scripts/conformance_sglang.py without SGLang: plan, known-issue rule, full runs."""

from __future__ import annotations

import json
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from transformers import AutoModelForCausalLM

from flashspec.conformance import SamplingSettings, detectable_tv, exact_continuations
from scripts import conformance_sglang as drv

CONFIG = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "configs" / "conformance_sglang_1.yaml"
)
RULE = {
    "issue": "x#1",
    "method": "ngram-default",
    "primary_cases": ["c/ngram-default/cold/seeded/T1", "c/ngram-default/cold/unseeded/T1"],
    "comparison_method": "ngram-2",
    "min_z": 5.0,
}


def _config() -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load(CONFIG.read_text())
    return config


def test_config_states_the_cases_and_deltas_it_builds() -> None:
    """Case counts, unique names, primary cases and deltas agree with the config."""
    config = _config()
    plan = drv.build_plan(config, list(config["methods"]), list(config["settings"]))
    assert dict(Counter(c["family"] for c in plan)) == config["expected_cases"]
    names = [c["name"] for c in plan]
    assert len(set(names)) == len(names)
    rule = config["known_issue"]
    assert set(rule["primary_cases"]) <= set(names)
    assert {rule["method"], rule["comparison_method"]} <= set(config["methods"])
    stats = config["statistics"]
    assert set(stats["delta_per_setting"]) == set(config["settings"])
    alpha = stats["alpha_familywise"] / config["expected_cases"]["test"]
    for name, row in stats["delta_per_setting"].items():
        delta = detectable_tv(row["bins"] - 1, stats["n_per_case"], alpha)
        assert (delta is None) == (row["delta"] is None), name
        if delta is not None:
            assert delta == pytest.approx(row["delta"], abs=6e-5), name


def _suite(verdicts: dict[str, str]) -> dict[str, Any]:
    return {
        "cases": [{"name": k, "status": "ran", "verdict": v} for k, v in verdicts.items()],
        "failures": [k for k, v in verdicts.items() if v == "fail"],
        "plan": {"cases": list(verdicts)},
        "invalid_reasons": [],
    }


A, B = RULE["primary_cases"][0], RULE["primary_cases"][1]
NG2, CHAIN = "c/ngram-2/cold/seeded/T1", "c/draft-chain/warm/seeded/T1"


@pytest.mark.parametrize(
    ("verdicts", "z", "outcome", "verdict"),
    [
        ({A: "fail", B: "fail", NG2: "pass"}, {A: 9, B: 9}, "reproduced", "KNOWN_BUG_REPRODUCTION"),
        ({A: "pass", B: "pass", NG2: "pass"}, {}, "not_reproduced", "NO_DEVIATION_DETECTED"),
        # one primary case only, a wrong direction, or a failing comparison: not a confirmation
        ({A: "fail", B: "pass", NG2: "pass"}, {A: 9}, "unclear", "FINDING"),
        ({A: "fail", B: "fail", NG2: "pass"}, {A: 9, B: -9}, "unclear", "FINDING"),
        ({A: "fail", B: "fail", NG2: "fail"}, {A: 9, B: 9, NG2: 9}, "unclear", "FINDING"),
        ({A: "fail", B: "fail"}, {A: 9, B: 9}, "unclear", "FINDING"),
        # another engine's failure is a new finding even when the issue is reproduced
        (
            {A: "fail", B: "fail", NG2: "pass", CHAIN: "fail"},
            {A: 9, B: 9, CHAIN: 9},
            "reproduced",
            "FINDING",
        ),
    ],
)
def test_known_issue_rule(
    verdicts: dict[str, str], z: dict[str, float], outcome: str, verdict: str
) -> None:
    """Only the pre-registered pattern counts as a reproduction."""
    suite = _suite(verdicts)
    issue = drv.known_issue(RULE, suite, z)
    assert issue["outcome"] == outcome
    decision = drv.shared.decide(suite, [], {}, set(), frozen=True)
    final = drv.final_decision(decision, issue)
    assert final["verdict"] == verdict
    if CHAIN in verdicts:
        assert final["new_findings"] == [CHAIN]


def test_an_invalid_run_stays_invalid() -> None:
    """A reproduction inside an invalid run is not reported as one."""
    suite = _suite({A: "fail", B: "fail", NG2: "pass"})
    suite["invalid_reasons"] = ["a control failed"]
    decision = drv.shared.decide(suite, [], {}, set(), frozen=True)
    issue = drv.known_issue(RULE, suite, {A: 9, B: 9})
    assert drv.final_decision(decision, issue)["verdict"] == "INVALID"


def test_excess_z_and_marginal() -> None:
    """The z-score is signed, and the marginal sums over the other positions."""
    assert drv.excess_z(60, 100, 0.5) == pytest.approx(2.0)
    assert drv.excess_z(40, 100, 0.5) == pytest.approx(-2.0)
    assert drv.excess_z(100, 100, 1.0) == 0.0
    exact = {(0, 1): 0.2, (1, 0): 0.3, (0, 0): 0.5}
    assert drv.marginal(exact, 1, 0) == pytest.approx(0.7)
    assert drv.marginal(exact, 2, 0) == pytest.approx(0.8)


class _FakeSglang(types.ModuleType):
    """A stand-in for ``sglang`` whose engines sample from the exact distribution.

    ``padded`` adds the reported bug: after a flush, n-gram drafts with 12 nodes accept
    token 0 at position 2 with probability ``min(1, 11 p)``.
    """

    def __init__(self, padded: bool) -> None:
        super().__init__("sglang")
        self.__version__ = "1.0.1"
        self.live = 0
        self.built: list[dict[str, Any]] = []
        module = self

        class Engine:
            def __init__(self, model_path: str, random_seed: int, **kwargs: Any) -> None:  # noqa: ANN401
                assert module.live == 0, "two engines alive at once"
                module.live += 1
                module.built.append({"seed": random_seed, "model_path": model_path, **kwargs})
                self.kwargs = kwargs
                self.target = AutoModelForCausalLM.from_pretrained(model_path).float().eval()
                self.gen = torch.Generator().manual_seed(random_seed)
                self.cold = False
                self.memo: dict[Any, Any] = {}

            def shutdown(self) -> None:
                module.live -= 1

            def flush_cache(self) -> types.SimpleNamespace:
                self.cold = True
                return types.SimpleNamespace(success=True)

            def _dist(self, ids: tuple[int, ...], p: dict[str, Any]) -> Any:  # noqa: ANN401
                bug = padded and self.cold and self.kwargs.get("speculative_algorithm") == "NGRAM"
                bug = bug and "speculative_num_draft_tokens" not in self.kwargs
                lossy = "speculative_accept_threshold_acc" in self.kwargs
                setting = SamplingSettings(
                    temperature=p["temperature"], top_k=None if p["top_k"] == -1 else p["top_k"]
                )
                key = (ids, setting, bug)
                if key not in self.memo:
                    exact = exact_continuations(
                        self.target, torch.tensor(ids), p["max_new_tokens"], setting, None
                    )
                    if lossy:  # some other distribution
                        exact = {k: v**2 for k, v in exact.items()}
                    if bug:
                        exact = _pad(exact)
                    self.memo[key] = (list(exact), torch.tensor(list(exact.values())))
                return self.memo[key]

            def generate(
                self, *, input_ids: list[list[int]], sampling_params: list[dict[str, Any]]
            ) -> list[dict[str, Any]]:
                if sampling_params[0]["temperature"] == 0:
                    n_new = sampling_params[0]["max_new_tokens"]
                    path, _ = drv.shared.greedy_path(self.target, input_ids[0], n_new)
                    return [{"output_ids": path, "meta_info": {}}]
                conts, probs = self._dist(tuple(input_ids[0]), sampling_params[0])
                picks = torch.multinomial(probs, len(input_ids), True, generator=self.gen)
                spec = "speculative_algorithm" in self.kwargs
                info = {"spec_num_proposed_drafts": 11, "spec_verify_ct": 1} if spec else {}
                return [{"output_ids": list(conts[i]), "meta_info": info} for i in picks.tolist()]

        self.Engine = Engine


def _pad(exact: dict[tuple[int, ...], float]) -> dict[tuple[int, ...], float]:
    first: Counter[int] = Counter()
    zero: Counter[int] = Counter()
    for ids, p in exact.items():
        first[ids[0]] += p  # type: ignore[assignment]
        zero[ids[0]] += p if ids[1] == 0 else 0.0  # type: ignore[assignment]
    out = {}
    for ids, p in exact.items():
        p0 = zero[ids[0]] / first[ids[0]]
        accept = min(1.0, 11 * p0)
        out[ids] = p * (accept / p0 if ids[1] == 0 else (1 - accept) / (1 - p0))
    return out


@pytest.mark.skipif(
    torch.backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
@pytest.mark.parametrize(
    ("padded", "verdict", "outcome"),
    [
        (False, "NO_DEVIATION_DETECTED", "not_reproduced"),
        (True, "KNOWN_BUG_REPRODUCTION", "reproduced"),
    ],
)
def test_the_whole_driver_tells_a_correct_engine_from_the_reported_bug(
    padded: bool, verdict: str, outcome: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end with a fake SGLang: engines, counters, greedy checks and the decision."""
    fake = _FakeSglang(padded)
    monkeypatch.setitem(sys.modules, "sglang", fake)
    monkeypatch.setenv("FLASHSPEC_COMMIT", "abc123")
    argv = ["x", "--config", str(CONFIG), "--out", str(tmp_path), "--n", "3000"]
    monkeypatch.setattr(sys, "argv", [*argv, "--settings", "T1,topk4"])
    drv.main()
    report = json.loads((tmp_path / "report.json").read_text())
    decision = report["decision"]
    assert decision["verdict"] == verdict, decision
    assert decision["known_issue"]["outcome"] == outcome
    assert decision["frozen"] is False and report["meta"]["flashspec_commit"] == "abc123"
    assert decision["cases_planned"] == 34 and len(report["greedy"]) == 7
    assert fake.live == 0 and len(fake.built) == 8
    assert len({b["seed"] for b in fake.built}) == 8
    with_draft = [b for b in fake.built if "speculative_draft_model_path" in b]
    assert [b["speculative_algorithm"] for b in with_draft] == ["STANDALONE"] * 5
    cold = report["counters"]["close/ngram-default/cold/seeded/T1"]
    assert cold["flushes"] == 24 and cold["requests"] == 3000 and cold["draft_tokens"] == 33000
    assert sum(cold["token_counts"][1].values()) == 3000
    warm = report["counters"]["close/ngram-default/warm/seeded/T1"]
    assert warm["flushes"] == 0

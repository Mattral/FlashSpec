"""Tests for scripts/conformance_vllm.py without vLLM: decision rule, greedy check, counters."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from scripts import conformance_vllm as drv

CONFIG = Path(__file__).resolve().parents[2] / "benchmarks" / "configs" / "conformance_vllm_1.yaml"


def _suite(cases: list[dict[str, Any]], planned: list[str] | None = None) -> dict[str, Any]:
    return {
        "plan": {"cases": planned if planned is not None else [c["name"] for c in cases]},
        "cases": cases,
        "invalid_reasons": [],
        "failures": [
            c["name"] for c in cases if c.get("verdict") == "fail" and not c.get("must_fail")
        ],
    }


def _ran(name: str, verdict: str = "pass") -> dict[str, Any]:
    return {"name": name, "status": "ran", "verdict": verdict}


def _greedy(name: str, family: str, status: str = "match") -> dict[str, Any]:
    return {"name": name, "family": family, "status": status}


SPEC = {"w/spec/seeded/T1"}
COUNTED = {"w/spec/seeded/T1": {"draft_tokens": 10, "accepted_tokens": 3}}


def test_clean_run_is_no_deviation_detected() -> None:
    """A finished run with passing tests and matching greedy checks."""
    suite = _suite([_ran("w/plain/seeded/T1"), _ran("w/spec/seeded/T1")])
    greedy = [_greedy("w/plain/greedy", "control"), _greedy("w/spec/greedy", "test")]
    decision = drv.decide(suite, greedy, COUNTED, SPEC, frozen=True)
    assert decision["verdict"] == "NO_DEVIATION_DETECTED"
    assert decision["cases_planned"] == 2


def test_failing_test_case_is_a_finding() -> None:
    """A failing test case is a finding, not an invalid run."""
    suite = _suite([_ran("w/plain/seeded/T1"), _ran("w/spec/seeded/T1", "fail")])
    decision = drv.decide(suite, [], COUNTED, SPEC, frozen=True)
    assert decision["verdict"] == "FINDING"
    assert decision["findings"] == ["w/spec/seeded/T1"]


def test_missing_or_unsupported_case_makes_the_run_invalid() -> None:
    """Every planned case must have run."""
    unsupported = {"name": "w/spec/seeded/T1", "status": "unsupported"}
    suite = _suite([_ran("w/plain/seeded/T1"), unsupported])
    decision = drv.decide(suite, [], COUNTED, SPEC, frozen=True)
    assert decision["verdict"] == "INVALID"
    assert any("unsupported" in r for r in decision["invalid_reasons"])

    suite = _suite([_ran("w/plain/seeded/T1")], planned=["w/plain/seeded/T1", "w/spec/seeded/T1"])
    decision = drv.decide(suite, [], COUNTED, SPEC, frozen=True)
    assert decision["verdict"] == "INVALID"
    assert any("missing" in r for r in decision["invalid_reasons"])


def test_speculation_without_drafts_makes_the_run_invalid() -> None:
    """A speculative engine that proposed nothing tested nothing."""
    suite = _suite([_ran("w/spec/seeded/T1")])
    for counters in ({}, {"w/spec/seeded/T1": {"draft_tokens": 0}}):
        decision = drv.decide(suite, [], counters, SPEC, frozen=True)
        assert decision["verdict"] == "INVALID"
        assert any("speculation inactive" in r for r in decision["invalid_reasons"])


def test_greedy_control_near_tie_is_invalid_but_test_near_tie_is_not_a_finding() -> None:
    """Near-ties excuse test mismatches only."""
    suite = _suite([_ran("w/spec/seeded/T1")])
    control = [_greedy("w/plain/greedy", "control", "near_tie")]
    assert drv.decide(suite, control, COUNTED, SPEC, frozen=True)["verdict"] == "INVALID"
    test = [_greedy("w/spec/greedy", "test", "near_tie")]
    decision = drv.decide(suite, test, COUNTED, SPEC, frozen=True)
    assert decision["verdict"] == "NO_DEVIATION_DETECTED"
    assert decision["near_ties"] == ["w/spec/greedy"]
    mismatch = [_greedy("w/spec/greedy", "test", "mismatch")]
    assert drv.decide(suite, mismatch, COUNTED, SPEC, frozen=True)["verdict"] == "FINDING"


@dataclass
class _Out:
    token_ids: list[int]


@dataclass
class _Request:
    outputs: list[_Out]


@dataclass
class _GreedyLLM:
    answer: list[int]
    seen: list[Any] = field(default_factory=list)

    def generate(self, prompts: list[Any], params: Any, use_tqdm: bool = False) -> list[_Request]:  # noqa: ANN401
        self.seen.append(params)
        return [_Request([_Out(self.answer)])]


@pytest.fixture
def fake_vllm(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Install a minimal vllm module (SamplingParams, TokensPrompt)."""

    class _Params:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
            self.__dict__.update(kwargs)

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = _Params  # type: ignore[attr-defined]
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = dict  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    yield


@pytest.mark.parametrize(
    ("answer", "gaps", "status"),
    [
        ([1, 2, 3], [0.5, 0.5, 0.5], "match"),
        ([1, 9, 3], [0.5, 0.5, 0.5], "mismatch"),
        ([1, 9, 3], [0.5, 1e-6, 0.5], "near_tie"),
        ([1, 2], [0.5, 0.5, 0.5], "mismatch"),  # too short
    ],
)
def test_greedy_check(fake_vllm: None, answer: list[int], gaps: list[float], status: str) -> None:
    """Match, mismatch, near-tie and short outputs are told apart."""
    llm = _GreedyLLM(answer)
    record = drv.greedy_check(llm, [0, 1], [1, 2, 3], gaps, near_tie=1e-4)
    assert record["status"] == status
    assert llm.seen[0].temperature == 0.0
    assert llm.seen[0].max_tokens == 3


@dataclass
class _Metric:
    name: str
    value: int = 0
    values: list[int] | None = None
    labels: dict[str, str] = field(default_factory=dict)


class _MetricLLM:
    def __init__(self) -> None:
        self.drafts = 0

    def get_metrics(self) -> list[Any]:
        metrics: list[Any] = [
            _Metric("vllm:spec_decode_num_draft_tokens", value=2 * self.drafts),
            _Metric("vllm:spec_decode_num_accepted_tokens", value=self.drafts),
            _Metric("vllm:num_requests_running", value=7),
            _Metric(
                "vllm:spec_decode_num_verified_tokens_per_pos",
                value=self.drafts,
                labels={"position": "1"},
            ),
            _Metric(
                "vllm:spec_decode_num_verified_tokens_per_pos",
                value=self.drafts,
                labels={"position": "0"},
            ),
        ]
        vector = _Metric("vllm:spec_decode_num_accepted_tokens_per_pos")
        vector.values = [self.drafts, 0]
        metrics.append(vector)
        return metrics


def test_spec_counters_and_counted_record_the_increase_per_case() -> None:
    """Counters are read by name and stored as the per-case increase."""
    llm = _MetricLLM()
    llm.drafts = 5
    before = drv.spec_counters(llm)
    assert before == {
        "draft_tokens": 10,
        "accepted_tokens": 5,
        "verified_tokens_per_pos": [5, 5],
        "accepted_tokens_per_pos": [5, 0],
    }

    class _Sampler:
        def sample_many(self, *args: Any, **kwargs: Any) -> list[tuple[int, ...]]:  # noqa: ANN401
            llm.drafts += 3
            return [(1,), (2,)]

    sink: dict[str, Any] = {}
    out = drv.Counted(_Sampler(), llm, sink, "case").sample_many()
    assert out == [(1,), (2,)]
    assert sink["case"] == {
        "draft_tokens": 6,
        "accepted_tokens": 3,
        "verified_tokens_per_pos": [3, 3],
        "accepted_tokens_per_pos": [3, 0],
    }


@pytest.mark.skipif(
    __import__("torch").backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
@pytest.mark.parametrize(
    "path",
    [
        CONFIG,
        CONFIG.with_name("conformance_vllm_1a.yaml"),
        CONFIG.with_name("conformance_vllm_1b.yaml"),
    ],
)
def test_config_hashes_match_the_oracles_built_here(path: Path) -> None:
    """The pinned oracle hashes in each frozen config describe the weights this code builds."""
    from flashspec.conformance import OracleSpec, build_oracle_pair

    config = yaml.safe_load(path.read_text())
    oracle = config["oracle"]
    for name, pair in oracle["pairs"].items():
        spec = OracleSpec(
            hidden_size=oracle["hidden_size"],
            intermediate_size=oracle["intermediate_size"],
            seed=oracle["seed"],
            draft_noise=pair["draft_noise"],
        )
        target, draft = build_oracle_pair(spec)
        got = {"target": drv.weights_sha256(target), "draft": drv.weights_sha256(draft)}
        import torch
        import transformers

        assert got == pair["sha256"], (
            f"{name}: oracle weights changed (torch {torch.__version__}, transformers "
            f"{transformers.__version__}); the pinned hashes were made with torch 2.14/2.15 "
            "and transformers 5.25.1/5.26.0 under AVX2 dispatch"
        )


def test_config_case_counts_and_seed_modes() -> None:
    """The config's case counts match its power analysis."""
    config = yaml.safe_load(CONFIG.read_text())
    methods = config["methods"]
    assert methods["plain"]["seed_modes"] == ["seeded", "unseeded"]
    assert all(m["seed_modes"] == ["seeded"] for k, m in methods.items() if k != "plain")
    pairs, settings = len(config["oracle"]["pairs"]), len(config["settings"])
    tests = sum(
        pairs * settings * len(m["seed_modes"]) for m in methods.values() if m["family"] == "test"
    )
    assert tests == 56  # the power analysis in the config is for alpha 0.01/56
    assert config["expected_cases"] == {"control": 28, "test": 56, "must_fail": 24}
    assert set(config["statistics"]["delta_per_setting"]) == set(config["settings"])


@pytest.mark.parametrize("name", ["conformance_vllm_1a.yaml", "conformance_vllm_1b.yaml"])
def test_follow_up_configs_state_the_cases_they_build(name: str) -> None:
    """expected_cases equals what the driver builds from methods, settings and pairs."""
    config = yaml.safe_load(CONFIG.with_name(name).read_text())
    pairs, settings = len(config["oracle"]["pairs"]), len(config["settings"])
    excluded = len(config["must_fail_excludes"])
    counts = {"control": 0, "test": 0, "must_fail": 0}
    for method in config["methods"].values():
        kept = settings - (excluded if method["family"] == "must_fail" else 0)
        counts[method["family"]] += pairs * kept * len(method["seed_modes"])
    assert counts == config["expected_cases"]
    assert set(config["statistics"]["delta_per_setting"]) == set(config["settings"])


def test_unseeded_plain_cases_must_draw_every_token_on_the_fused_path() -> None:
    """A plain test case is invalid unless FlashInfer drew one row per token."""
    suite = {"plan": {"cases": ["a", "b"]}, "cases": [{"name": x, "status": "ran"} for x in "ab"]}
    counters = {"a": {"fused_rows": 8, "tokens": 8}, "b": {"fused_rows": 3, "tokens": 8}}
    decision = drv.decide(suite, [], counters, set(), frozen=True, fused_all={"a", "b"})
    assert decision["verdict"] == "INVALID"
    assert decision["invalid_reasons"] == ["fused sampler not used throughout: b 3 rows, 8 tokens"]
    counters["b"]["fused_rows"] = 8
    assert (
        drv.decide(suite, [], counters, set(), True, {"a", "b"})["verdict"]
        == "NO_DEVIATION_DETECTED"
    )
    zero = {"a": {"fused_rows": 0, "tokens": 0}}
    assert drv.decide(suite, [], zero, set(), True, {"a"})["verdict"] == "INVALID"


def test_fused_rows_counts_rows_through_the_wrapped_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FusedRows wraps vLLM's flashinfer_sample and counts the rows of each call."""
    module = types.ModuleType("vllm.v1.worker.gpu.sample.sampler")
    module.flashinfer_sample = lambda logits, k, p: logits.argmax(-1)  # type: ignore[attr-defined]
    package = types.ModuleType("vllm.v1.worker.gpu.sample")
    package.sampler = module  # type: ignore[attr-defined]
    for name in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample", package)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample.sampler", module)
    counter = drv.FusedRows()
    counter.install()
    module.flashinfer_sample(torch.zeros(5, 16), None, None)  # type: ignore[attr-defined]
    module.flashinfer_sample(torch.zeros(2, 16), None, None)  # type: ignore[attr-defined]
    assert counter.rows == 7


def test_fused_rule_covers_exactly_the_unseeded_plain_tests_when_required() -> None:
    """Only unseeded plain test cases must be fused, and only if the config requires it."""
    config = yaml.safe_load(CONFIG.with_name("conformance_vllm_1b.yaml").read_text())
    chosen = {
        (method, mode)
        for method, spec in config["methods"].items()
        for mode in spec["seed_modes"]
        if drv.must_draw_fused(config, method, mode)
    }
    assert chosen == {("plain", "unseeded")}
    main_config = yaml.safe_load(CONFIG.read_text())
    assert not any(
        drv.must_draw_fused(main_config, method, mode)
        for method, spec in main_config["methods"].items()
        for mode in spec["seed_modes"]
    )


def test_vllm_calls_flashinfer_sample_through_the_wrapped_module_name() -> None:
    """The counter patches the name vLLM's GPU sampler looks up when it draws."""
    sampler = pytest.importorskip("vllm.v1.worker.gpu.sample.sampler")
    names: set[str] = set()
    for value in vars(sampler.Sampler).values():
        code = getattr(value, "__code__", None)
        if code is not None:
            names.update(code.co_names)
    assert "flashinfer_sample" in names

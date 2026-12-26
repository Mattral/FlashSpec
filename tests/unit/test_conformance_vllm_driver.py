"""Tests for scripts/conformance_vllm.py without vLLM: decision rule, greedy check, counters."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from flashspec.conformance import VLLM_SEED_STRIDE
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
        CONFIG.with_name("conformance_vllm_2.yaml"),
        CONFIG.with_name("conformance_vllm_3a.yaml"),
        CONFIG.with_name("conformance_vllm_4.yaml"),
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


CONFIG_2 = CONFIG.with_name("conformance_vllm_2.yaml")


def _plan(path: Path) -> tuple[dict[str, Any], list[tuple[str, str, str, str]]]:
    config = yaml.safe_load(path.read_text())
    names = (list(config[k]) for k in ("methods", "settings"))
    return config, drv.plan_methods(config, list(config["oracle"]["pairs"]), *names)


@pytest.mark.parametrize("name", ["1", "1a", "1b", "2", "3", "3a", "4"])
def test_plan_matches_the_counts_each_config_states(name: str) -> None:
    """The planned cases per family equal expected_cases, without duplicates."""
    config, plan = _plan(CONFIG.with_name(f"conformance_vllm_{name}.yaml"))
    assert len(set(plan)) == len(plan)
    counts = dict.fromkeys(config["expected_cases"], 0)
    for _, method, _, _ in plan:
        counts[config["methods"][method]["family"]] += 1
    assert counts == config["expected_cases"]


def test_the_graph_repeat_changes_only_what_it_says() -> None:
    """conformance_vllm_3a keeps the engine, patch, oracle and load of conformance_vllm_3."""
    first, _ = _plan(CONFIG.with_name("conformance_vllm_3.yaml"))
    repeat, plan = _plan(CONFIG.with_name("conformance_vllm_3a.yaml"))
    for config in (first, repeat):
        del config["engine"]["image"]  # a comment on the environment
    for key in ("engine", "prompt", "new_tokens", "wave", "min_graph_share"):
        assert repeat[key] == first[key], key
    assert repeat["oracle"]["pairs"] == {"close": first["oracle"]["pairs"]["close"]}
    assert repeat["methods"]["prob-block"] == first["methods"]["prob-block"]
    assert [m for _, m, _, _ in plan] == ["plain-eager", "prob-block", "prob-fly"]
    built = drv.speculative_config(
        repeat["methods"]["prob-fly"]["spec"], repeat["engine"], Path("/o")
    )
    assert (built["method"], built["rejection_sample_method"]) == ("draft_model", "fly")


def test_stored_vllm_runs_have_the_plan_built_today() -> None:
    """The case names and their order in the frozen reports have not changed."""
    results = CONFIG.parents[1] / "results" / "conformance_vllm"
    for label, name in (("a10g-main", "1"), ("a10g-1a", "1a"), ("a10g-1b", "1b"), ("a10g-2", "2")):
        _, plan = _plan(CONFIG.with_name(f"conformance_vllm_{name}.yaml"))
        paths = list((results / label).glob("*/report.json"))
        assert paths, label
        for path in paths:
            stored = json.loads(path.read_text())["suite"]["plan"]["cases"]
            assert stored == ["/".join(case) for case in plan]


def test_speculative_config_names_a_draft_model_only_for_draft_model() -> None:
    """The key "model" means the draft model, which n-gram and suffix drafts do not have."""
    config, _ = _plan(CONFIG_2)
    built = {
        m: drv.speculative_config(s["spec"], config["engine"], Path("/o"))
        for m, s in config["methods"].items()
        if s["spec"] is not None
    }
    assert built["ngram"] == {
        "method": "ngram",
        "num_speculative_tokens": 3,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 3,
    }
    assert built["suffix"] == {"method": "suffix", "num_speculative_tokens": 3}
    assert built["prob-block"]["model"] == "/o/draft"
    assert built["prob-block"]["method"] == "draft_model"


def test_dropping_control_switches_the_named_settings_off() -> None:
    """The engine gets the case's settings without the penalties, and only those change."""
    seen = []

    class Inner:
        def sample_many(self, *args: Any) -> list[tuple[int, ...]]:  # noqa: ANN401
            seen.append(args)
            return [(1,)]

    control = drv.Dropping(Inner(), ["presence_penalty", "frequency_penalty"])
    on = drv.SamplingSettings(temperature=0.8, repetition_penalty=1.1, frequency_penalty=0.5)
    assert control.sample_many("prompt", 4, on, 7, 9) == [(1,)]
    off = drv.SamplingSettings(temperature=0.8, repetition_penalty=1.1)
    assert seen == [("prompt", 4, off, 7, 9)]
    with pytest.raises(ValueError, match="nothing would be dropped"):
        control.sample_many("prompt", 4, off, 7, 9)


@pytest.mark.parametrize("accepted", [[500, 200, 99], [500, 200], [], None])
def test_too_few_accepted_drafts_make_the_run_invalid(accepted: list[int] | None) -> None:
    """Without accepted drafts at a position, a pass says nothing about that position."""
    suite = {"plan": {"cases": ["a"]}, "cases": [{"name": "a", "status": "ran"}]}
    record: dict[str, Any] = {"draft_tokens": 9}
    if accepted is not None:
        record["accepted_tokens_per_pos"] = accepted

    def verdict(floor: list[float]) -> dict[str, Any]:
        return drv.decide(suite, [], {"a": record}, {"a"}, True, accept_floor={"a": floor})

    decision = verdict([100.0, 100.0, 100.0])
    assert decision["verdict"] == "INVALID"
    assert "too few accepted drafts: a" in decision["invalid_reasons"][0]
    record["accepted_tokens_per_pos"] = [100, 0, 0]
    assert verdict([100.0, 0.0, 0.0])["verdict"] == "NO_DEVIATION_DETECTED"


@pytest.mark.parametrize(
    ("eager", "mode", "verdict"),
    [
        (False, "FULL", "NO_DEVIATION_DETECTED"),
        (False, "NONE", "INVALID"),
        (False, None, "INVALID"),
        (True, "NONE", "NO_DEVIATION_DETECTED"),
    ],
)
def test_an_engine_without_cuda_graphs_is_invalid_unless_eager(
    eager: bool, mode: str | None, verdict: str
) -> None:
    """The mode is read from the engine's resolved config, by enum name."""
    enum = types.SimpleNamespace(name=mode) if mode else None
    compilation = types.SimpleNamespace(cudagraph_mode=enum, cudagraph_capture_sizes=[1])
    config = types.SimpleNamespace(compilation_config=compilation)
    llm = types.SimpleNamespace(llm_engine=types.SimpleNamespace(vllm_config=config))
    info = drv.engine_info(llm, eager)
    assert info["cudagraph_mode"] == mode
    suite = {"plan": {"cases": ["a"]}, "cases": [{"name": "a", "status": "ran"}]}
    assert drv.decide(suite, [], {}, set(), True, engines={"p/m": info})["verdict"] == verdict


class _FakeLLM:
    """A vLLM whose speculative engines propose three drafts per request and accept them all.

    It samples the exact distribution of the served weights, or ignores the output penalties
    when it speculates and ``broken`` is set.
    """

    broken = False
    rejects_third = False
    keeps_scale = True
    graph_mode = "FULL"
    batch_modes: list[str] | None = None  # the modes one generate call reports, if not usual
    built: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
        import torch
        from transformers import AutoModelForCausalLM

        type(self).built.append(kwargs)
        self.spec = kwargs.get("speculative_config")
        self.model = AutoModelForCausalLM.from_pretrained(
            kwargs["model"], dtype=torch.float32
        ).eval()
        self.requests = 0
        mode = types.SimpleNamespace(cudagraph_mode=self.graph_mode, cudagraph_capture_sizes=[1])
        scale = (self.spec or {}).get("draft_temperature_scale") if self.keeps_scale else None
        held = types.SimpleNamespace(draft_temperature_scale=scale)
        self.mistake: str | None = None
        self.llm_engine = types.SimpleNamespace(
            vllm_config=types.SimpleNamespace(compilation_config=mode, speculative_config=held),
            logger_manager=types.SimpleNamespace(record=lambda **kw: None),
        )
        self.eager = kwargs["enforce_eager"]
        self.mixed = "max_num_seqs" in kwargs
        self.laws: dict[Any, Any] = {}

    def collective_rpc(self, method: str, args: tuple[str, ...]) -> list[str]:
        assert method == "draft_at_wrong_temperature"
        (self.mistake,) = args
        return [args[0]]

    def generate(self, prompts: Any, params: Any, use_tqdm: bool = True) -> list[Any]:  # noqa: ANN401
        import torch

        from flashspec.conformance import exact_continuations

        if isinstance(params, list) and len({p.temperature for p in params}) > 1:
            own = self.generate(prompts[::2], params[::2])  # every second request is a companion
            other = [types.SimpleNamespace(token_ids=[0] * p.max_tokens) for p in params[1::2]]
            pairs = zip(own, other, strict=True)
            return [x for a, b in pairs for x in (a, types.SimpleNamespace(outputs=[b]))]
        self.requests += len(prompts)
        usual = ["PIECEWISE"] * 4 if self.mixed else ["PIECEWISE", "FULL", "FULL", "FULL"]
        for mode in ["NONE"] * 4 if self.eager else self.batch_modes or usual:
            self._record(types.SimpleNamespace(runtime_mode=f"CUDAGraphMode.{mode}"))
        self._record(None)  # vLLM ends a call with a step that runs no tokens
        params = params if isinstance(params, list) else [params]
        prompt, p = prompts[0].prompt_token_ids, params[0]
        if p.temperature == 0:
            path, _ = drv.greedy_path(self.model, prompt, p.max_tokens)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=path)])]
        ignore = self.broken and self.spec is not None
        fly = (self.spec or {}).get("rejection_sample_method") == "fly"
        settings = drv.SamplingSettings(
            temperature=5.0 if fly or self.mistake else p.temperature,
            top_p=p.top_p,
            repetition_penalty=p.repetition_penalty,
            presence_penalty=0.0 if ignore else p.presence_penalty,
            frequency_penalty=0.0 if ignore else p.frequency_penalty,
        )
        if settings not in self.laws:
            exact = exact_continuations(
                self.model, torch.tensor(prompt), p.max_tokens, settings, None
            )
            self.laws[settings] = (list(exact), torch.tensor(list(exact.values())))
        conts, probs = self.laws[settings]
        seeds = {q.seed for q in params}
        assert len(seeds) == len(params)
        gen = torch.Generator().manual_seed(p.seed)
        picks = torch.multinomial(probs, len(params), replacement=True, generator=gen)
        return [
            types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=conts[i])])
            for i in picks.tolist()
        ]

    def _record(self, graph: Any) -> None:  # noqa: ANN401
        stats = types.SimpleNamespace(cudagraph_stats=graph)
        self.llm_engine.logger_manager.record(scheduler_stats=stats, iteration_stats=None)

    def get_metrics(self) -> list[Any]:
        if self.spec is None:
            return []
        name = "vllm:spec_decode_num_"
        no_third = self.rejects_third or "/wide/" in str(self.spec)
        return [
            types.SimpleNamespace(name=f"{name}draft_tokens", value=3 * self.requests),
            types.SimpleNamespace(
                name=f"{name}accepted_tokens_per_pos",
                # like a real draft model of the wide pair: no third draft is ever accepted
                values=[self.requests] * 2 + [0 if no_third else self.requests],
            ),
        ]


def _install_fake_vllm(
    monkeypatch: pytest.MonkeyPatch, out: Path, *args: str, config: Path = CONFIG_2
) -> None:
    """Put the fake vLLM in place and set the driver's command line."""
    vllm = types.ModuleType("vllm")
    inputs = types.ModuleType("vllm.inputs")
    version = yaml.safe_load(config.read_text())["engine"]["vllm"]
    vllm.__version__ = version  # type: ignore[attr-defined]
    vllm.__file__ = str(out / "vllm" / "__init__.py")
    vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    vllm.SamplingParams = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]
    inputs.TokensPrompt = lambda **kw: types.SimpleNamespace(**kw)  # type: ignore[attr-defined]
    vllm.inputs = inputs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    monkeypatch.setattr(_FakeLLM, "built", [])
    argv = ["x", "--config", str(config), "--out", str(out), "--n", "2000", *args]
    monkeypatch.setattr(sys, "argv", argv)


@pytest.mark.skipif(
    __import__("torch").backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
@pytest.mark.parametrize(
    ("attribute", "value", "reason"),
    [
        ("rejects_third", True, "too few accepted drafts: close/ngram/seeded/T1"),
        ("graph_mode", "NONE", "no CUDA graphs: close/ngram"),
    ],
)
def test_the_driver_voids_a_run_without_accepted_drafts_or_graphs(
    attribute: str, value: str | bool, reason: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() passes the acceptance floors and the engines' graph modes on to the decision."""
    monkeypatch.setattr(_FakeLLM, attribute, value)
    args = ("--settings", "T1", "--pairs", "close", "--methods", "ngram")
    _install_fake_vllm(monkeypatch, tmp_path, *args)
    drv.main()
    decision = json.loads((tmp_path / "report.json").read_text())["decision"]
    assert decision["verdict"] == "INVALID"
    assert any(x.startswith(reason) for x in decision["invalid_reasons"])


@pytest.mark.skipif(
    __import__("torch").backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
@pytest.mark.parametrize("broken", [False, True])
def test_the_whole_driver_with_config_2(
    broken: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end on a fake vLLM: engines, plan, dropped penalties, counters and decision."""
    monkeypatch.setattr(_FakeLLM, "broken", broken)
    _install_fake_vllm(monkeypatch, tmp_path, "--settings", "T1,freq1", "--seed", "7")
    drv.main()
    report = json.loads((tmp_path / "report.json").read_text())
    decision = report["decision"]
    assert decision["invalid_reasons"] == []
    drafts = ("prob-standard", "prob-block")
    engines = ["wide/" + m for m in drafts]
    speculative = [
        "close/" + m for m in ("ngram", "ngram-block", "suffix", "suffix-local", *drafts)
    ]
    if broken:
        assert decision["verdict"] == "FINDING"
        assert decision["findings"] == [f"{m}/seeded/freq1" for m in engines + speculative]
    else:
        assert decision["verdict"] == "NO_DEVIATION_DETECTED"
    cases = {c["name"]: c for c in report["suite"]["cases"]}
    assert len(cases) == 21 and decision["frozen"] is False
    assert cases["close/dropped-penalties/seeded/freq1"]["verdict"] == "fail"
    assert [g["name"] for g in report["greedy"]] == [
        f"{m}/greedy" for m in (*engines, "close/plain", *speculative)
    ]
    assert len(_FakeLLM.built) == 11 and len({b["seed"] for b in _FakeLLM.built}) == 11
    assert all(b["enforce_eager"] is False for b in _FakeLLM.built)
    methods = [b.get("speculative_config", {}).get("method") for b in _FakeLLM.built]
    draft = ["draft_model"] * 2
    assert methods == [*draft, None, "ngram", "ngram", "suffix", "suffix", *draft, None, "ngram"]
    assert len(report["engines"]) == 11
    assert _FakeLLM.built[0]["seed"] == 7005 and report["suite"]["plan"]["seed"] == 7


@pytest.mark.skipif(
    __import__("torch").backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
@pytest.mark.parametrize("used", [True, False])
def test_config_3_counts_the_batches_that_ran_on_graphs(
    used: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Graphs that are enabled but not used void the run; the eager control must use none."""
    config = CONFIG.with_name("conformance_vllm_3.yaml")
    monkeypatch.setattr(drv, "require_patched", lambda root, patch: patch["sha256"]["after"])
    monkeypatch.setattr(_FakeLLM, "batch_modes", None if used else ["NONE", "NONE", "NONE", "FULL"])
    methods = "plain-eager,plain,ngram,ngram-mixed,ngram-fly"
    args = ("--settings", "T1", "--pairs", "close", "--methods", methods)
    _install_fake_vllm(monkeypatch, tmp_path, *args, config=config)
    drv.main()
    report = json.loads((tmp_path / "report.json").read_text())
    modes = {
        name.split("/")[1]: counters["batches_by_graph_mode"]
        for name, counters in report["spec_counters"].items()
    }
    assert modes["plain-eager"] == {"NONE": 4 * 42, "no_batch": 42}  # 2000 requests in waves of 48
    assert [b["enforce_eager"] for b in _FakeLLM.built] == [True, False, False, False, False]
    assert all(b["cudagraph_metrics"] is True for b in _FakeLLM.built)
    decision = report["decision"]
    if used:
        assert modes["ngram"] == {"PIECEWISE": 42, "FULL": 126, "no_batch": 42}
        assert modes["ngram-mixed"] == {"PIECEWISE": 4, "no_batch": 1}  # one call, no waves
        assert decision["verdict"] == "NO_DEVIATION_DETECTED", decision
    else:
        assert decision["verdict"] == "INVALID"
        voided = [x.split(": ")[1].split("/")[1] for x in decision["invalid_reasons"]]
        assert voided == ["ngram-fly", "ngram-mixed", "ngram", "plain"]


@pytest.mark.parametrize(
    ("batches", "floor", "valid"),
    [
        ({"FULL": 3, "PIECEWISE": 1}, {"any": 0.99, "FULL": 0.5}, True),
        ({"FULL": 3, "PIECEWISE": 1, "NONE": 1}, {"any": 0.99}, False),
        ({"FULL": 1, "PIECEWISE": 3}, {"any": 0.99, "FULL": 0.5}, False),
        ({"FULL": 3, "PIECEWISE": 1, "no_batch": 9}, {"any": 0.99, "FULL": 0.5}, True),
        ({"no_batch": 9}, {"any": 0.0}, False),
        ({"NONE": 5, "no_batch": 2}, None, True),
        ({"NONE": 5, "FULL": 1}, None, False),
        ({}, None, False),
        ({}, {"any": 0.0}, False),
    ],
)
def test_graph_rule(batches: dict[str, int], floor: dict[str, float] | None, valid: bool) -> None:
    """Shares are over batches, not empty steps; an engine without graphs must report none."""
    suite = {"plan": {"cases": ["a"]}, "cases": [{"name": "a", "status": "ran"}]}
    counters = {"a": {"batches_by_graph_mode": batches}}
    decision = drv.decide(suite, [], counters, set(), True, graph_floor={"a": floor})
    assert decision["verdict"] == ("NO_DEVIATION_DETECTED" if valid else "INVALID")


@pytest.mark.parametrize("name", ["1", "1a", "1b", "2", "3", "3a", "4"])
def test_no_two_requests_of_a_run_share_a_draft_step_seed(name: str) -> None:
    """Mixing in draft step t as seed ^ (t << 32) must not map one case onto another."""
    config, plan = _plan(CONFIG.with_name(f"conformance_vllm_{name}.yaml"))
    first = config["statistics"]["seed"]
    assert config["statistics"]["n_per_case"] <= VLLM_SEED_STRIDE
    blocks = [
        (seed * VLLM_SEED_STRIDE ^ (step << 32)) // VLLM_SEED_STRIDE
        for seed in range(first, first + len(plan))
        for step in range(config["engine"]["num_speculative_tokens"] + 1)
    ]
    assert len(set(blocks)) == len(blocks)

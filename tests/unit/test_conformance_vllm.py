"""Tests for the vLLM adapter and the batched and must-fail paths of the runner.

vLLM is not installed in CI, so a fake ``vllm`` module stands in for it. The
fake ``LLM`` draws each request from the exact distribution of a given model,
seeded by the request's own seed, so the real reference and statistics run end
to end. The adapter's mapping is checked on the recorded ``SamplingParams``.
"""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import LlamaForCausalLM

from flashspec.conformance import (
    VLLM_SEED_STRIDE,
    Case,
    OracleSpec,
    SamplingSettings,
    UnsupportedSettingError,
    build_oracle_pair,
    exact_continuations,
    run_case,
    run_suite,
    vllm_engine,
)
from flashspec.conformance.suites import DEFAULT_PROMPT

PROMPT = torch.tensor(DEFAULT_PROMPT, dtype=torch.long)
Pair = tuple[LlamaForCausalLM, LlamaForCausalLM]


@pytest.fixture(scope="module")
def pair() -> Pair:
    """One default oracle pair, shared by the module."""
    return build_oracle_pair(OracleSpec())


class _SamplingParams:
    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
        self.__dict__.update(kwargs)


@dataclass
class _TokensPrompt:
    prompt_token_ids: list[int]


@pytest.fixture
def fake_vllm(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Install a minimal ``vllm`` module with SamplingParams and TokensPrompt."""
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = _SamplingParams  # type: ignore[attr-defined]
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = _TokensPrompt  # type: ignore[attr-defined]
    vllm.inputs = inputs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    yield


def _settings_of(params: _SamplingParams) -> SamplingSettings:
    """Map recorded SamplingParams back to kit settings (vLLM's 'off' values)."""
    return SamplingSettings(
        temperature=params.temperature,
        top_k=params.top_k or None,
        top_p=None if params.top_p == 1.0 else params.top_p,
        min_p=params.min_p or None,
        repetition_penalty=None if params.repetition_penalty == 1.0 else params.repetition_penalty,
        presence_penalty=params.presence_penalty or None,
        frequency_penalty=params.frequency_penalty or None,
    )


class _FakeLLM:
    """Draws each request from ``model``'s exact distribution with the request seed."""

    def __init__(self, model: LlamaForCausalLM) -> None:
        self.model = model
        self.calls: list[tuple[list[Any], list[_SamplingParams]]] = []
        self._exact: dict[tuple[Any, ...], tuple[list[tuple[int, ...]], torch.Tensor]] = {}

    def generate(
        self, prompts: list[Any], params: list[_SamplingParams], use_tqdm: bool = True
    ) -> list[Any]:
        self.calls.append((prompts, params))
        out = []
        for prompt, p in zip(prompts, params, strict=True):
            settings = _settings_of(p)
            eos = p.stop_token_ids[0] if p.stop_token_ids else None
            key = (tuple(prompt.prompt_token_ids), p.max_tokens, settings, eos)
            if key not in self._exact:
                exact = exact_continuations(
                    self.model, torch.tensor(prompt.prompt_token_ids), p.max_tokens, settings, eos
                )
                conts = list(exact)
                self._exact[key] = (conts, torch.tensor([exact[c] for c in conts]))
            conts, probs = self._exact[key]
            gen = torch.Generator().manual_seed(p.seed if p.seed is not None else 12345)
            pick = conts[int(torch.multinomial(probs, 1, generator=gen))]
            out.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=list(pick))]))
        return out


def test_settings_map_to_vllm_off_values(fake_vllm: None, pair: Pair) -> None:
    """Unset kit settings become vLLM's 'off' values; set ones pass through."""
    target, _ = pair
    llm = _FakeLLM(target)
    sampler = vllm_engine(llm)
    sampler.sample_many(PROMPT, 2, SamplingSettings(), 3, seed=0)  # type: ignore[attr-defined]
    sampler.sample_many(  # type: ignore[attr-defined]
        PROMPT,
        2,
        SamplingSettings(temperature=0.7, top_k=4, top_p=0.8, repetition_penalty=1.3),
        3,
        seed=0,
    )
    sampler.sample_many(PROMPT, 2, SamplingSettings(min_p=0.1), 3, seed=0)  # type: ignore[attr-defined]
    off, on = llm.calls[0][1][0], llm.calls[1][1][0]
    assert (off.temperature, off.top_k, off.top_p, off.min_p, off.repetition_penalty) == (
        1.0,
        0,
        1.0,
        0.0,
        1.0,
    )
    assert (on.temperature, on.top_k, on.top_p, on.min_p, on.repetition_penalty) == (
        0.7,
        4,
        0.8,
        0.0,
        1.3,
    )
    assert llm.calls[2][1][0].min_p == 0.1
    assert off.max_tokens == 2 and off.detokenize is False and off.n == 1
    assert llm.calls[0][0][0].prompt_token_ids == PROMPT.tolist()


def test_request_seeds_are_distinct_and_cases_do_not_overlap(fake_vllm: None, pair: Pair) -> None:
    """Each request gets its own seed, and two cases' seed blocks are disjoint."""
    target, _ = pair
    llm = _FakeLLM(target)
    sampler = vllm_engine(llm)
    sampler.sample_many(PROMPT, 2, SamplingSettings(), 50, seed=0)  # type: ignore[attr-defined]
    sampler.sample_many(PROMPT, 2, SamplingSettings(), 50, seed=1)  # type: ignore[attr-defined]
    first = [p.seed for p in llm.calls[0][1]]
    second = [p.seed for p in llm.calls[1][1]]
    assert len(set(first)) == 50 and len(set(second)) == 50
    assert not set(first) & set(second)
    assert second[0] == VLLM_SEED_STRIDE


def test_unseeded_mode_leaves_seeds_unset(fake_vllm: None, pair: Pair) -> None:
    """Unseeded mode is vLLM's default user path: seed=None on every request."""
    target, _ = pair
    llm = _FakeLLM(target)
    vllm_engine(llm, seeded=False).sample_many(  # type: ignore[attr-defined]
        PROMPT, 2, SamplingSettings(), 5, seed=0
    )
    assert all(p.seed is None for p in llm.calls[0][1])


def test_bad_n_and_seed_are_refused(fake_vllm: None, pair: Pair) -> None:
    """The sample count must fit in a seed block; seeds must be non-negative."""
    sampler = vllm_engine(_FakeLLM(pair[0]))
    with pytest.raises(ValueError, match="n must be"):
        sampler.sample_many(PROMPT, 2, SamplingSettings(), VLLM_SEED_STRIDE, seed=0)  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="non-negative"):
        sampler.sample_many(PROMPT, 2, SamplingSettings(), 5, seed=-1)  # type: ignore[attr-defined]


def test_temperature_zero_is_unsupported(fake_vllm: None, pair: Pair) -> None:
    """Greedy decoding is not a chi-square case; it is recorded as unsupported."""
    target, _ = pair
    sampler = vllm_engine(_FakeLLM(target))
    with pytest.raises(UnsupportedSettingError, match="token by token"):
        sampler(PROMPT, 2, SamplingSettings(temperature=0.0))


def test_batched_case_passes_with_a_correct_engine(fake_vllm: None, pair: Pair) -> None:
    """run_case draws a whole case in one generate call, and a correct engine passes."""
    target, _ = pair
    llm = _FakeLLM(target)
    case = Case("vllm-plain", lambda: vllm_engine(llm), SamplingSettings(top_k=4), control=True)
    record = run_case(case, target, PROMPT, new_tokens=2, n=600, seed=0)
    assert record["status"] == "ran" and record["batched"] is True
    assert len(llm.calls) == 1 and len(llm.calls[0][1]) == 600
    assert record["gof"]["impossible_samples"] == 0
    assert record["gof"]["p_value"] > 0.01


def test_batched_case_fails_with_a_wrong_engine(fake_vllm: None, pair: Pair) -> None:
    """An engine drawing from the draft is caught through the batched path too."""
    target, draft = pair
    case = Case("vllm-wrong", lambda: vllm_engine(_FakeLLM(draft)), SamplingSettings())
    record = run_case(case, target, PROMPT, new_tokens=2, n=600, seed=0)
    assert record["gof"]["p_value"] < 1e-6


class _ShortBatch:
    def __call__(self, *args: Any) -> tuple[int, ...]:  # noqa: ANN401
        raise AssertionError("not used")

    def sample_many(self, *args: Any) -> list[tuple[int, ...]]:  # noqa: ANN401
        return [(1, 2)]


class _Constant:
    """Return n copies of one continuation (for tests that fake the statistic)."""

    def sample_many(
        self,
        prompt_ids: torch.Tensor,
        new_tokens: int,
        settings: SamplingSettings,
        n: int,
        seed: int,
    ) -> list[tuple[int, ...]]:
        return [(0,) * new_tokens] * n

    def __call__(
        self, prompt_ids: torch.Tensor, new_tokens: int, settings: SamplingSettings
    ) -> tuple[int, ...]:
        return (0,) * new_tokens


class _Refuses:
    def __call__(self, *args: Any) -> tuple[int, ...]:  # noqa: ANN401
        raise UnsupportedSettingError("this engine cannot run the setting")


def test_short_batch_is_an_error(pair: Pair) -> None:
    """A sampler returning fewer samples than asked is an error, not a smaller case."""
    target, _ = pair
    case = Case("short", lambda: _ShortBatch(), SamplingSettings())
    with pytest.raises(RuntimeError, match="returned 1 of 5"):
        run_case(case, target, PROMPT, new_tokens=2, n=5, seed=0)


def test_case_cannot_be_control_and_must_fail() -> None:
    """The two control kinds are exclusive."""
    with pytest.raises(ValueError, match="cannot be both"):
        Case("x", lambda: _ShortBatch(), SamplingSettings(), control=True, must_fail=True)


def _suite(fake: _FakeLLM, wrong: _FakeLLM, target: LlamaForCausalLM) -> dict[str, Any]:
    cases = [
        Case("control", lambda: vllm_engine(fake), SamplingSettings(), control=True),
        Case("must-fail", lambda: vllm_engine(wrong), SamplingSettings(), must_fail=True),
        Case("test", lambda: vllm_engine(fake), SamplingSettings(top_k=4)),
    ]
    return run_suite("fake", cases, target, PROMPT, new_tokens=2, n=600, seed=0)


def test_suite_is_valid_when_the_must_fail_control_fails(fake_vllm: None, pair: Pair) -> None:
    """A must-fail control that fails is the expected outcome; it is not a failure."""
    target, draft = pair
    report = _suite(_FakeLLM(target), _FakeLLM(draft), target)
    by_name = {r["name"]: r for r in report["cases"]}
    assert by_name["must-fail"]["verdict"] == "fail"
    assert report["verdict"] == "pass"
    assert report["failures"] == [] and report["invalid_reasons"] == []


def test_suite_is_invalid_when_the_must_fail_control_passes(fake_vllm: None, pair: Pair) -> None:
    """A must-fail control that passes means the test lacks power: invalid."""
    target, _ = pair
    report = _suite(_FakeLLM(target), _FakeLLM(target), target)
    assert report["verdict"] == "invalid"
    assert report["invalid_reasons"] == ["must-fail control passed: must-fail"]


def test_suite_lists_must_fail_controls_that_did_not_run(fake_vllm: None, pair: Pair) -> None:
    """An unsupported must-fail control is listed, so the report shows the missing check."""
    target, _ = pair
    fake = _FakeLLM(target)
    cases = [
        Case("control", lambda: vllm_engine(fake), SamplingSettings(), control=True),
        Case("refused", lambda: _Refuses(), SamplingSettings(), must_fail=True),
    ]
    report = run_suite("fake", cases, target, PROMPT, new_tokens=2, n=100, seed=0)
    assert report["must_fail_not_run"] == ["refused"]
    assert report["verdict"] == "invalid"
    assert report["invalid_reasons"] == [
        "no test case ran",
        "must-fail controls were declared but none ran",
    ]


@pytest.mark.parametrize(("must_fail_p", "valid"), [(0.004, True), (0.007, False)])
def test_must_fail_controls_face_the_strictest_test_threshold(
    pair: Pair, monkeypatch: pytest.MonkeyPatch, must_fail_p: float, valid: bool
) -> None:
    """With two tests the bar is 0.01 / 2: p = 0.007 would pass at alpha but fails the bar."""
    import flashspec.conformance.check as check_mod
    from flashspec.conformance.stats import GoodnessOfFit

    target, _ = pair
    p_by_name = {"control": 0.5, "test-1": 0.5, "test-2": 0.5, "must-fail": must_fail_p}
    order = iter(p_by_name.values())

    def fake_gof(*_: object) -> GoodnessOfFit:
        return GoodnessOfFit(
            n=10,
            bins=2,
            statistic=1.0,
            df=1,
            p_value=next(order),
            tv_binned=0.0,
            tv_null_q99=0.1,
            impossible_samples=0,
        )

    monkeypatch.setattr(check_mod, "chi_square_gof", fake_gof)
    plain = _Constant
    cases = [
        Case("control", plain, SamplingSettings(), control=True),
        Case("test-1", plain, SamplingSettings()),
        Case("test-2", plain, SamplingSettings()),
        Case("must-fail", plain, SamplingSettings(), must_fail=True),
    ]
    report = run_suite("fake", cases, target, PROMPT, new_tokens=1, n=10, seed=0)
    assert report["must_fail_alpha"] == 0.005
    assert (report["verdict"] != "invalid") is valid


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        (SamplingSettings(temperature=0.005), "temperature"),
        (SamplingSettings(temperature=2.5), "temperature"),
        (SamplingSettings(top_p=0.8, min_p=0.1), "min_p before top_p"),
    ],
)
def test_settings_vllm_samples_differently_are_unsupported(
    fake_vllm: None, pair: Pair, settings: SamplingSettings, match: str
) -> None:
    """Settings vLLM clamps, rejects or orders differently are not tested."""
    sampler = vllm_engine(_FakeLLM(pair[0]))
    with pytest.raises(UnsupportedSettingError, match=match):
        sampler(PROMPT, 2, settings)


def test_single_calls_never_repeat_a_seed(fake_vllm: None, pair: Pair) -> None:
    """Repeated single calls differ in their seeds, also after vLLM mixes in the draft step."""
    llm = _FakeLLM(pair[0])
    sampler = vllm_engine(llm)
    for _ in range(300):
        sampler(PROMPT, 2, SamplingSettings())
    seeds = [params[0].seed ^ (step << 32) for _, params in llm.calls for step in range(4)]
    assert len(set(seeds)) == 1200


@pytest.fixture(scope="module")
def eos_pair() -> Pair:
    """Build an oracle pair whose generation stops at token 5."""
    return build_oracle_pair(OracleSpec(eos_token_id=5))


def test_eos_is_passed_and_eos_cases_pass(fake_vllm: None, eos_pair: Pair) -> None:
    """The oracle's EOS becomes stop_token_ids, and early-ending samples are scored."""
    target, _ = eos_pair
    llm = _FakeLLM(target)
    case = Case("vllm-eos", lambda: vllm_engine(llm, eos_token_id=5), SamplingSettings())
    record = run_case(case, target, PROMPT, new_tokens=3, n=600, seed=0)
    assert llm.calls[0][1][0].stop_token_ids == [5]
    assert record["gof"]["impossible_samples"] == 0
    assert record["gof"]["p_value"] > 0.01


class _NoEosLLM(_FakeLLM):
    """Returns every sample one token short, as a missing max_tokens or EOS setup would."""

    def generate(
        self, prompts: list[Any], params: list[_SamplingParams], use_tqdm: bool = True
    ) -> list[Any]:
        out = super().generate(prompts, params, use_tqdm)
        for o in out:
            o.outputs[0].token_ids = o.outputs[0].token_ids[:-1]
        return out


def test_wrong_lengths_are_a_setup_error_not_a_failure(fake_vllm: None, pair: Pair) -> None:
    """Outputs neither full-length nor ending in EOS raise instead of being scored."""
    sampler = vllm_engine(_NoEosLLM(pair[0]))
    with pytest.raises(RuntimeError, match="expected 2"):
        sampler.sample_many(PROMPT, 2, SamplingSettings(), 3, seed=0)  # type: ignore[attr-defined]


def test_checkpoint_receives_the_partial_report_after_every_case(
    fake_vllm: None, pair: Pair
) -> None:
    """A long run can save its report as it goes."""
    target, draft = pair
    seen: list[int] = []
    cases = [
        Case("control", lambda: vllm_engine(_FakeLLM(target)), SamplingSettings(), control=True),
        Case("test", lambda: vllm_engine(_FakeLLM(target)), SamplingSettings(top_k=4)),
    ]
    run_suite(
        "fake",
        cases,
        target,
        PROMPT,
        new_tokens=2,
        n=100,
        seed=0,
        checkpoint=lambda report: seen.append(len(report["cases"])),
    )
    assert seen == [1, 2]


def test_suite_computes_each_reference_once_per_setting(
    fake_vllm: None, pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reference depends on the settings only, so engines sharing a setting share it."""
    import flashspec.conformance.check as check_mod

    target, _ = pair
    calls: list[SamplingSettings] = []
    real = check_mod.exact_continuations

    def counting(
        model: Any,  # noqa: ANN401
        ids: torch.Tensor,
        new: int,
        settings: SamplingSettings,
        eos: int | None = None,
    ) -> dict[tuple[int, ...], float]:
        calls.append(settings)
        return real(model, ids, new, settings, eos)

    monkeypatch.setattr(check_mod, "exact_continuations", counting)
    t1, k4 = SamplingSettings(), SamplingSettings(top_k=4)
    cases = [
        Case("a", lambda: vllm_engine(_FakeLLM(target)), t1, control=True),
        Case("b", lambda: vllm_engine(_FakeLLM(target)), k4, control=True),
        Case("c", lambda: vllm_engine(_FakeLLM(target)), t1),
        Case("d", lambda: vllm_engine(_FakeLLM(target)), k4),
    ]
    report = run_suite("fake", cases, target, PROMPT, new_tokens=2, n=100, seed=0)
    assert calls == [t1, k4]
    assert report["verdict"] == "pass"


def test_docs_vllm_example_runs_and_passes(
    fake_vllm: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The vLLM example in docs/conformance.md scores a correct engine as a pass."""
    text = (Path(__file__).resolve().parents[2] / "docs" / "conformance.md").read_text()
    code = next(b for b in re.findall(r"```python\n(.*?)```", text, re.S) if "vllm import LLM" in b)
    assert "n=20000" in code

    def fake_llm(model: str, **_: object) -> _FakeLLM:
        return _FakeLLM(LlamaForCausalLM.from_pretrained(model).float().eval())

    sys.modules["vllm"].LLM = fake_llm  # type: ignore[attr-defined]
    monkeypatch.chdir(tmp_path)
    scope: dict[str, Any] = {}
    exec(code.replace("n=20000", "n=600"), scope)  # noqa: S102
    assert scope["report"]["verdict"] == "pass"
    assert scope["report"]["cases"][0]["gof"]["df"] > 0


def test_output_penalties_match_a_hand_written_reference(pair: Pair) -> None:
    """Each step subtracts frequency * count + presence * (count > 0) over generated tokens.

    Order: repetition penalty (prompt and output), output penalties, temperature.
    """
    target, _ = pair
    settings = SamplingSettings(
        temperature=0.7, repetition_penalty=1.2, presence_penalty=0.5, frequency_penalty=0.9
    )
    exact = exact_continuations(target, PROMPT, 3, settings, None)
    prompt = PROMPT.tolist()
    for cont in [(3, 3, 3), (7, 11, 7), (5, 5, 0), (0, 1, 2)]:
        prob = 1.0
        for step, token in enumerate(cont):
            history = prompt + list(cont[:step])
            with torch.no_grad():
                logits = target(torch.tensor([history])).logits[0, -1].tolist()
            for t in range(len(logits)):
                if t in history:
                    logits[t] = logits[t] / 1.2 if logits[t] > 0 else logits[t] * 1.2
                count = cont[:step].count(t)
                logits[t] = (logits[t] - 0.9 * count - (0.5 if count else 0.0)) / 0.7
            prob *= float(torch.tensor(logits, dtype=torch.float64).softmax(-1)[token])
        assert exact[cont] == pytest.approx(prob, rel=1e-4)
    assert sum(exact.values()) == pytest.approx(1.0)


def test_output_penalties_reach_vllm_and_are_scored(fake_vllm: None, pair: Pair) -> None:
    """The adapter sends both penalties; an engine that ignores them fails."""
    target, _ = pair
    settings = SamplingSettings(presence_penalty=1.0, frequency_penalty=1.0)
    llm = _FakeLLM(target)
    good = run_case(
        Case("penalties", lambda: vllm_engine(llm), settings), target, PROMPT, 2, 3000, 5
    )
    assert good["passed_alone"] is True
    sent = llm.calls[0][1][0]
    assert (sent.presence_penalty, sent.frequency_penalty) == (1.0, 1.0)

    class Ignores(_FakeLLM):
        def generate(self, prompts: Any, params: Any, use_tqdm: bool = True) -> Any:  # noqa: ANN401
            for p in params:
                p.presence_penalty = p.frequency_penalty = 0.0
            return super().generate(prompts, params, use_tqdm)

    bad = Case("ignored", lambda: vllm_engine(Ignores(target)), settings)
    assert run_case(bad, target, PROMPT, 2, 3000, 5)["passed_alone"] is False


def test_other_adapters_refuse_output_penalties(pair: Pair) -> None:
    """transformers, FlashSpec and the SGLang adapter must not silently ignore them."""
    from flashspec.conformance import flashspec_engine, sglang_engine, transformers_plain

    target, draft = pair
    settings = SamplingSettings(frequency_penalty=0.5)
    engine = types.SimpleNamespace(server_args=None)
    for sampler in (
        transformers_plain(target),
        flashspec_engine(target, draft),
        sglang_engine(engine),
    ):
        with pytest.raises(UnsupportedSettingError, match="frequency_penalty"):
            sampler(PROMPT, 2, settings)
    with pytest.raises(ValueError, match="frequency_penalty"):
        settings.as_generate_kwargs()
    assert "frequency_penalty" not in SamplingSettings().as_generate_kwargs()


def test_requests_per_call_keeps_the_seeds_and_the_samples(fake_vllm: None, pair: Pair) -> None:
    """Groups change how many requests run together, not which request gets which seed."""
    target, _ = pair
    settings = SamplingSettings()
    llms = [_FakeLLM(target), _FakeLLM(target)]
    whole = vllm_engine(llms[0]).sample_many(PROMPT, 2, settings, 100, seed=3)  # type: ignore[attr-defined]
    groups = vllm_engine(llms[1], requests_per_call=48).sample_many(  # type: ignore[attr-defined]
        PROMPT, 2, settings, 100, seed=3
    )
    assert groups == whole
    assert [len(p) for _, p in llms[0].calls] == [100]  # type: ignore[attr-defined]
    assert [len(p) for _, p in llms[1].calls] == [48, 48, 4]  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="at least 1"):
        vllm_engine(llms[0], requests_per_call=0)

"""Tests for the SGLang adapter.

SGLang is not installed in CI, so a fake engine stands in for it. It draws each
request from the exact distribution of a given model, so the real reference and
statistics run end to end. The adapter's mapping is checked on the recorded
sampling parameters.
"""

from __future__ import annotations

import types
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
    sglang_engine,
)
from flashspec.conformance import engines as engines_mod
from flashspec.conformance.suites import DEFAULT_PROMPT

PROMPT = torch.tensor(DEFAULT_PROMPT, dtype=torch.long)
Pair = tuple[LlamaForCausalLM, LlamaForCausalLM]


@pytest.fixture(scope="module")
def pair() -> Pair:
    """One default oracle pair, shared by the module."""
    return build_oracle_pair(OracleSpec())


class _FakeEngine:
    """Draws each request from ``model``'s exact distribution; records calls in order."""

    def __init__(self, model: LlamaForCausalLM, busy: int = 0) -> None:
        self.model = model
        self.busy = busy  # flushes that fail before one succeeds
        self.log: list[tuple[str, int]] = []
        self.params: list[dict[str, Any]] = []
        self.prompts: list[list[int]] = []
        self.unseeded = torch.Generator().manual_seed(7)
        self.server_args: Any = None
        self._exact: dict[Any, tuple[list[tuple[int, ...]], torch.Tensor]] = {}

    def flush_cache(self) -> types.SimpleNamespace:
        self.busy -= 1
        ok = self.busy < 0
        self.log.append(("flush", int(ok)))
        return types.SimpleNamespace(success=ok)

    def generate(
        self, *, input_ids: list[list[int]], sampling_params: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self.log.append(("generate", len(input_ids)))
        self.params += sampling_params
        self.prompts += input_ids
        out = []
        for ids, p in zip(input_ids, sampling_params, strict=True):
            settings = SamplingSettings(
                temperature=p["temperature"],
                top_k=None if p["top_k"] == -1 else p["top_k"],
                top_p=None if p["top_p"] == 1.0 else p["top_p"],
                min_p=p["min_p"] or None,
            )
            eos = p["stop_token_ids"][0] if p["stop_token_ids"] else None
            key = (tuple(ids), p["max_new_tokens"], settings, eos)
            if key not in self._exact:
                exact = exact_continuations(
                    self.model, torch.tensor(ids), p["max_new_tokens"], settings, eos
                )
                conts = list(exact)
                self._exact[key] = (conts, torch.tensor([exact[c] for c in conts]))
            conts, probs = self._exact[key]
            seed = p["sampling_seed"]
            gen = self.unseeded if seed is None else torch.Generator().manual_seed(seed)
            pick = conts[int(torch.multinomial(probs, 1, generator=gen))]
            out.append({"output_ids": list(pick), "meta_info": {}})
        return out


def test_settings_map_to_sglang_off_values(pair: Pair) -> None:
    """Unset kit settings become SGLang's 'off' values; set ones pass through."""
    engine = _FakeEngine(pair[0])
    sampler = sglang_engine(engine)
    for settings in (
        SamplingSettings(),
        SamplingSettings(temperature=0.7, top_k=4),
        SamplingSettings(top_p=0.8, min_p=0.1),
    ):
        sampler.sample_many(PROMPT, 2, settings, 1, seed=0)  # type: ignore[attr-defined]
    keys = ("temperature", "top_k", "top_p", "min_p")
    assert [tuple(p[k] for k in keys) for p in engine.params] == [
        (1.0, -1, 1.0, 0.0),
        (0.7, 4, 1.0, 0.0),
        (1.0, -1, 0.8, 0.1),
    ]
    first = engine.params[0]
    assert first["max_new_tokens"] == 2 and first["n"] == 1
    assert first["ignore_eos"] is True and first["stop_token_ids"] is None
    assert engine.prompts[0] == PROMPT.tolist()


def test_seeds_are_distinct_per_request_and_case_or_unset(pair: Pair) -> None:
    """Seeded cases use disjoint seed blocks; unseeded requests carry no seed."""
    engine = _FakeEngine(pair[0])
    sampler = sglang_engine(engine)
    sampler.sample_many(PROMPT, 1, SamplingSettings(), 50, seed=0)  # type: ignore[attr-defined]
    sampler.sample_many(PROMPT, 1, SamplingSettings(), 50, seed=1)  # type: ignore[attr-defined]
    seeds = [p["sampling_seed"] for p in engine.params]
    assert len(set(seeds)) == 100 and seeds[50] == VLLM_SEED_STRIDE
    engine.params.clear()
    sglang_engine(engine, seeded=False)(PROMPT, 1, SamplingSettings())
    assert engine.params[0]["sampling_seed"] is None


def test_flush_every_flushes_before_each_group(pair: Pair) -> None:
    """Cold mode empties the caches before every group and keeps the sample count."""
    engine = _FakeEngine(pair[0])
    sampler = sglang_engine(engine, flush_every=4)
    samples = sampler.sample_many(PROMPT, 1, SamplingSettings(), 10, seed=3)  # type: ignore[attr-defined]
    assert len(samples) == 10
    assert engine.log == [
        ("flush", 1),
        ("generate", 4),
        ("flush", 1),
        ("generate", 4),
        ("flush", 1),
        ("generate", 2),
    ]
    assert len({p["sampling_seed"] for p in engine.params}) == 10
    warm = _FakeEngine(pair[0])
    sglang_engine(warm).sample_many(PROMPT, 1, SamplingSettings(), 10, seed=3)  # type: ignore[attr-defined]
    assert warm.log == [("generate", 10)]


def test_a_flush_waits_for_the_engine_and_never_gives_up_silently(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy engine is retried; one that never flushes is an error, not a warm run."""
    engine = _FakeEngine(pair[0], busy=2)
    sglang_engine(engine, flush_every=5)(PROMPT, 1, SamplingSettings())
    assert engine.log == [("flush", 0), ("flush", 0), ("flush", 1), ("generate", 1)]
    monkeypatch.setattr(engines_mod, "_SGLANG_FLUSH_TIMEOUT_S", 0.0)
    stuck = _FakeEngine(pair[0], busy=10**9)
    with pytest.raises(RuntimeError, match="flush_cache"):
        sglang_engine(stuck, flush_every=5)(PROMPT, 1, SamplingSettings())
    assert ("generate", 1) not in stuck.log
    with pytest.raises(ValueError, match="flush_every"):
        sglang_engine(engine, flush_every=0)


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        (SamplingSettings(temperature=0.0), "token by token"),
        (SamplingSettings(temperature=1e-7), "temperature"),
        (SamplingSettings(repetition_penalty=1.3), "generated tokens only"),
        (SamplingSettings(top_k=4, top_p=0.8), "before top_k"),
    ],
)
def test_settings_sglang_samples_differently_are_unsupported(
    pair: Pair, settings: SamplingSettings, match: str
) -> None:
    """Settings SGLang defines or orders differently are not scored."""
    with pytest.raises(UnsupportedSettingError, match=match):
        sglang_engine(_FakeEngine(pair[0]))(PROMPT, 2, settings)


def test_min_p_is_unsupported_only_with_speculation(pair: Pair) -> None:
    """SGLang refuses min_p on a speculative engine, so the adapter reports it as unsupported."""
    engine = _FakeEngine(pair[0])
    engine.server_args = types.SimpleNamespace(speculative_algorithm="NGRAM")
    with pytest.raises(UnsupportedSettingError, match="min_p with speculative"):
        sglang_engine(engine)(PROMPT, 2, SamplingSettings(min_p=0.1))
    assert len(sglang_engine(engine)(PROMPT, 2, SamplingSettings(top_p=0.8))) == 2
    engine.server_args.speculative_algorithm = None
    assert len(sglang_engine(engine)(PROMPT, 2, SamplingSettings(min_p=0.1))) == 2


def test_a_correct_engine_passes_and_a_wrong_one_fails(pair: Pair) -> None:
    """The adapter runs through the suite, in both seed modes and with flushes."""
    target, draft = pair
    good, bad = _FakeEngine(target), _FakeEngine(draft)
    cases = [
        Case("plain", lambda: sglang_engine(good), SamplingSettings(top_k=4), control=True),
        Case("cold", lambda: sglang_engine(good, flush_every=100), SamplingSettings()),
        Case("unseeded", lambda: sglang_engine(good, seeded=False), SamplingSettings(min_p=0.1)),
        Case("wrong", lambda: sglang_engine(bad), SamplingSettings(), must_fail=True),
    ]
    report = run_suite("sglang", cases, target, PROMPT, new_tokens=2, n=600, seed=0)
    assert report["verdict"] == "pass", report["invalid_reasons"]
    assert all(c["batched"] for c in report["cases"])


def test_eos_and_wrong_lengths(pair: Pair) -> None:
    """The oracle's EOS is a stop token kept in the output; short outputs raise."""
    target, _ = build_oracle_pair(OracleSpec(eos_token_id=5))
    engine = _FakeEngine(target)
    case = Case("eos", lambda: sglang_engine(engine, eos_token_id=5), SamplingSettings())
    record = run_case(case, target, PROMPT, new_tokens=3, n=600, seed=0)
    assert record["gof"]["impossible_samples"] == 0 and record["gof"]["p_value"] > 0.01
    params = engine.params[0]
    assert params["stop_token_ids"] == [5]
    assert params["ignore_eos"] is False and params["no_stop_trim"] is True

    class _Short(_FakeEngine):
        def generate(self, **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
            return [{"output_ids": o["output_ids"][:-1]} for o in super().generate(**kwargs)]

    with pytest.raises(RuntimeError, match="SGLang returned 1 tokens"):
        sglang_engine(_Short(pair[0]))(PROMPT, 2, SamplingSettings())

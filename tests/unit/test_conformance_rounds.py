"""The rounds test: its law, its p-value, the counters it reads and the suite's verdicts."""

from __future__ import annotations

import itertools
import math
import types
from typing import Any

import pytest
import torch
import transformers.generation.utils as generation
from transformers import LlamaForCausalLM

from flashspec.conformance import (
    Case,
    DraftCounts,
    Drafting,
    OracleSpec,
    SamplingSettings,
    build_oracle_pair,
    exact_continuations,
    run_suite,
    sglang_engine,
    suites,
    transformers_assisted,
    transformers_plain,
    vllm_engine,
)
from flashspec.conformance.reference import logits_processors
from flashspec.conformance.rounds import detectable_rounds, rounds_law, rounds_p_value
from flashspec.conformance.suites import DEFAULT_PROMPT, build_suite

PROMPT = torch.tensor(DEFAULT_PROMPT, dtype=torch.long)
T1 = SamplingSettings()
Pair = tuple[LlamaForCausalLM, LlamaForCausalLM]


@pytest.fixture(scope="module")
def pair() -> Pair:
    """One default oracle pair, shared by the module."""
    return build_oracle_pair(OracleSpec())


def _brute_force(
    pair: Pair, new_tokens: int, settings: SamplingSettings, plan: Drafting, eos: int | None
) -> list[float]:
    """Follow every draft sequence and every outcome of every round, one path at a time."""
    vocab = 16
    cache: dict[tuple[bool, tuple[int, ...]], list[float]] = {}

    def law(is_draft: bool, new: tuple[int, ...]) -> list[float]:
        if (is_draft, new) not in cache:
            ids = torch.cat([PROMPT, torch.tensor(new, dtype=torch.long)])[None]
            use = plan.settings if is_draft else settings
            with torch.no_grad():
                scores = pair[is_draft](ids).logits[:, -1].float()
            probs = logits_processors(use, len(PROMPT))(ids, scores).double().softmax(-1)[0]
            if is_draft and plan.greedy:
                probs = torch.eye(vocab, dtype=torch.float64)[int(probs.argmax())]
            cache[is_draft, new] = probs.tolist()
        return cache[is_draft, new]

    out = [0.0] * (new_tokens + 1)

    def over(new: tuple[int, ...]) -> bool:
        return len(new) == new_tokens or (eos is not None and new[-1:] == (eos,))

    def begin(new: tuple[int, ...], rounds: int, prob: float) -> None:
        if over(new):
            out[rounds] += prob
        else:
            step(new, plan.tokens, rounds + 1, prob)

    def step(new: tuple[int, ...], left: int, rounds: int, prob: float) -> None:
        if over(new):
            out[rounds] += prob
            return
        p = law(False, new)
        if left == 0:
            for t in range(vocab):
                begin((*new, t), rounds, prob * p[t])
            return
        q = law(True, new)
        rest = [max(a - b, 0.0) for a, b in zip(p, q, strict=True)]
        for t in range(vocab):
            if q[t] > 0:
                accept = min(1.0, p[t] / q[t])
                more = 0 if q[t] < plan.min_confidence else left - 1
                step((*new, t), more, rounds, prob * q[t] * accept)
                if accept < 1:
                    for u in range(vocab):
                        if rest[u] > 0:
                            share = rest[u] / sum(rest)
                            begin((*new, u), rounds, prob * q[t] * (1 - accept) * share)

    if plan.first_token_alone:
        for t in range(vocab):
            begin((t,), 0, law(False, ())[t])
    else:
        begin((), 0, 1.0)
    return out


@pytest.mark.parametrize(
    ("settings", "options", "new_tokens", "eos"),
    [
        (T1, {"tokens": 4}, 3, None),
        (T1, {"tokens": 1, "first_token_alone": True}, 3, 3),
        (T1, {"tokens": 4, "min_confidence": 0.4}, 3, None),
        (SamplingSettings(temperature=1.3, top_k=5), {"tokens": 2}, 3, 3),
        (SamplingSettings(top_p=0.8), {"tokens": 3, "greedy": True}, 3, None),
    ],
)
def test_law_matches_an_enumeration_of_every_path(
    pair: Pair,
    settings: SamplingSettings,
    options: dict[str, Any],
    new_tokens: int,
    eos: int | None,
) -> None:
    """The dynamic program and a path-by-path enumeration agree."""
    if eos is not None:  # otherwise EOS tests nothing
        assert exact_continuations(pair[0], PROMPT, 1, settings, eos)[(eos,)] > 0.01
    plan = Drafting(pair[1], settings=settings, **options)
    law = rounds_law(pair[0], PROMPT, new_tokens, settings, plan, eos)
    expected = _brute_force(pair, new_tokens, settings, plan, eos)
    assert law == pytest.approx(expected, abs=1e-6)
    assert sum(law) == pytest.approx(1.0)


def test_law_of_known_drafts(pair: Pair) -> None:
    """A draft model equal to the target is always accepted; one token leaves no choice."""
    same = Drafting(pair[0], 4, T1)
    assert rounds_law(pair[0], PROMPT, 3, T1, same) == pytest.approx([0, 1, 0, 0])
    alone = Drafting(pair[1], 4, T1, first_token_alone=True)
    assert rounds_law(pair[0], PROMPT, 1, T1, alone) == pytest.approx([1, 0])


def test_p_value_is_exact() -> None:
    """Compare with binomial tails, also for a rare outcome where a normal law is wrong."""
    for q, n, total in ((0.3, 50, 20), (0.002, 1000, 6)):
        tail = sum(math.comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(total, n + 1))
        assert rounds_p_value(n + total, [0.0, 1 - q, q], n) == pytest.approx(2 * tail, rel=1e-6)
    assert rounds_p_value(1500, [0.0, 0.5, 0.5], 1000) == pytest.approx(1.0, abs=0.03)
    assert rounds_p_value(5000, [0.0, 0.5, 0.5], 1000) == 0.0


def test_a_law_with_one_value_tests_nothing_unless_it_is_missed() -> None:
    """Zero variance: agreement is not a pass, any deviation is a failure."""
    assert rounds_p_value(100, [0.0, 1.0], 100) is None
    assert rounds_p_value(101, [0.0, 1.0], 100) == 0.0


def test_detectable_shift_has_the_stated_power() -> None:
    """A shift of that size is rejected in about 90% of draws."""
    law, n, alpha = [0.0, 0.5, 0.5], 4000, 0.01
    shifted = 0.5 + detectable_rounds(law, n, alpha)
    totals = torch.distributions.Binomial(n, torch.tensor(shifted, dtype=torch.float64))
    torch.manual_seed(0)
    p = [rounds_p_value(n + int(x), law, n) for x in totals.sample((400,))]
    assert 0.84 < sum(x is not None and x < alpha for x in p) / 400 < 0.96


def _suite(pair: Pair, n: int, **case: Any) -> dict[str, Any]:  # noqa: ANN401
    """Run the plain control and one assisted case with 4 draft tokens."""
    options = {"num_assistant_tokens": 4, "assistant_confidence_threshold": 0.0}
    cases = [
        Case("plain", lambda: transformers_plain(pair[0]), T1, control=True),
        Case(
            "assisted",
            case.pop("sampler", lambda: transformers_assisted(*pair, **options)),
            T1,
            **({"drafting": Drafting(pair[1], 4, T1)} | case),
        ),
    ]
    return run_suite("t", cases, pair[0], PROMPT, 3, n, seed=5)


def test_assisted_generation_has_the_exact_number_of_rounds(pair: Pair) -> None:
    """The counts are consistent with the output and pass against the law."""
    report = _suite(pair, 1200)
    rounds = report["cases"][1]["rounds"]
    assert rounds["total"] + rounds["accepted"] == 3 * 1200
    assert rounds["verdict"] == "pass" and rounds["detectable"] > 0
    assert report["rounds"] == {"verdict": "pass", "tests": 1, "failures": []}
    assert "rounds" not in report["cases"][0]


def test_cases_with_the_same_name_keep_their_own_verdict(pair: Pair) -> None:
    """One of two cases called "a" fails, whatever the order."""
    options = {"num_assistant_tokens": 4, "assistant_confidence_threshold": 0.0}
    right = Drafting(pair[1], 4, T1)
    wrong = Drafting(pair[1], 4, T1, greedy=True)
    for plans, expected in (((right, wrong), ["pass", "fail"]), ((wrong, right), ["fail", "pass"])):
        cases = [
            Case("a", lambda: transformers_assisted(*pair, **options), T1, drafting=d)
            for d in plans
        ]
        report = run_suite("t", cases, pair[0], PROMPT, 3, 400, seed=5)
        assert [c["rounds"]["verdict"] for c in report["cases"]] == expected
        assert report["rounds"]["failures"] == ["a"]


def test_counts_are_taken_per_case(pair: Pair) -> None:
    """Engines count from their start, so a shared engine must not add up its cases."""
    options = {"num_assistant_tokens": 4, "assistant_confidence_threshold": 0.0}
    shared = transformers_assisted(*pair, **options)
    drafting = Drafting(pair[1], 4, T1)
    cases = [Case(name, lambda: shared, T1, drafting=drafting) for name in ("a", "b")]
    report = run_suite("t", cases, pair[0], PROMPT, 3, 200, seed=5)
    records = [c["rounds"] for c in report["cases"]]
    assert all(r["total"] + r["accepted"] == 3 * 200 for r in records)
    assert report["rounds"]["verdict"] == "pass"


def test_a_wrong_acceptance_rate_fails(pair: Pair, monkeypatch: pytest.MonkeyPatch) -> None:
    """Accepting a fifth too often, with the right resampling, moves the rounds."""

    def lenient(ids: Any, scores: Any, length: int, new: Any, *_: Any, **__: Any) -> Any:  # noqa: ANN401
        p, q, drafts = new.softmax(-1)[0], scores.softmax(-1)[0], ids[0, -length:]
        at = torch.arange(length)
        keep = torch.rand(length) < 1.2 * p[at, drafts] / q[at, drafts]
        n = int(keep.long().cumprod(0).sum())
        last = p[n] if n == length else (p[n] - q[n]).clamp(min=0)
        return torch.cat([drafts[:n], torch.multinomial(last, 1)])[None], torch.tensor(n)

    monkeypatch.setattr(generation, "_speculative_sampling", lenient)
    report = _suite(pair, 1200)
    assert report["rounds"] == {"verdict": "fail", "tests": 1, "failures": ["assisted"]}
    record = report["cases"][1]["rounds"]
    assert record["per_request"] < record["expected"]


def test_a_suite_without_accepted_drafts_is_invalid(pair: Pair) -> None:
    """A speculative case that never drafts would pass the output test for the wrong reason."""
    report = _suite(pair, 300, sampler=lambda: transformers_plain(pair[0]))
    assert report["verdict"] == "invalid"
    assert any("no draft was accepted" in reason for reason in report["invalid_reasons"])


def test_no_accepted_draft_is_fine_where_none_is_expected() -> None:
    """A draft model that never proposes a possible token is not a missing one."""
    target, draft = build_oracle_pair(OracleSpec(draft_noise=0.5))
    only = SamplingSettings(top_p=0.01)  # one possible continuation
    plan = Drafting(draft, 1, only, greedy=True)
    law = rounds_law(target, PROMPT, 2, only, plan)
    assert law[2] == pytest.approx(1.0)  # no draft can be accepted
    cases = [Case("a", lambda: transformers_plain(target), only, drafting=plan)]
    report = run_suite("t", cases, target, PROMPT, 2, 50, seed=0)
    assert report["cases"][0]["rounds"]["status"] == "untested"
    assert not any("no draft was accepted" in r for r in report["invalid_reasons"])


def test_plain_cases_do_not_ask_the_engine_for_counts(pair: Pair) -> None:
    """Adapters and engines without counters keep working."""
    plain: Any = transformers_plain(pair[0])

    def fail() -> None:
        raise RuntimeError("asked")

    plain.draft_counts = fail
    report = run_suite("t", [Case("a", lambda: plain, T1)], pair[0], PROMPT, 2, 200, seed=0)
    assert report["verdict"] == "pass" and "rounds" not in report["cases"][0]


def test_unmodelled_and_uncounted_cases_say_so(pair: Pair) -> None:
    """Neither can pass or fail the rounds test."""
    report = _suite(pair, 300, drafting=None, speculative=True)
    assert report["cases"][1]["rounds"]["status"] == "not modelled"
    assert report["rounds"]["verdict"] == "not tested"
    sampler = transformers_assisted(*pair)
    silent = _suite(pair, 300, sampler=lambda: lambda *a: sampler(*a))
    assert silent["cases"][1]["rounds"]["status"] == "not counted"
    assert silent["verdict"] == "pass"


def test_suite_declares_how_transformers_drafts(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before 5.28 the warpers act twice on the draft; prompt lookup is not modelled."""
    for version, twice in (("5.26.0", True), ("5.28.0", False)):
        monkeypatch.setattr(suites.transformers, "__version__", version)
        cases = {c.name: c for c in build_suite("transformers", *pair)}
        plan = cases["assisted-dynamic-T0.7"].drafting
        assert plan is not None and plan.warp_twice is twice and plan.tokens == 4
        assert cases["prompt-lookup-T1"].drafting is None
        assert cases["prompt-lookup-T1"].speculative


def test_warping_twice_squares_the_temperature(pair: Pair) -> None:
    """Twice T=0.7 is the same draft distribution as once T=0.49."""
    half = SamplingSettings(temperature=0.7)
    twice = Drafting(pair[1], 4, half, warp_twice=True)
    once = Drafting(pair[1], 4, SamplingSettings(temperature=0.49))
    laws = [rounds_law(pair[0], PROMPT, 3, half, d) for d in (twice, once)]
    assert laws[0] == pytest.approx(laws[1], abs=1e-6)
    assert rounds_law(pair[0], PROMPT, 3, half, Drafting(pair[1], 4, half)) != pytest.approx(
        laws[0], abs=1e-3
    )


def test_vllm_counts_come_from_its_metrics() -> None:
    """Counters are read by name; an ``LLM`` without statistics reports nothing."""
    names = ("num_drafts", "num_accepted_tokens", "num_accepted_tokens_per_pos")
    metrics = [
        types.SimpleNamespace(name=f"vllm:spec_decode_{n}", value=v)
        for n, v in zip(names, (30, 12, 99), strict=True)
    ]
    llm = types.SimpleNamespace(get_metrics=lambda: metrics)
    assert vllm_engine(llm).draft_counts() == DraftCounts(30, 12)  # type: ignore[attr-defined]
    plain = vllm_engine(types.SimpleNamespace(get_metrics=list))  # no speculative_config
    assert plain.draft_counts() == DraftCounts(0, 0)  # type: ignore[attr-defined]

    def off() -> None:
        raise AssertionError("Stat logging disabled")

    assert vllm_engine(types.SimpleNamespace(get_metrics=off)).draft_counts() is None  # type: ignore[attr-defined]


def test_sglang_counts_come_with_the_outputs(pair: Pair) -> None:
    """Requests that ended before a round add nothing."""
    path = list(max(exact_continuations(pair[0], PROMPT, 2, T1).items(), key=lambda x: x[1])[0])
    metas = itertools.cycle([{"spec_verify_ct": 2, "spec_num_correct_drafts": 1}, {}])

    def generate(input_ids: list[Any], sampling_params: list[Any]) -> list[dict[str, Any]]:
        return [{"output_ids": path, "meta_info": next(metas)} for _ in input_ids]

    sampler: Any = sglang_engine(types.SimpleNamespace(generate=generate))
    assert sampler.draft_counts() == DraftCounts(0, 0)
    sampler.sample_many(PROMPT, 2, T1, 6, seed=0)
    assert sampler.draft_counts() == DraftCounts(6, 3)

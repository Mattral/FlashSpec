"""Sampling support of the advisor: the warpers, and exact replay in expectation."""

from __future__ import annotations

import copy
import math
import statistics
from pathlib import Path

import pytest
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    LogitsProcessorList,
    MinPLogitsWarper,
    PreTrainedModel,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from flashspec.advisor.costs import assisted_generate
from flashspec.advisor.replay import Policy, replay
from flashspec.advisor.sampling import Sampling, sampled_trace
from flashspec.advisor.trace import neutral_generation_configs

SETTINGS = [
    Sampling(),
    Sampling(temperature=0.7),
    Sampling(temperature=0.7, top_k=20, top_p=0.8),
    Sampling(temperature=1.3, top_k=0, min_p=0.05),
]


def _pair(seed: int, noise: float, eos: int | None) -> tuple[LlamaForCausalLM, LlamaForCausalLM]:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=0,
        eos_token_id=eos,
        pad_token_id=None,
    )
    target = LlamaForCausalLM(config)
    target.lm_head.weight.data *= 3
    draft = copy.deepcopy(target)
    generator = torch.Generator().manual_seed(seed + 1)
    for p in draft.parameters():
        p.data += noise * p.data.std() * torch.randn(p.shape, generator=generator)
    target.train(False)
    draft.train(False)
    return target, draft


def _signature(processors: object) -> tuple[tuple[str, tuple[tuple[str, object], ...]], ...]:
    out = []
    for p in processors:  # type: ignore[attr-defined]
        fields = tuple(sorted((k, v) for k, v in vars(p).items() if isinstance(v, (int, float))))
        out.append((type(p).__name__, fields))
    return tuple(out)


@pytest.mark.parametrize("sampling", SETTINGS)
def test_warpers_are_the_lists_transformers_runs(
    sampling: Sampling, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spy on real assisted sampling: the target runs ``warpers()``, the draft ``draft_warpers()``.

    ``draft_warpers`` follows ``draft_warp_repeats``, so this holds whether or
    not the installed ``transformers`` warps the draft twice.
    """
    from flashspec.advisor.sampling import draft_warp_repeats

    draft_warp_repeats()  # run the cached probe before spying, so its lists are not counted
    target, draft = _pair(0, 0.2, None)
    seen: set[object] = set()
    original = LogitsProcessorList.__call__

    def spy(
        self: LogitsProcessorList, input_ids: torch.Tensor, scores: torch.Tensor, **kw: object
    ) -> torch.Tensor:
        seen.add(_signature(self))
        return original(self, input_ids, scores, **kw)

    monkeypatch.setattr(LogitsProcessorList, "__call__", spy)
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    assisted_generate(target, draft, prompt, 20, Policy(4), None, sampling)
    assert seen == {_signature(sampling.warpers()), _signature(sampling.draft_warpers())}


@pytest.mark.parametrize("sampling", SETTINGS)
def test_target_scores_are_the_warped_logits(sampling: Sampling) -> None:
    """``warpers()`` on the raw logits gives the scores plain sampling samples from."""
    target, _ = _pair(1, 0.0, None)
    prompt = torch.randint(1, 64, (1, 7), generator=torch.Generator().manual_seed(1))
    model: object = target
    with torch.no_grad(), neutral_generation_configs(target):
        torch.manual_seed(1)
        out = model.generate(  # type: ignore[attr-defined]
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            **sampling.generate_kwargs(),
            max_new_tokens=12,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=0,
        )
        logits = target(out.sequences[:, :-1]).logits[0]
    for t, score in enumerate(out.scores):
        position = prompt.shape[1] + t
        mine = sampling.warpers()(
            out.sequences[:, :position], logits[position - 1 : position].clone()
        )[0]
        theirs = score[0]
        assert torch.equal(torch.isfinite(mine), torch.isfinite(theirs))
        finite = torch.isfinite(theirs)
        assert torch.allclose(mine[finite], theirs[finite], atol=1e-4)


def test_checkpoint_sampling_settings_are_reported() -> None:
    """A checkpoint's own sampling settings are named, like its penalties."""
    from transformers import GenerationConfig

    from flashspec.advisor.trace import checkpoint_overrides

    target, _ = _pair(0, 0.0, None)
    target.generation_config = GenerationConfig(
        do_sample=True, temperature=0.7, top_k=20, top_p=0.8, typical_p=0.9
    )
    found = checkpoint_overrides(target)
    assert found == {
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "typical_p": 0.9,
    }


def test_sampling_settings_are_validated() -> None:
    """Out-of-range settings raise."""
    for bad in (
        {"temperature": 0.0},
        {"top_k": -1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"min_p": 2.0},
    ):
        with pytest.raises(ValueError):
            Sampling(**bad)  # type: ignore[arg-type]


POLICIES = [Policy(1), Policy(4), Policy(3, "heuristic"), Policy(20, confidence_threshold=0.4)]


@pytest.mark.parametrize(
    ("sampling", "eos"),
    [(Sampling(temperature=0.8, top_p=0.9), None), (Sampling(temperature=1.3, top_k=10), 5)],
)
def test_replay_is_exact_in_expectation(sampling: Sampling, eos: int | None) -> None:
    """Mean target and draft forwards of real assisted sampling equal the replayed expectation.

    Real runs: many seeds, each a fresh random output. Prediction: sampled
    paths, each with Bernoulli draws. Both are estimates of the same mean,
    so they must agree within the combined standard error (4 sigma).
    """
    target, draft = _pair(3, 0.3, eos)
    counts = {"target": 0, "draft": 0}

    def counter(name: str) -> object:
        def hook(*_: object) -> None:
            counts[name] += 1

        return hook

    target.register_forward_hook(counter("target"))  # type: ignore[arg-type]
    draft.register_forward_hook(counter("draft"))  # type: ignore[arg-type]
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(3))
    max_new = 24
    paths = []
    with neutral_generation_configs(target, draft):
        for s in range(60):
            paths.append(
                sampled_trace(
                    target, draft, prompt.view(1, -1), sampling, max_new, eos, draws=4, seed=s
                )
            )
    counts.update(target=0, draft=0)
    for policy in POLICIES:
        predicted: dict[str, list[float]] = {"target": [], "draft": []}
        for run in paths:
            per_path = [replay(trace, policy) for trace in run.traces]
            predicted["target"].append(statistics.fmean(len(r) for r in per_path))
            predicted["draft"].append(statistics.fmean(sum(i.drafted for i in r) for r in per_path))
        observed: dict[str, list[float]] = {"target": [], "draft": []}
        for s in range(200):
            counts.update(target=0, draft=0)
            torch.manual_seed(10_000 + s)
            assisted_generate(target, draft, prompt, max_new, policy, eos, sampling)
            observed["target"].append(counts["target"])
            observed["draft"].append(counts["draft"])
        for name in ("target", "draft"):
            a, b = observed[name], predicted[name]
            se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
            diff = statistics.fmean(a) - statistics.fmean(b)
            assert abs(diff) <= 4 * se + 1e-9, (
                policy.label(),
                name,
                statistics.fmean(a),
                statistics.fmean(b),
                se,
            )


@pytest.mark.parametrize("eos", [None, 5])
def test_round_recorder_rebuilds_the_rounds_replay_predicts(eos: int | None) -> None:
    """On greedy runs, rounds read from forward hooks equal the replayed rounds."""
    from flashspec.advisor.costs import _RoundRecorder
    from flashspec.advisor.trace import greedy_trace

    target, draft = _pair(4, 0.3, eos)
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(4))
    run = greedy_trace(target, draft, prompt, 24, eos)
    recorder = _RoundRecorder(target, draft)
    try:
        for policy in POLICIES:
            recorder.reset()
            assisted_generate(target, draft, prompt, 24, policy, eos)
            assert recorder.drafted == [r.drafted for r in replay(run.trace, policy)], (
                policy.label()
            )
    finally:
        recorder.close()
    recorder.reset()
    assisted_generate(target, draft, prompt, 24, POLICIES[0], eos)
    assert recorder.drafted == []  # hooks removed


def test_sampling_costs_are_measured() -> None:
    """With sampling, the per-position cost is positive and the overheads are fitted."""
    from flashspec.advisor.costs import measure_costs

    target, draft = _pair(5, 0.3, None)
    costs = measure_costs(
        target,
        draft,
        context=16,
        prompt_lengths=[7],
        max_draft=4,
        repeats=1,
        calibration_tokens=8,
        sampling=Sampling(temperature=0.7, top_p=0.9),
    )
    assert costs.verify_position > 0
    # calibration_tokens=8: runs of 1, 4 and 8 tokens, each policy, each repeat.
    from flashspec.advisor.costs import CALIBRATION_POLICIES, CALIBRATION_REPEATS

    assert len(costs.calibration) == 3 * len(CALIBRATION_POLICIES) * CALIBRATION_REPEATS
    # The per-token costs come from the calibration runs; the benchmarks are kept.
    assert costs.in_run_rounds > 0
    assert costs.draft_token_benchmark is not None
    assert costs.draft_token > 0
    assert sorted(costs.target_forward_benchmark) == sorted(costs.target_forward)


def test_round_recorder_times_each_round() -> None:
    """Each recorded round has its drafted tokens and non-negative timings."""
    from flashspec.advisor.costs import _RoundRecorder

    target, draft = _pair(6, 0.3, None)
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(6))
    recorder = _RoundRecorder(target, draft)
    try:
        assisted_generate(target, draft, prompt, 16, Policy(4), None, Sampling(temperature=0.7))
    finally:
        recorder.close()
    timed = recorder.timed_rounds()
    assert [d for d, _, _ in timed] == recorder.drafted
    assert all(drafting >= 0 and verify > 0 for _, drafting, verify in timed)
    assert all(drafting > 0 for d, drafting, _ in timed if d > 1)


def test_in_run_costs_replace_the_benchmarks() -> None:
    """Draft cost per drafted token and median verify times come from the runs.

    Unobserved sizes keep the benchmark, scaled by the observed ratio; the
    first round of each run (the prefills) is left out.
    """
    from flashspec.advisor.costs import Costs, _in_run_costs, _TimedRun

    bench = {1: 0.10, 2: 0.11, 3: 0.12, 4: 0.13, 5: 0.14}
    costs = Costs(context=16, target_forward=dict(bench), draft_token=0.05, round_overhead=0.0)
    first = (2, 9.0, 9.0)  # prefills: ignored
    runs = [
        _TimedRun(8, 2, 1.0, [first, *[(2, 0.12, 0.18)] * 5]),  # verify 3 tokens: 1.5x
        _TimedRun(8, 4, 1.0, [first, *[(4, 0.28, 0.21)] * 5]),  # verify 5 tokens: 1.5x
        _TimedRun(8, 1, 1.0, [first, (1, 0.06, 0.5)]),  # too few rounds of size 2
    ]
    _in_run_costs(costs, runs)
    assert costs.in_run_rounds == 11
    assert costs.draft_token == pytest.approx((5 * 0.12 + 5 * 0.28 + 0.06) / (5 * 2 + 5 * 4 + 1))
    assert costs.draft_token_benchmark == 0.05
    assert costs.target_forward_benchmark == bench
    assert costs.target_forward[3] == pytest.approx(0.18)
    assert costs.target_forward[5] == pytest.approx(0.21)
    for k in (1, 2, 4):  # scaled by the observed in-run/benchmark ratio, 1.5
        assert costs.target_forward[k] == pytest.approx(bench[k] * 1.5)


def test_calibration_covers_the_longest_draft() -> None:
    """Calibration adds the longest predicted draft when it exceeds the fixed spread."""
    from flashspec.advisor.costs import CALIBRATION_POLICIES, _calibration_policies

    assert _calibration_policies(4) == CALIBRATION_POLICIES
    assert _calibration_policies(20) == (*CALIBRATION_POLICIES, Policy(20))


def test_plain_timing_reproduces_the_traced_path() -> None:
    """A plain sampled run with a path's seed produces that path's output.

    The advisor compares each path's predicted assisted time with the plain
    time of the same output, so the two must be the same run.
    """
    import importlib

    advise_module = importlib.import_module("flashspec.advisor.advise")
    target, draft = _pair(6, 0.3, 5)
    prompt = torch.randint(1, 64, (1, 7), generator=torch.Generator().manual_seed(6))
    sampling = Sampling(temperature=0.9, top_p=0.95)
    outputs = []
    original = target.generate

    def capture(*args: object, **kwargs: object) -> torch.Tensor:
        out = original(*args, **kwargs)  # type: ignore[arg-type]
        outputs.append(out[0, prompt.shape[1] :].tolist())
        return out  # type: ignore[no-any-return]

    with neutral_generation_configs(target, draft):
        for seed in (0, 1, 2):
            run = sampled_trace(target, draft, prompt, sampling, 16, 5, draws=1, seed=seed)
            target.generate = capture  # type: ignore[method-assign]
            advise_module._time_plain(target, prompt[0], 16, 5, sampling, seed)
            target.generate = original  # type: ignore[method-assign]
            assert outputs[-1] == run.output


def test_advise_with_sampling() -> None:
    """``advise`` returns a prediction per policy and records the sampling settings."""
    from flashspec.advisor import advise

    target, draft = _pair(7, 0.3, None)
    prompts = [
        torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(s)) for s in (1, 2)
    ]
    sampling = Sampling(temperature=0.8, top_k=20)
    advice = advise(
        target, draft, prompts, 8, None, policies=POLICIES, sampling=sampling, paths=2, draws=3
    )
    assert advice.sampling == {"temperature": 0.8, "top_k": 20, "top_p": 1.0, "min_p": None}
    assert [p.policy for p in advice.predictions] == [p.label() for p in POLICIES]
    with pytest.raises(ValueError):
        advise(target, draft, prompts, 8, None, policies=POLICIES, sampling=sampling, paths=0)
    assert advice.tokens == 2 * 2 * 8  # no EOS: every path runs to max_new_tokens
    assert all(p.predicted_seconds > 0 for p in advice.predictions)


def test_continuation_after_a_rejection_samples_like_the_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The draft's proposals after a rejected token use the warpers it runs in assisted sampling."""
    target, draft = _pair(8, 0.5, None)
    prompt = torch.randint(1, 64, (1, 7), generator=torch.Generator().manual_seed(8))
    sampling = Sampling(temperature=0.7, top_k=20, top_p=0.9)
    with neutral_generation_configs(target, draft):
        run = sampled_trace(target, draft, prompt, sampling, 16, None, draws=2, seed=0)
        seen: set[object] = set()
        original = LogitsProcessorList.__call__

        def spy(
            self: LogitsProcessorList, ids: torch.Tensor, scores: torch.Tensor, **kw: object
        ) -> torch.Tensor:
            seen.add(_signature(self))
            return original(self, ids, scores, **kw)

        monkeypatch.setattr(LogitsProcessorList, "__call__", spy)
        after = run.traces[0].after_mismatch
        assert after is not None
        first = after(3, 5)
        assert seen == {_signature(sampling.draft_warpers())}
        assert after(3, 5) == first  # cached per draw and position
        assert after(3, 2) == first[:2]


def test_round_recorder_on_sampled_runs() -> None:
    """Rounds read from hooks on sampled runs are consistent with the output."""
    from flashspec.advisor.costs import _RoundRecorder

    target, draft = _pair(9, 0.3, None)
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(9))
    recorder = _RoundRecorder(target, draft)
    try:
        for g in (1, 4):
            for seed in range(3):
                recorder.reset()
                torch.manual_seed(seed)
                out = assisted_generate(
                    target, draft, prompt, 20, Policy(g), None, Sampling(temperature=0.9)
                )
                emitted = out.shape[1] - prompt.numel()
                rounds = recorder.drafted
                assert all(0 <= d <= g for d in rounds)
                # Each round emits between 1 and drafted + 1 tokens.
                assert len(rounds) <= emitted <= sum(d + 1 for d in rounds)
    finally:
        recorder.close()


def test_render_names_the_flags_for_the_checkpoint_s_sampling() -> None:
    """A checkpoint that samples gets the command-line flags that predict it."""
    from flashspec.advisor.__main__ import render
    from flashspec.advisor.advise import Advice, Prediction

    prediction = Prediction(
        policy="g=4",
        num_assistant_tokens=4,
        schedule="constant",
        confidence_threshold=None,
        predicted_seconds=1.0,
        speedup=0.9,
        rounds=10,
        drafted=30,
        accepted=20,
    )
    advice = Advice(
        prompts=1,
        tokens=32,
        plain_seconds=0.9,
        acceptance=0.6,
        predictions=[prediction],
        recommended=None,
        margin=1.05,
        costs={},
        checkpoint_overrides={
            "target": {
                "do_sample": True,
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.8,
                "repetition_penalty": 1.05,
            }
        },
        threshold=1.05,
    )
    text = render(advice)
    assert "--sample --temperature 0.7 --top-k 20 --top-p 0.8" in text
    assert "greedy decoding" in text
    assert "applies the sampling warpers" not in text  # only said when sampling
    import dataclasses

    sampled = dataclasses.replace(advice, sampling={"temperature": 0.7}, draft_warp_repeats=2)
    assert "applies the sampling warpers 2 times" in render(sampled)
    assert "#52027" in render(sampled)
    fixed = dataclasses.replace(sampled, draft_warp_repeats=1)
    assert "applies the sampling warpers" not in render(fixed)


def test_validation_harness_measures_sampled_runs() -> None:
    """The validation harness times sampled plain and assisted runs over seeds."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "validate", root / "benchmarks/advisor/validate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target, draft = _pair(10, 0.3, None)
    prompts = [
        torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(s)) for s in (1, 2)
    ]
    state = torch.random.get_rng_state()
    measured = module._measure(
        target, draft, prompts, [Policy(2)], 6, None, 1, Sampling(temperature=0.8), seeds=2
    )
    assert torch.equal(state, torch.random.get_rng_state())  # seeded runs leave the RNG alone
    assert set(measured["seconds_per_prompt"]) == {"plain", "g=2"}
    assert all(len(v) == 2 for v in measured["seconds_per_prompt"].values())
    assert measured["speedup"]["g=2"] > 0


def test_validation_harness_saves_atomically_after_each_pair(tmp_path: Path) -> None:
    """An interrupted run keeps its finished pairs in a partial report next to the output."""
    import importlib.util
    import json

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "validate", root / "benchmarks/advisor/validate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "runs" / "tuning-out.json"
    partial = module.partial_path(out)
    assert partial == tmp_path / "runs" / "tuning-out.partial.json"
    module.write_report(partial, {"pairs": [{"name": "a"}], "complete": False})
    assert json.loads(partial.read_text()) == {"pairs": [{"name": "a"}], "complete": False}
    module.write_report(partial, {"pairs": [{"name": "a"}, {"name": "b"}], "complete": False})
    assert len(json.loads(partial.read_text())["pairs"]) == 2
    assert sorted(p.name for p in partial.parent.iterdir()) == ["tuning-out.partial.json"]
    assert module.pair_dtype({}, {}) == "float32"
    assert module.pair_dtype({"dtype": "float32"}, {}) == "float32"
    assert module.pair_dtype({"dtype": "float32"}, {"dtype": "bfloat16"}) == "bfloat16"


def test_draft_warp_repeats_detects_a_fixed_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe reports 2 on the pinned ``transformers`` and 1 once the draft is warped once.

    The fix is simulated the way huggingface/transformers#52027 proposes: the
    candidate generator gets the processor list without the warpers.
    """
    from transformers.generation.utils import GenerationMixin

    from flashspec.advisor import sampling as module

    assert module.draft_warp_repeats.__wrapped__() == 2
    original = GenerationMixin._get_candidate_generator
    warpers = (TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper, MinPLogitsWarper)

    def fixed(self: object, *args: object, **kwargs: object) -> object:
        lp = kwargs.get("logits_processor")
        if lp is not None:
            kwargs["logits_processor"] = LogitsProcessorList(
                [p for p in lp if not isinstance(p, warpers)]  # type: ignore[attr-defined]
            )
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(GenerationMixin, "_get_candidate_generator", fixed)
    assert module.draft_warp_repeats.__wrapped__() == 1
    monkeypatch.setattr(module, "draft_warp_repeats", lambda: 1)
    s = Sampling(temperature=0.7, top_k=20, top_p=0.8)
    assert _signature(s.draft_warpers()) == _signature(s.warpers())


def _hybrid(seed: int) -> PreTrainedModel:
    """Build a tiny Qwen3.5-style model: linear-attention layers next to full attention."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        "qwen3_5_text",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_position_embeddings=128,
        eos_token_id=None,
        pad_token_id=None,
    )
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(config).train(False)


@pytest.mark.parametrize("sampled", [False, True])
def test_advise_runs_on_a_hybrid_linear_attention_pair(sampled: bool) -> None:
    """Qwen3.5-style caches crop only while recording past states, as in assisted generation."""
    from flashspec.advisor import advise

    target, draft = _hybrid(0), _hybrid(1)
    prompts = [
        torch.randint(1, 64, (6,), generator=torch.Generator().manual_seed(s)) for s in (1, 2)
    ]
    sampling = Sampling(temperature=0.8, top_k=20) if sampled else None
    advice = advise(
        target,
        draft,
        prompts,
        8,
        None,
        policies=POLICIES[:2],
        sampling=sampling,
        paths=1,
        draws=2,
        repeats=1,
    )
    assert all(p.predicted_seconds > 0 for p in advice.predictions)

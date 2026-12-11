"""Sampling support of the advisor: the warpers, and exact replay in expectation."""

from __future__ import annotations

import copy
import math
import statistics

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, LogitsProcessorList

from flashspec.advisor.costs import assisted_generate
from flashspec.advisor.replay import Policy, replay
from flashspec.advisor.sampling import Sampling, check_generation_config, sampled_trace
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

    This pins the double warping of the draft in ``transformers`` 5.x; if a
    release changes it, this test fails and ``draft_warpers`` must follow.
    """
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


def test_unsupported_sampling_fields_are_named() -> None:
    """Fields the advisor does not model are reported, neutral ones are not."""
    from transformers import GenerationConfig

    assert check_generation_config(GenerationConfig()) == []
    assert check_generation_config(GenerationConfig(typical_p=0.9, eta_cutoff=0.001)) == [
        "typical_p=0.9",
        "eta_cutoff=0.001",
    ]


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
    [(Sampling(temperature=0.8, top_p=0.9), None), (Sampling(temperature=1.0, top_k=0), 5)],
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
    assert costs.call_overhead >= 0 and costs.round_overhead >= 0
    assert len(costs.calibration) > 0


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
    assert 0.0 <= advice.acceptance <= 1.0
    assert advice.tokens == 2 * 2 * 8  # no EOS: every path runs to max_new_tokens
    assert all(p.predicted_seconds > 0 for p in advice.predictions)

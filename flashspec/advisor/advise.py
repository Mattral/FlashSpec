"""Predict whether assisted generation pays off, and with which draft length.

:func:`advise` runs the target alone on the given prompts (timed), records
where the draft agrees with it, measures what each part of assisted
generation costs on this machine, and replays every candidate draft-length
policy over the recorded traces. The result is a predicted speedup per
policy and a recommendation, which is "do not speculate" when no policy is
predicted to beat plain generation by the margin.

Greedy decoding only: along a greedy output the rounds are exact, so the
prediction error comes from timing alone.
"""

from __future__ import annotations

import importlib.util
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import transformers
from transformers import GenerationConfig, PreTrainedModel

from flashspec.advisor.costs import Costs, measure_costs, predict_seconds, synchronize
from flashspec.advisor.replay import GreedyTrace, Policy, replay
from flashspec.advisor.sampling import Sampling, draft_warp_repeats, sampled_trace
from flashspec.advisor.trace import (
    EosIds,
    checkpoint_overrides,
    greedy_trace,
    neutral_generation_configs,
    plain_generation_config,
    resolve_eos,
)

__all__ = [
    "DEFAULT_POLICIES",
    "TRANSFORMERS_DEFAULTS",
    "Advice",
    "Prediction",
    "advise",
    "library_defaults",
    "replay_verified",
]

#: transformers versions whose assisted loop the replay is tested against.
VERIFIED_MAJOR = 5


def library_defaults() -> Policy:
    """Return what ``generate(assistant_model=...)`` does when nothing is configured.

    Read from the installed ``transformers``, whose defaults have changed
    between versions. The threshold is replayed as static (scikit-learn,
    when installed, makes ``transformers`` adapt it).
    """
    config = GenerationConfig()  # type: ignore[no-untyped-call]
    getter = getattr(config, "_get_default_generation_params", None)
    values: dict[str, Any] = getter() if callable(getter) else {}

    def pick(name: str, fallback: Any) -> Any:  # noqa: ANN401
        value = getattr(config, name, None)
        return value if value is not None else values.get(name, fallback)

    return Policy(
        int(pick("num_assistant_tokens", 20)),
        pick("num_assistant_tokens_schedule", "constant"),
        pick("assistant_confidence_threshold", None) or None,
    )


def replay_verified() -> bool:
    """Check that the installed ``transformers`` major version is the tested one."""
    return int(transformers.__version__.split(".")[0]) == VERIFIED_MAJOR


TRANSFORMERS_DEFAULTS = library_defaults()

#: Policies compared by default: fixed draft lengths with no threshold, and
#: the library defaults. The "heuristic" schedule is left out: transformers
#: writes its final draft length back to the draft model, so in a server the
#: next request starts from wherever the last one ended, which no per-prompt
#: replay can predict. :func:`replay` still handles it for a single call.
DEFAULT_POLICIES: tuple[Policy, ...] = (
    *(Policy(g) for g in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20)),
    TRANSFORMERS_DEFAULTS,
)


@dataclass
class Prediction:
    """Predicted outcome of one policy over all prompts."""

    policy: str
    num_assistant_tokens: int
    schedule: str
    confidence_threshold: float | None
    predicted_seconds: float
    speedup: float
    rounds: int
    drafted: int
    accepted: int


@dataclass
class Advice:
    """The advisor's result; ``asdict`` gives a JSON-ready record."""

    prompts: int
    tokens: int
    plain_seconds: float
    acceptance: float
    predictions: list[Prediction]
    recommended: str | None
    margin: float
    costs: dict[str, Any]
    break_even_acceptance: dict[str, float | None] = field(default_factory=dict)
    #: Fields of the checkpoints' ``generation_config`` that change greedy
    #: decoding; the advisor ran without them, so production must too.
    checkpoint_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Whether scikit-learn is importable: then transformers adapts a
    #: confidence threshold during generation, which the replay keeps static.
    adaptive_threshold: bool = False
    #: Relative standard deviation of the total plain time across the
    #: timing points: how much this machine's speed moved during the run.
    timing_noise: float = 0.0
    #: Speedup a policy must reach to be recommended: the larger of
    #: ``margin`` and ``1 + timing_noise``.
    threshold: float = 0.0
    #: The sampling settings, or ``None`` for greedy decoding.
    sampling: dict[str, Any] | None = None
    #: With sampling: how many times the installed ``transformers`` applies
    #: the warpers to the draft (2 for 4.57 to 5.26, see ``sampling``).
    draft_warp_repeats: int | None = None

    def best(self) -> Prediction:
        """Return the policy with the highest predicted speedup."""
        return max(self.predictions, key=lambda p: p.speedup)


def _time_plain(
    target: PreTrainedModel,
    prompt: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: EosIds,
    sampling: Sampling | None = None,
    seed: int = 0,
) -> float:
    """Return the seconds of one plain ``generate`` (the caller warms up).

    With ``sampling``, the run is seeded with ``seed`` and produces the same
    output as :func:`sampled_trace` with that seed.
    """
    ids = prompt.reshape(1, -1).to(next(target.parameters()).device)
    model: Any = target
    config = plain_generation_config(eos_token_id, max_new_tokens)
    if sampling is not None:
        for name, value in sampling.generate_kwargs().items():
            setattr(config, name, value)
    device = next(target.parameters()).device
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        synchronize(device)
        start = time.perf_counter()
        with torch.no_grad():
            model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config
            )
        synchronize(device)
        return time.perf_counter() - start


def _warmup(target: PreTrainedModel, prompt: torch.Tensor, eos_token_id: EosIds) -> None:
    ids = prompt.reshape(1, -1).to(next(target.parameters()).device)
    model: Any = target
    with torch.no_grad():
        model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            generation_config=plain_generation_config(eos_token_id, 4),
        )


def _break_even(costs: Costs, per_token: float, gamma: int) -> float | None:
    """Return the acceptance rate at which a fixed draft length ties plain generation.

    Uses the i.i.d. model (each draft token accepted with probability ``a``):
    a round emits ``(1 - a**(g+1)) / (1 - a)`` tokens on average. Returns
    ``None`` when even perfect acceptance does not pay.
    """
    round_cost = costs.round_overhead + gamma * costs.draft_token + costs.verify(gamma + 1)
    needed = round_cost / per_token  # tokens a round must emit to break even

    def emitted(a: float) -> float:
        return float(gamma + 1) if a >= 1 else (1 - a ** (gamma + 1)) / (1 - a)

    if emitted(1.0) < needed:
        return None
    if emitted(0.0) >= needed:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if emitted(mid) < needed else (low, mid)
    return high


def advise(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompts: Sequence[torch.Tensor],
    max_new_tokens: int,
    eos_token_id: EosIds = None,
    policies: Sequence[Policy] = DEFAULT_POLICIES,
    repeats: int = 1,
    margin: float = 1.05,
    sampling: Sampling | None = None,
    paths: int = 2,
    draws: int = 8,
) -> Advice:
    """Predict the speedup of each policy on these prompts and pick one.

    Parameters
    ----------
    target, draft : PreTrainedModel
        Models sharing a tokenizer, in eval mode, on one device.
    prompts : Sequence[torch.Tensor]
        Token-id prompts, each of shape ``(L,)``.
    max_new_tokens : int
        Output length per prompt, as in production.
    eos_token_id : int or Sequence[int], optional
        End-of-sequence id(s) for both models; ``None`` takes the target's,
        as ``generate`` does, and an empty sequence means none.
    policies : Sequence[Policy]
        Draft-length policies to compare.
    repeats : int
        Plain-generation timings per prompt at each of five points spread
        over the cost measurement; the median of all of them is used.
    sampling : Sampling, optional
        Sampling settings (``do_sample=True``); ``None`` predicts greedy
        decoding. Predictions are then expectations over ``paths`` sampled
        outputs per prompt and ``draws`` acceptance draws along each.
    paths, draws : int
        See ``sampling``; ignored for greedy decoding.
    margin : float
        Recommend a policy only when its predicted speedup is at least this,
        and at least ``1 + timing_noise`` (the machine's own drift during
        the run, measured from the spread plain timings).

    Returns
    -------
    Advice
    """
    if not prompts:
        raise ValueError("at least one prompt is needed")
    if sampling is not None and (paths < 1 or draws < 1):
        raise ValueError("paths and draws must be >= 1")
    eos_token_id = resolve_eos(target, eos_token_id)
    overrides = {
        role: found
        for role, model in (("target", target), ("draft", draft))
        if (found := checkpoint_overrides(model))
    }
    with neutral_generation_configs(target, draft):
        advice = _advise(
            target,
            draft,
            prompts,
            max_new_tokens,
            eos_token_id,
            policies,
            repeats,
            sampling,
            paths,
            draws,
        )
    advice.margin = margin
    advice.threshold = max(margin, 1.0 + advice.timing_noise)
    best = advice.best()
    advice.recommended = best.policy if best.speedup >= advice.threshold else None
    advice.checkpoint_overrides = overrides
    advice.adaptive_threshold = importlib.util.find_spec("sklearn") is not None
    return advice


@dataclass
class _Unit:
    """One output to predict: a prompt and, when sampling, one sampled path."""

    prompt: torch.Tensor
    seed: int
    prompt_length: int
    output_length: int
    traces: list[GreedyTrace]
    accept_sum: float  # matches (greedy) or the sum of acceptance probabilities (sampling)


def _units(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompts: Sequence[torch.Tensor],
    max_new_tokens: int,
    eos_token_id: EosIds,
    sampling: Sampling | None,
    paths: int,
    draws: int,
) -> list[_Unit]:
    units = []
    for p in prompts:
        if sampling is None:
            run = greedy_trace(target, draft, p, max_new_tokens, eos_token_id)
            units.append(
                _Unit(
                    p,
                    0,
                    run.prompt_length,
                    len(run.output),
                    [run.trace],
                    float(sum(run.trace.matches)),
                )
            )
            continue
        ids = p.reshape(1, -1).to(next(target.parameters()).device)
        for seed in range(paths):
            sampled = sampled_trace(
                target, draft, ids, sampling, max_new_tokens, eos_token_id, draws=draws, seed=seed
            )
            units.append(
                _Unit(
                    p,
                    seed,
                    sampled.prompt_length,
                    len(sampled.output),
                    sampled.traces,
                    sampled.mean_accept * len(sampled.output),
                )
            )
    return units


def _advise(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompts: Sequence[torch.Tensor],
    max_new_tokens: int,
    eos_token_id: EosIds,
    policies: Sequence[Policy],
    repeats: int,
    sampling: Sampling | None = None,
    paths: int = 2,
    draws: int = 8,
) -> Advice:
    units = _units(target, draft, prompts, max_new_tokens, eos_token_id, sampling, paths, draws)
    _warmup(target, prompts[0], eos_token_id)
    samples: list[list[float]] = [[] for _ in units]
    totals: list[float] = []  # total plain time at each timing point

    def time_plain() -> None:
        for _ in range(repeats):
            point = 0.0
            for i, u in enumerate(units):
                seconds = _time_plain(
                    target, u.prompt, max_new_tokens, eos_token_id, sampling, u.seed
                )
                samples[i].append(seconds)
                point += seconds
            totals.append(point)

    time_plain()
    lengths = [u.prompt_length for u in units]
    context = int(statistics.median(lengths)) + max_new_tokens // 2
    costs = measure_costs(
        target,
        draft,
        context,
        lengths,
        max_draft=max(p.num_assistant_tokens for p in policies),
        calibration_tokens=max(max_new_tokens, 2),  # calibrate at the length being predicted
        eos_token_id=eos_token_id,
        between=time_plain,  # plain timings spread over the same machine states as the costs
        sampling=sampling,
    )
    plain = [statistics.median(s) for s in samples]
    noise = statistics.pstdev(totals) / statistics.fmean(totals) if len(totals) > 1 else 0.0
    plain_total = sum(plain)
    predictions = []
    for policy in policies:
        seconds = drafted = accepted = rounds_total = 0.0
        for u in units:
            # The expectation over the draws (one draw when greedy: exact).
            for trace in u.traces:
                rounds = replay(trace, policy)
                share = 1.0 / len(u.traces)
                seconds += share * predict_seconds(rounds, u.prompt_length, costs)
                drafted += share * sum(r.drafted for r in rounds)
                accepted += share * sum(r.accepted for r in rounds)
                rounds_total += share * len(rounds)
        predictions.append(
            Prediction(
                policy=policy.label(),
                num_assistant_tokens=policy.num_assistant_tokens,
                schedule=policy.schedule,
                confidence_threshold=policy.confidence_threshold,
                predicted_seconds=seconds,
                speedup=plain_total / seconds if seconds > 0 else math.inf,
                rounds=round(rounds_total),
                drafted=round(drafted),
                accepted=round(accepted),
            )
        )
    tokens = sum(u.output_length for u in units)
    # Plain time per decoded token: without the prefills, which emit the first tokens.
    prefills = sum(costs.prefill(u.prompt_length) for u in units)
    decoded = sum(max(u.output_length - 1, 0) for u in units)
    per_token = max(plain_total - prefills, 0.0) / decoded if decoded else 0.0
    break_even = (
        {f"g={g}": _break_even(costs, per_token, g) for g in (1, 2, 4, 8)} if per_token > 0 else {}
    )
    return Advice(
        prompts=len(prompts),
        tokens=tokens,
        plain_seconds=plain_total,
        acceptance=sum(u.accept_sum for u in units) / tokens if tokens else 0.0,
        predictions=predictions,
        recommended=None,
        margin=0.0,
        costs=asdict(costs),
        break_even_acceptance=break_even,
        timing_noise=noise,
        sampling=asdict(sampling) if sampling is not None else None,
        draft_warp_repeats=draft_warp_repeats() if sampling is not None else None,
    )

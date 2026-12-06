"""Measure what each part of assisted generation costs on this machine.

Wall-clock seconds, medians after a warmup:

* ``target_forward[k]``: the target running ``k`` new tokens against a KV
  cache of a given length (the verify step runs ``k = drafted + 1``).
  Timed in interleaved passes over all ``k`` so that drift (frequency
  scaling, other load) spreads over every size, then made non-decreasing
  in ``k``;
* ``target_prefill`` / ``draft_prefill``: a forward over a whole prompt;
* ``draft_token`` and ``round_overhead``: the cost of one drafted token
  inside the draft's ``generate`` loop, and of everything else in a round
  (the draft's ``generate`` call, the comparison, cache cropping). Both are
  fitted by least squares to short real assisted runs at several draft
  lengths on a fixed random prompt, never on the prompts being advised on,
  using the exact round structure :func:`~flashspec.advisor.replay.replay`
  gives for those runs.
"""

from __future__ import annotations

import inspect
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from transformers import PreTrainedModel

from flashspec.advisor.replay import Iteration, Policy, replay
from flashspec.advisor.trace import EosIds, greedy_trace, plain_generation_config

__all__ = ["Costs", "assisted_generate", "measure_costs", "predict_seconds", "synchronize"]

#: Draft lengths of the calibration runs; spread out so the fit separates
#: per-round from per-token cost.
CALIBRATION_POLICIES = (Policy(1), Policy(4), Policy(8))


@dataclass
class Costs:
    """Measured costs in seconds; see the module docstring."""

    context: int
    target_forward: dict[int, float]
    draft_token: float
    round_overhead: float
    target_prefill: dict[int, float] = field(default_factory=dict)
    draft_prefill: dict[int, float] = field(default_factory=dict)
    calibration: list[dict[str, float]] = field(default_factory=list)

    def verify(self, tokens: int) -> float:
        """Target forward over ``tokens`` new tokens (extrapolated past the measured range)."""
        if tokens in self.target_forward:
            return self.target_forward[tokens]
        top = max(self.target_forward)
        step = self.target_forward[top] - self.target_forward.get(top - 1, 0.0)
        return self.target_forward[top] + max(step, 0.0) * (tokens - top)


def synchronize(device: torch.device) -> None:
    """Wait for queued work on ``device``; CUDA and MPS run asynchronously.

    Without this a timer around a GPU call measures the kernel launch, not
    the work, and every cost comes out far too small.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _median_seconds(fn: Callable[[], object], repeats: int, device: torch.device) -> float:
    fn()  # warmup
    times = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _cache_argument(model: PreTrainedModel) -> str:
    """Name the forward's KV-cache argument: ``cache`` (transformers 5) or ``past_key_values``."""
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


def _random_ids(n: int, vocab: int, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, vocab, (1, n), generator=generator).to(device)


@torch.no_grad()
def _forward_times(
    model: PreTrainedModel, context: int, ks: Sequence[int], repeats: int
) -> dict[int, float]:
    """Median time of a ``k``-token forward on a warm cache, for each ``k``."""
    device = next(model.parameters()).device
    vocab = int(model.config.vocab_size)
    name = _cache_argument(model)
    prefix = _random_ids(context, vocab, 0, device)
    out = model(input_ids=prefix, use_cache=True)
    cache = getattr(out, "cache", None) or out.past_key_values
    inputs = {k: _random_ids(k, vocab, k, device) for k in ks}
    samples: dict[int, list[float]] = {k: [] for k in ks}
    order = list(ks)
    for rep in range(repeats + 1):
        shift = rep % len(order)
        for k in order[shift:] + order[:shift]:
            synchronize(device)
            start = time.perf_counter()
            model(input_ids=inputs[k], use_cache=True, **{name: cache})
            synchronize(device)
            elapsed = time.perf_counter() - start
            cache.crop(-k)  # negative: tokens to drop (transformers 4 and 5)
            if rep:  # the first pass is a warmup
                samples[k].append(elapsed)
    medians = {k: statistics.median(v) for k, v in samples.items()}
    result, floor = {}, 0.0
    for k in sorted(medians):  # a longer forward never costs less
        floor = max(floor, medians[k])
        result[k] = floor
    return result


@torch.no_grad()
def _prefill_time(model: PreTrainedModel, length: int, repeats: int) -> float:
    device = next(model.parameters()).device
    ids = _random_ids(length, int(model.config.vocab_size), 1, device)
    return _median_seconds(lambda: model(input_ids=ids, use_cache=True), repeats, device)


def assisted_generate(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    policy: Policy,
    eos_token_id: EosIds,
) -> torch.Tensor:
    """Greedy ``generate(assistant_model=draft)`` with ``policy`` set where transformers reads it.

    ``transformers`` takes the draft-length settings from the draft's own
    ``generation_config``; as ``generate`` arguments they are ignored. The
    draft's config is replaced for the call and restored after.
    """
    ids = prompt_ids.reshape(1, -1).to(next(target.parameters()).device)
    saved = draft.generation_config
    configured = plain_generation_config(eos_token_id, max_new_tokens)
    configured.num_assistant_tokens = policy.num_assistant_tokens
    configured.num_assistant_tokens_schedule = policy.schedule
    configured.assistant_confidence_threshold = policy.confidence_threshold or 0.0
    draft.generation_config = configured
    model: Any = target
    try:
        with torch.no_grad():
            out: torch.Tensor = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                assistant_model=draft,
                generation_config=plain_generation_config(eos_token_id, max_new_tokens),
            )
    finally:
        draft.generation_config = saved
    return out


def predict_seconds(rounds: Sequence[Iteration], prompt_length: int, costs: Costs) -> float:
    """Predicted wall time of an assisted run with these rounds."""
    seconds = costs.target_prefill.get(prompt_length, 0.0) + costs.draft_prefill.get(
        prompt_length, 0.0
    )
    for r in rounds:
        seconds += costs.round_overhead + r.drafted * costs.draft_token + costs.verify(r.verified)
    return seconds


def _fit_two(rows: Sequence[tuple[float, float, float]]) -> tuple[float, float]:
    """Least squares ``y = a * x1 + b * x2`` with ``a, b >= 0``."""

    def solve_one(i: int) -> float:
        num = sum(r[i] * r[2] for r in rows)
        den = sum(r[i] * r[i] for r in rows)
        return max(num / den, 0.0) if den > 0 else 0.0

    s11 = sum(r[0] * r[0] for r in rows)
    s22 = sum(r[1] * r[1] for r in rows)
    s12 = sum(r[0] * r[1] for r in rows)
    s1y = sum(r[0] * r[2] for r in rows)
    s2y = sum(r[1] * r[2] for r in rows)
    det = s11 * s22 - s12 * s12
    if det > 0:
        a = (s1y * s22 - s2y * s12) / det
        b = (s2y * s11 - s1y * s12) / det
        if a >= 0 and b >= 0:
            return a, b
    # The unconstrained optimum is outside the feasible set: best one-term fit.
    only_a, only_b = solve_one(0), solve_one(1)

    def error(a: float, b: float) -> float:
        return sum((a * r[0] + b * r[1] - r[2]) ** 2 for r in rows)

    return (only_a, 0.0) if error(only_a, 0.0) <= error(0.0, only_b) else (0.0, only_b)


def measure_costs(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    context: int,
    prompt_lengths: Sequence[int],
    max_draft: int,
    repeats: int = 7,
    calibration_tokens: int = 48,
    eos_token_id: EosIds = None,
) -> Costs:
    """Measure :class:`Costs` for this pair on this machine.

    Parameters
    ----------
    target, draft : PreTrainedModel
        The pair, in eval mode, on the device they will run on.
    context : int
        KV-cache length for the per-token measurements; a typical prompt
        length plus half the output is a good choice.
    prompt_lengths : Sequence[int]
        Prompt lengths to measure the prefill for.
    max_draft : int
        Largest draft length to be predicted; target forwards are measured
        for ``1 .. max_draft + 1`` tokens.
    repeats : int
        Timed repeats per measurement (median).
    calibration_tokens : int
        Output length of each calibration run.
    eos_token_id : int or Sequence[int], optional
        End-of-sequence id(s), as in the runs being predicted.
    """
    costs = Costs(
        context=context,
        target_forward=_forward_times(target, context, range(1, max_draft + 2), repeats),
        draft_token=0.0,
        round_overhead=0.0,
    )
    device = next(target.parameters()).device
    length = max(8, min(prompt_lengths)) if prompt_lengths else 32
    for n in sorted({*prompt_lengths, length}):
        costs.target_prefill[n] = _prefill_time(target, n, repeats)
        costs.draft_prefill[n] = _prefill_time(draft, n, repeats)

    # Fit per-round and per-drafted-token cost on a fixed random prompt.
    prompt = _random_ids(length, int(target.config.vocab_size), 3, device).reshape(-1)
    run = greedy_trace(target, draft, prompt, calibration_tokens, eos_token_id)
    rows = []
    for policy in CALIBRATION_POLICIES:
        rounds = replay(run.trace, policy)
        measured = _median_seconds(
            partial(
                assisted_generate, target, draft, prompt, calibration_tokens, policy, eos_token_id
            ),
            max(3, repeats // 2),
            device,
        )
        fixed = predict_seconds(rounds, length, costs)  # prefills and verify forwards only
        drafted = sum(r.drafted for r in rounds)
        rows.append((float(len(rounds)), float(drafted), measured - fixed))
        costs.calibration.append(
            {
                "num_assistant_tokens": float(policy.num_assistant_tokens),
                "rounds": float(len(rounds)),
                "drafted": float(drafted),
                "measured_seconds": measured,
                "verify_and_prefill_seconds": fixed,
            }
        )
    costs.round_overhead, costs.draft_token = _fit_two(rows)
    return costs

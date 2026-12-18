"""Measure what each part of assisted generation costs on this machine.

Wall-clock seconds, medians after a warmup:

* ``target_forward[k]``: the target running ``k`` new tokens against a KV
  cache of a given length (the verify step runs ``k = drafted + 1``).
  Timed in interleaved passes over all ``k`` so that drift (frequency
  scaling, other load) spreads over every size, then made non-decreasing
  in ``k`` by isotonic regression;
* ``target_prefill`` / ``draft_prefill``: a forward over a whole prompt,
  keeping the logits of the last position only, as ``generate`` does;
  ``target_first``: the target's first forward, over the prompt and
  ``max_draft`` drafted tokens at once (the first round has no separate
  prefill: the target sees the prompt and the first draft together);
* ``draft_token``: one drafted token inside the draft's ``generate`` loop,
  measured directly as the slope of the draft's ``generate`` time over
  several fixed lengths. With sampling, it and ``target_forward`` are then
  replaced by the times of the same steps inside the calibration's real
  assisted runs (:func:`_in_run_costs`), and the benchmark values are kept;
* ``call_overhead`` and ``round_overhead``: the fixed cost of a
  ``generate`` call and of a round (the draft's ``generate`` call, the
  comparison, cache cropping). Both are fitted by non-negative least
  squares to real assisted runs on a fixed random prompt, never on the
  prompts being advised on, at several draft lengths and output lengths:
  1 and 4 tokens, which pin the fixed costs (one new token needs no draft
  at all), and the output length being predicted and half of it. Each run
  is described by the exact round structure
  :func:`~flashspec.advisor.replay.replay` gives for it.
"""

from __future__ import annotations

import inspect
import itertools
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import torch
from transformers import LogitsProcessorList, PreTrainedModel

from flashspec.advisor.replay import Iteration, Policy, replay
from flashspec.advisor.sampling import Sampling
from flashspec.advisor.trace import (
    EosIds,
    greedy_trace,
    neutral_generation_configs,
    plain_generation_config,
    resolve_eos,
)

__all__ = ["Costs", "assisted_generate", "measure_costs", "predict_seconds", "synchronize"]

#: Draft lengths of the calibration runs; spread out so the fit separates
#: per-round from per-token cost. Each runs at several output lengths, down
#: to one token, which separates per-call from per-round cost.
CALIBRATION_POLICIES = (Policy(1), Policy(2), Policy(4), Policy(8))

#: Timed repeats of each calibration run (median).
CALIBRATION_REPEATS = 5


def _interpolate(table: dict[int, float], n: int) -> float:
    """Value of a measured ``length -> seconds`` table at ``n`` (linear, flat outside)."""
    if not table:
        raise ValueError("no measurements to interpolate")
    if n in table:
        return table[n]
    keys = sorted(table)
    if n <= keys[0]:
        return table[keys[0]]
    if n >= keys[-1]:
        return table[keys[-1]]
    hi = next(k for k in keys if k > n)
    lo = max(k for k in keys if k < n)
    return table[lo] + (table[hi] - table[lo]) * (n - lo) / (hi - lo)


@dataclass
class Costs:
    """Measured costs in seconds; see the module docstring."""

    context: int
    target_forward: dict[int, float]
    draft_token: float
    round_overhead: float
    call_overhead: float = 0.0
    max_draft: int = 0
    #: Sampling only: seconds per verified position for the warpers and the
    #: two softmaxes ``_speculative_sampling`` adds. Zero for greedy.
    verify_position: float = 0.0
    target_prefill: dict[int, float] = field(default_factory=dict)
    target_first: dict[int, float] = field(default_factory=dict)
    draft_prefill: dict[int, float] = field(default_factory=dict)
    calibration: list[dict[str, float]] = field(default_factory=list)
    #: Sampling only: ``draft_token`` and ``target_forward`` as the separate
    #: benchmarks measured them, before the in-run values replaced them, and
    #: how many in-run rounds the replacement rests on (see :func:`_in_run_costs`).
    draft_token_benchmark: float | None = None
    target_forward_benchmark: dict[int, float] = field(default_factory=dict)
    in_run_rounds: int = 0

    def verify(self, tokens: int) -> float:
        """Target forward over ``tokens`` new tokens on a warm cache.

        Past the measured range, extended along the least-squares slope of
        the upper half of the measurements.
        """
        if tokens in self.target_forward:
            return self.target_forward[tokens]
        ks = sorted(self.target_forward)
        top = ks[-1]
        if tokens < ks[0]:
            return self.target_forward[ks[0]]
        upper = ks[len(ks) // 2 :]
        slope = 0.0
        if len(upper) > 1:
            mean_k = statistics.fmean(upper)
            mean_t = statistics.fmean(self.target_forward[k] for k in upper)
            num = sum((k - mean_k) * (self.target_forward[k] - mean_t) for k in upper)
            den = sum((k - mean_k) ** 2 for k in upper)
            slope = max(num / den, 0.0)
        return self.target_forward[top] + slope * (tokens - top)

    def prefill(self, prompt_length: int) -> float:
        """Return the target's prefill time over ``prompt_length`` tokens (interpolated)."""
        return _interpolate(self.target_prefill, prompt_length)

    def first_forward(self, prompt_length: int, drafted: int) -> float:
        """Return the time of the target's first forward: the prompt and ``drafted`` tokens."""
        prefill = self.prefill(prompt_length)
        if drafted <= 0 or not self.target_first or self.max_draft <= 0:
            return prefill
        full = _interpolate(self.target_first, prompt_length)
        return prefill + max(full - prefill, 0.0) * drafted / self.max_draft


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


def _isotonic(values: Sequence[float]) -> list[float]:
    """Least-squares non-decreasing fit (pool adjacent violators).

    A longer forward never costs less, but noisy medians can say so; pooling
    the violators averages them instead of lifting every later value to the
    largest one seen, which would bias the curve upward.
    """
    blocks: list[list[float]] = []  # [sum, count]
    for v in values:
        blocks.append([v, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    out: list[float] = []
    for total, count in blocks:
        out += [total / count] * int(count)
    return out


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
    if hasattr(cache, "activate_past_recording"):
        # As assisted generation does: linear-attention (Qwen3.5) and sliding-window
        # (Gemma 3) cache layers can only be cropped while recording past states.
        cache.activate_past_recording(recurrent_states_to_keep=max(ks))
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
    keys = sorted(samples)
    fitted = _isotonic([statistics.median(samples[k]) for k in keys])
    return dict(zip(keys, fitted, strict=True))


@torch.no_grad()
def _prefill_time(model: PreTrainedModel, length: int, repeats: int, keep: int = 1) -> float:
    """Median time of a forward over ``length`` fresh tokens, keeping ``keep`` logits.

    ``generate`` computes the logits of the positions it needs only
    (``logits_to_keep``); over a long prompt and a large vocabulary the
    other positions would cost a noticeable extra matmul.
    """
    device = next(model.parameters()).device
    ids = _random_ids(length, int(model.config.vocab_size), 1, device)
    supports = getattr(model, "_supports_logits_to_keep", None)
    extra = {"logits_to_keep": keep} if callable(supports) and supports() else {}
    return _median_seconds(lambda: model(input_ids=ids, use_cache=True, **extra), repeats, device)


#: Draft lengths timed to measure the cost of one drafted token.
DRAFT_STEPS = (1, 2, 3, 4, 6, 8)


@torch.no_grad()
def _draft_token_time(
    draft: PreTrainedModel, length: int, repeats: int, sampling: Sampling | None = None
) -> float:
    """Seconds per token of the draft's own ``generate`` loop, loop overhead included.

    Times ``draft.generate`` for several fixed lengths, interleaved, and
    returns the least-squares slope of median time against length: the
    intercept (prefill, call setup) belongs to the round, the slope to each
    drafted token. Measured directly rather than fitted to assisted runs,
    where it is confounded with the per-round cost.

    With ``sampling``, the draft samples the way it does inside assisted
    generation: the warpers from the generation config, plus any further
    copies the installed ``transformers`` passes as a processor list
    (``draft_warp_repeats``).
    """
    device = next(draft.parameters()).device
    ids = _random_ids(length, int(draft.config.vocab_size), 5, device)
    model: Any = draft
    configs = {k: plain_generation_config([], k) for k in DRAFT_STEPS}
    extra: dict[str, Any] = {}
    if sampling is not None:
        for config in configs.values():
            for name, value in sampling.generate_kwargs().items():
                setattr(config, name, value)
        # The config adds the warpers once; pass the rest as the processor
        # list, as assisted generation does.
        extra["logits_processor"] = LogitsProcessorList(
            list(sampling.draft_warpers())[len(sampling.warpers()) :]
        )
    samples: dict[int, list[float]] = {k: [] for k in DRAFT_STEPS}
    for rep in range(repeats + 1):
        order = DRAFT_STEPS[rep % len(DRAFT_STEPS) :] + DRAFT_STEPS[: rep % len(DRAFT_STEPS)]
        for k in order:
            synchronize(device)
            start = time.perf_counter()
            model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=configs[k],
                **extra,
            )
            synchronize(device)
            if rep:  # the first pass is a warmup
                samples[k].append(time.perf_counter() - start)
    xs = list(DRAFT_STEPS)
    ys = [statistics.median(samples[k]) for k in xs]
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den = sum((x - mean_x) ** 2 for x in xs)
    return max(num / den, 0.0)


def _verify_position_time(
    vocab: int, sampling: Sampling, repeats: int, device: torch.device
) -> float:
    """Seconds per verified position that sampling adds to a round.

    ``_assisted_decoding`` applies the warpers to each verified position in a
    Python loop, and ``_speculative_sampling`` takes the softmax of the
    target's and the draft's scores. Timed on one row of the vocabulary size,
    on the models' device.
    """
    generator = torch.Generator().manual_seed(11)
    rows = (torch.randn((64, vocab), generator=generator) * 4).to(device)
    ids = torch.zeros((1, 1), dtype=torch.long, device=device)
    warpers = sampling.warpers()
    samples = []
    for rep_index in range(max(repeats, 1) + 1):
        synchronize(device)
        start = time.perf_counter()
        for row in rows:
            scores = warpers(cast(torch.LongTensor, ids), row.view(1, -1).clone())
            torch.softmax(scores, dim=-1)
            torch.softmax(row, dim=-1)
        synchronize(device)
        if rep_index:  # the first pass is a warmup
            samples.append((time.perf_counter() - start) / len(rows))
    return statistics.median(samples)


class _RoundRecorder:
    """Rebuilds the rounds of a real assisted run from forward hooks, and times them.

    Every target forward closes a round; the draft forwards since the
    previous one are its drafted tokens. A round's drafting time runs from
    its first draft forward's start to its last one's end; the target's
    forward is timed on its own. On asynchronous devices the hooks
    synchronize, so that each time covers its forward's work.
    """

    def __init__(
        self, target: PreTrainedModel, draft: PreTrainedModel, device: torch.device | None = None
    ) -> None:
        self._device = device if device is not None else torch.device("cpu")
        self.drafted: list[int] = []
        self._timed: list[tuple[int, float, float]] = []
        self._pending = 0
        self._draft_began: float | None = None
        self._draft_end = 0.0
        self._target_began = 0.0
        self._handles = [
            target.register_forward_pre_hook(self._target_start),
            target.register_forward_hook(self._target),
            draft.register_forward_pre_hook(self._draft_start),
            draft.register_forward_hook(self._draft),
        ]

    def _now(self) -> float:
        synchronize(self._device)
        return time.perf_counter()

    def _target_start(self, *_: object) -> None:
        self._target_began = self._now()

    def _target(self, *_: object) -> None:
        end = self._now()
        drafting = self._draft_end - self._draft_began if self._draft_began is not None else 0.0
        self.drafted.append(self._pending)
        self._timed.append((self._pending, drafting, end - self._target_began))
        self._pending, self._draft_began = 0, None

    def _draft_start(self, *_: object) -> None:
        if self._draft_began is None:
            self._draft_began = self._now()

    def _draft(self, *_: object) -> None:
        self._pending += 1
        self._draft_end = self._now()

    def reset(self) -> None:
        self.drafted, self._timed, self._pending, self._draft_began = [], [], 0, None

    def rounds(self) -> list[Iteration]:
        return [Iteration(start=0, drafted=d, accepted=0, emitted=0) for d in self.drafted]

    def timed_rounds(self) -> list[tuple[int, float, float]]:
        """Per round: tokens drafted, drafting seconds, target forward seconds."""
        return list(self._timed)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def assisted_generate(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    policy: Policy,
    eos_token_id: EosIds = None,
    sampling: Sampling | None = None,
) -> torch.Tensor:
    """``generate(assistant_model=draft)`` with ``policy`` set where transformers reads it.

    Greedy, or sampled with ``sampling``.

    ``transformers`` takes the draft-length settings from the draft's own
    ``generation_config``; as ``generate`` arguments they are ignored. Both
    models get a neutral config for the call (no penalties or processors
    inherited from the checkpoints), with the policy on the draft's; both
    are restored after.
    """
    eos_token_id = resolve_eos(target, eos_token_id)
    ids = prompt_ids.reshape(1, -1).to(next(target.parameters()).device)
    configured = plain_generation_config(eos_token_id, max_new_tokens)
    configured.num_assistant_tokens = policy.num_assistant_tokens
    configured.num_assistant_tokens_schedule = policy.schedule
    configured.assistant_confidence_threshold = policy.confidence_threshold or 0.0
    call = plain_generation_config(eos_token_id, max_new_tokens)
    if sampling is not None:
        for name, value in sampling.generate_kwargs().items():
            setattr(call, name, value)
    model: Any = target
    with neutral_generation_configs(target, draft):
        draft.generation_config = configured
        with torch.no_grad():
            out: torch.Tensor = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                assistant_model=draft,
                generation_config=call,
            )
    return out


def predict_seconds(rounds: Sequence[Iteration], prompt_length: int, costs: Costs) -> float:
    """Predicted wall time of an assisted run with these rounds.

    The first round differs from the rest: the draft's prefill yields its
    first token, and the target's prefill and first verify are one forward.
    A round that drafts nothing (the budget allows no draft) runs no draft.
    """
    seconds = costs.call_overhead
    for index, r in enumerate(rounds):
        seconds += costs.round_overhead + r.verified * costs.verify_position
        if index == 0:
            seconds += costs.first_forward(prompt_length, r.drafted)
            if r.drafted:
                seconds += _interpolate(costs.draft_prefill, prompt_length)
                seconds += (r.drafted - 1) * costs.draft_token
        else:
            seconds += r.drafted * costs.draft_token + costs.verify(r.verified)
    return seconds


def charged_draft_tokens(rounds: Sequence[Iteration]) -> int:
    """Drafted tokens :func:`predict_seconds` charges at ``draft_token`` each.

    The first round's first draft token comes out of the draft's prefill.
    """
    total = sum(r.drafted for r in rounds)
    return total - 1 if rounds and rounds[0].drafted else total


def _solve(rows: Sequence[Sequence[float]], active: Sequence[int]) -> list[float] | None:
    """Unconstrained least squares on the ``active`` columns; ``None`` if singular."""
    x = torch.tensor([[r[i] for i in active] for r in rows], dtype=torch.float64)
    y = torch.tensor([[r[-1]] for r in rows], dtype=torch.float64)
    if int(torch.linalg.matrix_rank(x)) < len(active):
        return None
    solution = torch.linalg.lstsq(x, y).solution.reshape(-1).tolist()
    return [float(v) for v in solution]


def _nnls(rows: Sequence[Sequence[float]]) -> list[float]:
    """Least squares ``y = sum_i c_i * x_i`` with every ``c_i >= 0``.

    Each row is ``(x_1, ..., x_n, y)``. Exact for a handful of columns: it
    tries every subset of free columns and keeps the best feasible fit.
    """
    n = len(rows[0]) - 1
    best: tuple[float, list[float]] = (float("inf"), [0.0] * n)
    for size in range(n + 1):
        for active in itertools.combinations(range(n), size):
            coefficients = [0.0] * n
            if active:
                solved = _solve(rows, active)
                if solved is None or min(solved) < 0:
                    continue
                for i, value in zip(active, solved, strict=True):
                    coefficients[i] = value
            error = sum(
                (sum(c * r[i] for i, c in enumerate(coefficients)) - r[-1]) ** 2 for r in rows
            )
            if error < best[0] - 1e-18:
                best = (error, coefficients)
    return best[1]


def measure_costs(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    context: int,
    prompt_lengths: Sequence[int],
    max_draft: int,
    repeats: int = 7,
    calibration_tokens: int = 48,
    eos_token_id: EosIds = None,
    between: Callable[[], None] | None = None,
    sampling: Sampling | None = None,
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
        Longer output length of the calibration runs (the shorter is half).
    eos_token_id : int or Sequence[int], optional
        End-of-sequence id(s), as in the runs being predicted; ``None``
        takes the target's.
    between : callable, optional
        Called after each stage (forward times, prefills, each calibration
        length). The advisor times plain generation there, so that plain
        and assisted costs are measured across the same machine states: on
        CPUs with mixed core types or aggressive power management, speed
        can drift by more than 10% between phases of a run.
    """
    eos_token_id = resolve_eos(target, eos_token_id)
    with neutral_generation_configs(target, draft):
        return _measure_costs(
            target,
            draft,
            context,
            prompt_lengths,
            max_draft,
            repeats,
            calibration_tokens,
            eos_token_id,
            between or (lambda: None),
            sampling,
        )


def _measure_costs(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    context: int,
    prompt_lengths: Sequence[int],
    max_draft: int,
    repeats: int,
    calibration_tokens: int,
    eos_token_id: EosIds,
    between: Callable[[], None],
    sampling: Sampling | None = None,
) -> Costs:
    costs = Costs(
        context=context,
        target_forward=_forward_times(target, context, range(1, max_draft + 2), repeats),
        draft_token=0.0,
        round_overhead=0.0,
        max_draft=max_draft,
    )
    between()
    device = next(target.parameters()).device
    length = max(8, int(statistics.median(prompt_lengths))) if prompt_lengths else 32
    for n in sorted({*prompt_lengths, length}):
        costs.target_prefill[n] = _prefill_time(target, n, repeats)
        costs.target_first[n] = _prefill_time(target, n + max_draft, repeats, keep=max_draft + 1)
        costs.draft_prefill[n] = _prefill_time(draft, n, repeats)
    costs.draft_token = _draft_token_time(draft, length, repeats, sampling)
    if sampling is not None:
        costs.verify_position = _verify_position_time(
            int(target.config.vocab_size), sampling, repeats, device
        )
    between()

    # Fit per-call and per-round cost on a fixed random prompt.
    prompt = _random_ids(length, int(target.config.vocab_size), 3, device).reshape(-1)
    rows = []
    long_runs = (max(2, calibration_tokens // 2), calibration_tokens)
    short_runs = tuple(n for n in (1, 4) if n < long_runs[0])
    sampled_runs: list[_TimedRun] = []
    for tokens in (*short_runs, *long_runs):
        if sampling is not None:
            sampled_runs.extend(
                _sampled_calibration(
                    target, draft, prompt, tokens, eos_token_id, sampling, device, max_draft
                )
            )
            if tokens in long_runs:
                between()
            continue
        run = greedy_trace(target, draft, prompt, tokens, eos_token_id)
        for policy in CALIBRATION_POLICIES:
            rounds = replay(run.trace, policy)
            measured = _median_seconds(
                partial(assisted_generate, target, draft, prompt, tokens, policy, eos_token_id),
                CALIBRATION_REPEATS,
                device,
            )
            # Everything but the call and round overheads, which are still zero here.
            fixed = predict_seconds(rounds, length, costs)
            drafted = sum(r.drafted for r in rounds)
            charged = float(charged_draft_tokens(rounds))
            rows.append((1.0, float(len(rounds)), measured - fixed))
            costs.calibration.append(
                {
                    "max_new_tokens": float(tokens),
                    "num_assistant_tokens": float(policy.num_assistant_tokens),
                    "rounds": float(len(rounds)),
                    "drafted": float(drafted),
                    "charged_draft_tokens": charged,
                    "measured_seconds": measured,
                    "forward_seconds": fixed,
                }
            )
        if tokens in long_runs:
            between()
    if sampling is not None:
        _in_run_costs(costs, sampled_runs)
        rows = [_calibration_row(run, prompt.numel(), costs) for run in sampled_runs]
    costs.call_overhead, costs.round_overhead = _nnls(rows)
    return costs


@dataclass
class _TimedRun:
    """One timed sampled assisted run of the calibration."""

    max_new_tokens: int
    num_assistant_tokens: int
    seconds: float
    #: Per round: tokens drafted, seconds from the first draft forward's start
    #: to the last one's end, seconds of the target's forward.
    rounds: list[tuple[int, float, float]]

    def iterations(self) -> list[Iteration]:
        return [Iteration(start=0, drafted=d, accepted=0, emitted=0) for d, _, _ in self.rounds]


def _calibration_policies(max_draft: int) -> tuple[Policy, ...]:
    """Calibration draft lengths: the fixed spread, plus the longest draft predicted.

    Running the longest draft as well means the target's verify forwards are
    observed in real runs up to the largest size a prediction needs.
    """
    if max_draft > max(p.num_assistant_tokens for p in CALIBRATION_POLICIES):
        return (*CALIBRATION_POLICIES, Policy(max_draft))
    return CALIBRATION_POLICIES


def _sampled_calibration(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt: torch.Tensor,
    tokens: int,
    eos_token_id: EosIds,
    sampling: Sampling,
    device: torch.device,
    max_draft: int = 0,
) -> list[_TimedRun]:
    """Time sampled assisted runs, one per calibration policy and repeat.

    Each sampled run takes its own number of rounds, so the runs are not
    pooled: every run is timed, and its rounds, with the time of each round's
    drafting and verify forward, are read from forward hooks.
    """
    runs = []
    recorder = _RoundRecorder(target, draft, device)
    try:
        for policy in _calibration_policies(max_draft):
            for repeat in range(CALIBRATION_REPEATS + 1):
                recorder.reset()
                with torch.random.fork_rng():  # leave the caller's random state alone
                    torch.manual_seed(repeat)
                    synchronize(device)
                    start = time.perf_counter()
                    assisted_generate(target, draft, prompt, tokens, policy, eos_token_id, sampling)
                    synchronize(device)
                    measured = time.perf_counter() - start
                if not repeat:  # the first run is a warmup
                    continue
                timed = recorder.timed_rounds()
                runs.append(_TimedRun(tokens, policy.num_assistant_tokens, measured, timed))
    finally:
        recorder.close()
    return runs


def _in_run_costs(costs: Costs, runs: Sequence[_TimedRun], min_samples: int = 5) -> None:
    """Replace the benchmarked per-token costs with those of real assisted runs.

    Inside assisted generation the models do not run as in a separate
    benchmark: ``transformers`` records past cache states on both models so
    that rejected drafts can be rolled back, which costs time on every
    forward for linear-attention layers (Qwen3.5), and the two models
    alternate on the same cores. On development runs, costs taken from real
    assisted runs predicted the time of other prompts more closely than the
    separate benchmarks did.

    From every round after the first (the first holds the prefills):
    ``draft_token`` is the drafting time per drafted token, and
    ``target_forward[k]`` the median verify forward over ``k`` tokens where
    at least ``min_samples`` rounds verified ``k``. Other sizes keep the
    benchmark, scaled by the median in-run/benchmark ratio of the observed
    sizes. Keeps the benchmark values in ``*_benchmark``.
    """
    draft_seconds = drafted = 0.0
    verify: dict[int, list[float]] = {}
    count = 0
    for run in runs:
        for d, draft_time, target_time in run.rounds[1:]:
            count += 1
            if d:
                draft_seconds += draft_time
                drafted += d
            verify.setdefault(d + 1, []).append(target_time)
    costs.draft_token_benchmark = costs.draft_token
    costs.target_forward_benchmark = dict(costs.target_forward)
    costs.in_run_rounds = count
    if drafted:
        costs.draft_token = draft_seconds / drafted
    observed = {
        k: statistics.median(v)
        for k, v in verify.items()
        if len(v) >= min_samples and k in costs.target_forward
    }
    if not observed:
        return
    scale = statistics.median(observed[k] / costs.target_forward[k] for k in observed)
    keys = sorted(costs.target_forward)
    merged = [observed.get(k, costs.target_forward[k] * scale) for k in keys]
    costs.target_forward = dict(zip(keys, _isotonic(merged), strict=True))


def _calibration_row(
    run: _TimedRun, prompt_length: int, costs: Costs
) -> tuple[float, float, float]:
    """Return one least-squares row for the call and round overheads; log the run."""
    rounds = run.iterations()
    fixed = predict_seconds(rounds, prompt_length, costs)  # overheads still zero here
    costs.calibration.append(
        {
            "max_new_tokens": float(run.max_new_tokens),
            "num_assistant_tokens": float(run.num_assistant_tokens),
            "rounds": float(len(rounds)),
            "drafted": float(sum(r.drafted for r in rounds)),
            "charged_draft_tokens": float(charged_draft_tokens(rounds)),
            "measured_seconds": run.seconds,
            "forward_seconds": fixed,
        }
    )
    return (1.0, float(len(rounds)), run.seconds - fixed)

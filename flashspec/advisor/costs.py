"""Measure what each part of assisted generation costs on this machine.

Wall-clock seconds, medians after a warmup:

* ``target_forward[k]``: the target running ``k`` new tokens against a KV
  cache of a given length (the verify step runs ``k = drafted + 1``).
  Timed in interleaved passes over all ``k`` so that drift (frequency
  scaling, other load) spreads over every size, then made non-decreasing
  in ``k`` by isotonic regression;
* ``target_forward_short[k]``: the same after a draft shorter than the
  policy's draft length, timed only for caches with linear-attention layers.
  transformers 5.26 and 5.27 keep the policy's draft length ``N`` of
  recurrent states for the whole call, and a forward over ``k`` tokens runs
  the last ``min(N, k)`` of them one by one: all ``k`` after a short draft,
  all but one after a full draft (``target_forward``). Later versions keep
  ``k`` before every verify forward, so every forward is charged from this
  table (``verify_keeps_all``, read from the installed version);
* ``target_prefill`` / ``draft_prefill``: a forward over a whole prompt,
  keeping the logits of the last position only, as ``generate`` does;
  ``target_first``: the target's first forward, over the prompt and
  ``max_draft`` drafted tokens at once (the first round has no separate
  prefill: the target sees the prompt and the first draft together),
  keeping ``max_draft`` recurrent states (``max_draft + 1`` with
  ``verify_keeps_all``). A first round drafting ``c`` tokens is charged the
  prefill plus ``c / max_draft`` of the difference, which assumes each
  token run one by one costs the same. Not modelled: under a confidence
  threshold, transformers 5.26 and 5.27 run ``N`` tokens one by one even
  when fewer are drafted; later versions run ``c + 1``, a little more than
  this charges;
* ``draft_token``: one drafted token inside the draft's ``generate`` loop,
  measured directly as the slope of the draft's ``generate`` time over
  several fixed lengths;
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

import copy
import inspect
import itertools
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from transformers import DynamicCache, PreTrainedModel

from flashspec.advisor.replay import Iteration, Policy, replay
from flashspec.advisor.trace import (
    EosIds,
    greedy_trace,
    library_defaults,
    neutral_generation_configs,
    plain_generation_config,
    resolve_eos,
)
from flashspec.engine.drafter import reported_vocab_size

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
    target_prefill: dict[int, float] = field(default_factory=dict)
    target_first: dict[int, float] = field(default_factory=dict)
    draft_prefill: dict[int, float] = field(default_factory=dict)
    calibration: list[dict[str, float]] = field(default_factory=list)
    target_forward_short: dict[int, float] = field(default_factory=dict)
    #: Whether the installed ``transformers`` keeps every token of each
    #: verify forward, full drafts included (see :func:`_verify_keeps_all`).
    verify_keeps_all: bool = False

    def verify(self, tokens: int, draft_length: int | None = None) -> float:
        """Target forward over ``tokens`` new tokens on a warm cache.

        ``draft_length`` is the policy's ``num_assistant_tokens``: a forward
        after a shorter draft is looked up in ``target_forward_short`` when
        it was measured, and so is every forward when ``verify_keeps_all``.
        Past the measured range, extended along the least-squares slope of
        the upper half of the measurements. Under the heuristic schedule,
        drafts grow past the draft length while the cache keeps the initial
        one (unless ``verify_keeps_all``); those forwards are charged from
        ``target_forward`` as if the whole draft ran one by one, which
        overestimates them on linear-attention layers.
        """
        table = self.target_forward
        shorter = draft_length is not None and tokens <= draft_length
        if self.target_forward_short and (shorter or self.verify_keeps_all):
            table = self.target_forward_short
        if tokens in table:
            return table[tokens]
        ks = sorted(table)
        top = ks[-1]
        if tokens < ks[0]:
            return table[ks[0]]
        upper = ks[len(ks) // 2 :]
        slope = 0.0
        if len(upper) > 1:
            mean_k = statistics.fmean(upper)
            mean_t = statistics.fmean(table[k] for k in upper)
            num = sum((k - mean_k) * (table[k] - mean_t) for k in upper)
            den = sum((k - mean_k) ** 2 for k in upper)
            slope = max(num / den, 0.0)
        return table[top] + slope * (tokens - top)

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
def _warm_cache(model: PreTrainedModel, ids: torch.Tensor) -> Any:  # noqa: ANN401
    """Return the cache after a forward over ``ids``, in the state a crop leaves.

    Without past recording, linear-attention and sliding-window layers keep
    only what the next forward needs, as after the crop that follows a round
    of assisted generation with a rejected draft. A recording cache that has not been cropped
    keeps every past token, and its forwards cost more as the context grows.
    """
    out = model(input_ids=ids, use_cache=True)
    return getattr(out, "cache", None) or out.past_key_values


def _forward_times(
    model: PreTrainedModel,
    context: int,
    ks: Sequence[int],
    repeats: int,
    *,
    short: bool = False,
    keeps_all: bool = False,
) -> dict[int, float]:
    """Median time of a ``k``-token forward on a warm cache, for each ``k``.

    Each forward runs on a copy of the warm cache set up as assisted
    generation sets up the target's to verify ``k - 1`` drafted tokens:
    recording past states, keeping as many recurrent states as the policy
    drafts. That is ``k - 1`` after a full draft, and at least ``k`` after a
    ``short`` one, the same as ``k``: the forward keeps at most ``k``. With
    ``keeps_all`` (see :func:`_verify_keeps_all`), ``k`` after any draft and
    none when nothing was drafted.
    """
    device = next(model.parameters()).device
    vocab = int(model.config.vocab_size)
    name = _cache_argument(model)
    warm = _warm_cache(model, _random_ids(context, vocab, 0, device))
    inputs = {k: _random_ids(k, vocab, k, device) for k in ks}
    samples: dict[int, list[float]] = {k: [] for k in ks}
    order = list(ks)
    for rep in range(repeats + 1):
        shift = rep % len(order)
        for k in order[shift:] + order[:shift]:
            cache = copy.deepcopy(warm)
            if hasattr(cache, "activate_past_recording"):
                if keeps_all:
                    kept = k if k > 1 else 0
                else:
                    kept = k if short else k - 1
                cache.activate_past_recording(recurrent_states_to_keep=kept)
            synchronize(device)
            start = time.perf_counter()
            model(input_ids=inputs[k], use_cache=True, **{name: cache})
            synchronize(device)
            elapsed = time.perf_counter() - start
            del cache  # one copy of the warm cache at a time
            if rep:  # the first pass is a warmup
                samples[k].append(elapsed)
    keys = sorted(samples)
    fitted = _isotonic([statistics.median(samples[k]) for k in keys])
    return dict(zip(keys, fitted, strict=True))


@torch.no_grad()
def _prefill_time(
    model: PreTrainedModel, length: int, repeats: int, keep: int = 1, recording: int | None = None
) -> float:
    """Median time of a forward over ``length`` fresh tokens, keeping ``keep`` logits.

    ``generate`` computes the logits of the positions it needs only
    (``logits_to_keep``); over a long prompt and a large vocabulary the
    other positions would cost a noticeable extra matmul. With ``recording``,
    the forward runs on a new cache set up as assisted generation sets up
    its caches: recording past states, keeping ``recording`` recurrent
    states (on transformers versions that record them).
    """
    device = next(model.parameters()).device
    ids = _random_ids(length, int(model.config.vocab_size), 1, device)
    supports = getattr(model, "_supports_logits_to_keep", None)
    extra = {"logits_to_keep": keep} if callable(supports) and supports() else {}

    def forward() -> object:
        if recording is None or not _RECORDS_PAST:
            return model(input_ids=ids, use_cache=True, **extra)
        cache: Any = DynamicCache(config=model.config.get_text_config(decoder=True))
        cache.activate_past_recording(recurrent_states_to_keep=recording)
        return model(input_ids=ids, use_cache=True, **{_cache_argument(model): cache}, **extra)

    return _median_seconds(forward, repeats, device)


#: Whether this transformers records past states for assisted generation.
_RECORDS_PAST = hasattr(DynamicCache, "activate_past_recording")


def _keeps_recurrent_states(model: PreTrainedModel) -> bool:
    """Whether the number of recurrent states kept changes ``model``'s forwards.

    Only linear-attention layers keep them; for other caches a forward
    costs the same whatever the policy's draft length.
    """
    if not _RECORDS_PAST:
        return False
    cache: Any = DynamicCache(config=model.config.get_text_config(decoder=True))
    cache.activate_past_recording(recurrent_states_to_keep=1)
    return int(cache.get_recurrent_states_to_keep()) > 0


#: Draft lengths timed to measure the cost of one drafted token.
DRAFT_STEPS = (1, 2, 3, 4, 6, 8)


@torch.no_grad()
def _draft_token_time(
    draft: PreTrainedModel, length: int, repeats: int, recording: int | None = None
) -> float:
    """Seconds per token of the draft's own ``generate`` loop, loop overhead included.

    Times ``draft.generate`` for several fixed lengths, interleaved, and
    returns the least-squares slope of median time against length: the
    intercept (call setup) belongs to the round, the slope to each drafted
    token. Measured directly rather than fitted to assisted runs, where it
    is confounded with the per-round cost.

    With ``transformers`` versions that record past states, each call
    continues a copy of a warm cache over ``length - 1`` tokens, as the
    draft does after a round with a rejected draft: cropped, then recording
    again, keeping ``recording`` recurrent states. Two cases are not
    charged separately: the first round's draft, and the draft after a
    fully accepted round, which ``transformers`` does not crop. Both run on
    a cache that still holds past tokens, which costs more on long contexts
    with linear-attention or sliding-window layers. Older versions do not
    record, and each call starts a new cache as before.
    """
    device = next(draft.parameters()).device
    ids = _random_ids(length, int(draft.config.vocab_size), 5, device)
    warm = _warm_cache(draft, ids[:, :-1]) if _RECORDS_PAST else None
    name = _cache_argument(draft)
    model: Any = draft
    configs = {k: plain_generation_config([], k) for k in DRAFT_STEPS}
    for config in configs.values():
        # As assisted generation runs the draft: no deferred stop check.
        config.is_assistant = True
        config.assistant_confidence_threshold = 0.0
    samples: dict[int, list[float]] = {k: [] for k in DRAFT_STEPS}
    for rep in range(repeats + 1):
        order = DRAFT_STEPS[rep % len(DRAFT_STEPS) :] + DRAFT_STEPS[: rep % len(DRAFT_STEPS)]
        for k in order:
            extra: dict[str, Any] = {}
            if warm is not None:
                cache = copy.deepcopy(warm)
                if recording is not None:
                    cache.activate_past_recording(recurrent_states_to_keep=recording)
                extra = {name: cache}
            synchronize(device)
            start = time.perf_counter()
            model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=configs[k],
                **extra,
            )
            synchronize(device)
            elapsed = time.perf_counter() - start
            extra.clear()  # one copy of the warm cache at a time
            if rep:  # the first pass is a warmup
                samples[k].append(elapsed)
    xs = list(DRAFT_STEPS)
    ys = [statistics.median(samples[k]) for k in xs]
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den = sum((x - mean_x) ** 2 for x in xs)
    return max(num / den, 0.0)


@torch.no_grad()
def _verify_keeps_all(target: PreTrainedModel, draft: PreTrainedModel) -> bool:
    """Whether the installed ``transformers`` keeps every token of a full draft's verify forward.

    ``transformers`` 5.26 and 5.27 set the target's kept recurrent states
    once per call to the draft length, so the forward after a full draft
    keeps all its tokens but one. Later versions set it before each verify
    forward to the drafted tokens plus one (huggingface/transformers#51983).
    Read from one short assisted run instead of assumed from the version:
    with ``Policy(2)`` every verify forward after the first covers a full
    draft of two and its bonus position. Without recorded states, as on
    versions that do not record them, the answer is ``False``.
    """
    seen: list[tuple[int, int]] = []

    def record(_module: object, _args: object, kwargs: dict[str, Any]) -> None:
        cache = kwargs.get("cache", kwargs.get("past_key_values"))
        if cache is not None and hasattr(cache, "get_recurrent_states_to_keep"):
            kept = int(cache.get_recurrent_states_to_keep())
            seen.append((int(kwargs["input_ids"].shape[1]), kept))

    prompt = _random_ids(8, int(target.config.vocab_size), 4, next(target.parameters()).device)
    handle = target.register_forward_pre_hook(record, with_kwargs=True)
    try:
        assisted_generate(target, draft, prompt.reshape(-1), 6, Policy(2), [])  # no EOS stop
    finally:
        handle.remove()
    verifies = [(tokens, kept) for tokens, kept in seen[1:] if tokens == 3]
    return bool(verifies) and all(kept >= tokens for tokens, kept in verifies)


def assisted_generate(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    policy: Policy,
    eos_token_id: EosIds = None,
) -> torch.Tensor:
    """Greedy ``generate(assistant_model=draft)`` with ``policy`` set where transformers reads it.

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
    model: Any = target
    with neutral_generation_configs(target, draft):
        draft.generation_config = configured
        with torch.no_grad():
            out: torch.Tensor = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                assistant_model=draft,
                generation_config=plain_generation_config(eos_token_id, max_new_tokens),
            )
    return out


def predict_seconds(
    rounds: Sequence[Iteration],
    prompt_length: int,
    costs: Costs,
    draft_length: int | None = None,
) -> float:
    """Predicted wall time of an assisted run with these rounds.

    The first round differs from the rest: the draft's prefill yields its
    first token, and the target's prefill and first verify are one forward.
    A round that drafts nothing (the budget allows no draft) runs no draft.
    ``draft_length`` is the policy's ``num_assistant_tokens``; see
    :meth:`Costs.verify`.
    """
    seconds = costs.call_overhead
    for index, r in enumerate(rounds):
        seconds += costs.round_overhead
        if index == 0:
            seconds += costs.first_forward(prompt_length, r.drafted)
            if r.drafted:
                seconds += _interpolate(costs.draft_prefill, prompt_length)
                seconds += (r.drafted - 1) * costs.draft_token
        else:
            seconds += r.drafted * costs.draft_token + costs.verify(r.verified, draft_length)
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
    sizes = [reported_vocab_size(model) for model in (target, draft)]
    if None not in sizes and sizes[0] != sizes[1]:
        raise ValueError(
            f"The target has {sizes[0]} token ids and the draft {sizes[1]}. The advisor replays "
            "transformers' assisted generation, which needs equal sizes unless it is given both "
            "tokenizers. FlashSpec's own engine accepts such a pair."
        )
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
) -> Costs:
    costs = Costs(
        context=context,
        target_forward=_forward_times(target, context, range(1, max_draft + 2), repeats),
        draft_token=0.0,
        round_overhead=0.0,
        max_draft=max_draft,
    )
    if _keeps_recurrent_states(target):
        # Up to the calibration runs' draft lengths too, which are charged
        # with this table; a full draft's forward too where it keeps all.
        costs.verify_keeps_all = _verify_keeps_all(target, draft)
        span = max(max_draft, *(p.num_assistant_tokens for p in CALIBRATION_POLICIES))
        span += 1 if costs.verify_keeps_all else 0
        costs.target_forward_short = _forward_times(
            target,
            context,
            range(1, span + 1),
            repeats,
            short=True,
            keeps_all=costs.verify_keeps_all,
        )
    between()
    device = next(target.parameters()).device
    length = max(8, int(statistics.median(prompt_lengths))) if prompt_lengths else 32
    # The draft keeps the recurrent states of the draft length in its own
    # generation config, copied from the target's: the library default here.
    draft_keeps = library_defaults().num_assistant_tokens
    for n in sorted({*prompt_lengths, length}):
        costs.target_prefill[n] = _prefill_time(target, n, repeats)
        costs.target_first[n] = _prefill_time(
            target,
            n + max_draft,
            repeats,
            keep=max_draft + 1,
            recording=max_draft + 1 if costs.verify_keeps_all else max_draft,
        )
        costs.draft_prefill[n] = _prefill_time(draft, n, repeats, recording=draft_keeps)
    costs.draft_token = _draft_token_time(draft, length, repeats, recording=draft_keeps)
    between()

    # Fit per-call and per-round cost on a fixed random prompt.
    prompt = _random_ids(length, int(target.config.vocab_size), 3, device).reshape(-1)
    rows = []
    long_runs = (max(2, calibration_tokens // 2), calibration_tokens)
    short_runs = tuple(n for n in (1, 4) if n < long_runs[0])
    for tokens in (*short_runs, *long_runs):
        run = greedy_trace(target, draft, prompt, tokens, eos_token_id)
        for policy in CALIBRATION_POLICIES:
            rounds = replay(run.trace, policy)
            measured = _median_seconds(
                partial(assisted_generate, target, draft, prompt, tokens, policy, eos_token_id),
                CALIBRATION_REPEATS,
                device,
            )
            # Everything but the call and round overheads, which are still zero here.
            fixed = predict_seconds(rounds, length, costs, policy.num_assistant_tokens)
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
    costs.call_overhead, costs.round_overhead = _nnls(rows)
    return costs

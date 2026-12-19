"""Record a greedy trace: what the draft says along the target's output.

One plain greedy run of the target gives its output ``y``. One forward of
the draft over the prompt and ``y`` gives, at every output position, the
draft's argmax and its probability. After a position where the draft is
wrong, the draft would keep proposing from its own wrong token; those
proposals are generated on demand, only when a confidence threshold needs
their probabilities.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from transformers import GenerationConfig, PreTrainedModel

from flashspec.advisor.replay import GreedyTrace, Policy

__all__ = [
    "EosIds",
    "TracedRun",
    "checkpoint_overrides",
    "eos_set",
    "greedy_trace",
    "library_defaults",
    "neutral_generation_configs",
    "plain_generation_config",
    "resolve_eos",
]

#: One end-of-sequence id, several (chat models often have two), or none.
EosIds = int | Sequence[int] | None


def eos_set(eos_token_id: EosIds) -> frozenset[int]:
    """Return the end-of-sequence ids as a set."""
    if eos_token_id is None:
        return frozenset()
    if isinstance(eos_token_id, int):
        return frozenset({eos_token_id})
    return frozenset(int(t) for t in eos_token_id)


def resolve_eos(model: PreTrainedModel, eos_token_id: EosIds) -> EosIds:
    """Return ``eos_token_id``, or the model's own when it is ``None`` (what ``generate`` does).

    Pass an empty sequence for no end-of-sequence token.
    """
    return model.generation_config.eos_token_id if eos_token_id is None else eos_token_id


#: ``GenerationConfig`` fields that change what greedy decoding emits, or when
#: it stops, when a checkpoint sets them away from the library default.
GREEDY_CHANGING_FIELDS = (
    "do_sample",
    "num_beams",
    "penalty_alpha",
    "dola_layers",
    "repetition_penalty",
    "encoder_repetition_penalty",
    "no_repeat_ngram_size",
    "encoder_no_repeat_ngram_size",
    "bad_words_ids",
    "min_length",
    "min_new_tokens",
    "forced_bos_token_id",
    "forced_eos_token_id",
    "suppress_tokens",
    "begin_suppress_tokens",
    "sequence_bias",
    "exponential_decay_length_penalty",
    "renormalize_logits",
    "stop_strings",
    "guidance_scale",
    "max_time",
    "watermarking_config",
)


def checkpoint_overrides(model: PreTrainedModel) -> dict[str, Any]:
    """Return the fields of ``model.generation_config`` that change greedy decoding.

    ``generate`` fills every field a caller leaves unset from the model's
    ``generation_config``, so a checkpoint that ships, say,
    ``repetition_penalty: 1.05`` changes every call that does not override
    it. The advisor runs without these (see
    :func:`neutral_generation_configs`); this lists what a production call
    has to turn off for its predictions to hold.
    """
    config = model.generation_config
    defaults = GenerationConfig()._get_default_generation_params()  # type: ignore[no-untyped-call]
    found = {}
    for name in GREEDY_CHANGING_FIELDS:
        value = getattr(config, name, None)
        if value is not None and value != defaults.get(name, None) and value is not False:
            found[name] = value
    return found


@contextmanager
def neutral_generation_configs(*models: PreTrainedModel) -> Iterator[None]:
    """Give each model a library-default ``generation_config`` for the duration.

    Without this, ``generate`` inherits penalties and processors from the
    checkpoint into both the target and the draft, and the greedy trace (a
    plain argmax of the draft) no longer describes the real run.
    """
    saved = [m.generation_config for m in models]
    try:
        for m in models:
            m.generation_config = GenerationConfig()  # type: ignore[no-untyped-call]
        yield
    finally:
        for m, config in zip(models, saved, strict=True):
            m.generation_config = config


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


def plain_generation_config(eos_token_id: EosIds, max_new_tokens: int) -> GenerationConfig:
    """Build a greedy config; use it inside :func:`neutral_generation_configs`."""
    ids = sorted(eos_set(eos_token_id))
    return GenerationConfig(  # type: ignore[no-untyped-call]
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=ids if len(ids) > 1 else (ids[0] if ids else None),
        pad_token_id=ids[0] if ids else None,
    )


@dataclass
class TracedRun:
    """A plain greedy run and the draft's view of it.

    Attributes
    ----------
    prompt_length : int
        Prompt tokens.
    output : list[int]
        The target's new tokens.
    seconds : float
        Wall time of the plain ``generate`` call that produced ``output``.
    trace : GreedyTrace
        Input for :func:`flashspec.advisor.replay.replay`.
    """

    prompt_length: int
    output: list[int]
    seconds: float
    trace: GreedyTrace


class _AfterMismatch:
    """Draft proposals after a wrong token, generated once and cached."""

    def __init__(
        self,
        draft: PreTrainedModel,
        prefix: torch.Tensor,
        output: Sequence[int],
        wrong: Sequence[int],
        eos_token_id: EosIds,
    ) -> None:
        self._draft = draft
        self._prefix = prefix
        self._output = output
        self._wrong = wrong
        self._eos = eos_token_id
        self._eos_ids = eos_set(eos_token_id)
        self._cache: dict[int, list[float]] = {}
        self._complete: set[int] = set()

    def __call__(self, position: int, n: int) -> list[float]:
        if n <= 0 or self._wrong[position] in self._eos_ids:
            return []
        have = self._cache.get(position, [])
        if len(have) >= n or position in self._complete:
            return have[:n]
        ids = torch.tensor(
            [*self._prefix.tolist(), *self._output[:position], self._wrong[position]],
            dtype=torch.long,
            device=self._prefix.device,
        ).view(1, -1)
        model: Any = self._draft
        # Runs lazily, during replay, so it isolates the draft's config itself.
        with torch.no_grad(), neutral_generation_configs(self._draft):
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=plain_generation_config(self._eos, n),
                output_scores=True,
                return_dict_in_generate=True,
            )
        new = out.sequences[0, ids.shape[1] :].tolist()
        confidences = [
            float(torch.softmax(score[0].float(), -1)[token])
            for score, token in zip(out.scores, new, strict=True)
        ]
        self._cache[position] = confidences
        if len(new) < n:  # stopped at EOS
            self._complete.add(position)
        return confidences[:n]


@torch.no_grad()
def greedy_trace(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: EosIds = None,
) -> TracedRun:
    """Run the target greedily and record the draft's agreement along the way.

    Parameters
    ----------
    target, draft : PreTrainedModel
        Models sharing a tokenizer, in eval mode, on the same device.
    prompt_ids : torch.Tensor
        Prompt, shape ``(L,)`` or ``(1, L)``.
    max_new_tokens : int
        Output budget, as passed to ``generate``.
    eos_token_id : int or Sequence[int], optional
        End-of-sequence id(s) for both models; ``None`` takes the target's,
        as ``generate`` does, and an empty sequence means none.

    Returns
    -------
    TracedRun
    """
    eos_token_id = resolve_eos(target, eos_token_id)
    with neutral_generation_configs(target, draft):
        return _greedy_trace(target, draft, prompt_ids, max_new_tokens, eos_token_id)


def _greedy_trace(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: EosIds,
) -> TracedRun:
    device = next(target.parameters()).device
    prompt = prompt_ids.reshape(-1).to(device=device, dtype=torch.long)
    ids = prompt.view(1, -1)
    model: Any = target
    start = time.perf_counter()
    sequences = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        generation_config=plain_generation_config(eos_token_id, max_new_tokens),
    )
    seconds = time.perf_counter() - start
    output = sequences[0, prompt.numel() :].tolist()

    full = torch.cat([prompt, torch.tensor(output[:-1], dtype=torch.long, device=device)])
    logits = draft(input_ids=full.view(1, -1)).logits[0, prompt.numel() - 1 :].float()
    probs = torch.softmax(logits, dim=-1)
    confidence, argmax = probs.max(dim=-1)
    wrong = argmax.tolist()
    matches = [a == y for a, y in zip(wrong, output, strict=True)]
    trace = GreedyTrace(
        matches=matches,
        confidence=confidence.tolist(),
        max_new_tokens=max_new_tokens,
        ended_at_eos=output[-1] in eos_set(eos_token_id),
        after_mismatch=_AfterMismatch(draft, prompt, output, wrong, eos_token_id),
        draft_stops_at_eos=bool(eos_set(eos_token_id)),
    )
    return TracedRun(prompt.numel(), output, seconds, trace)

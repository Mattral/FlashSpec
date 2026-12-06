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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from transformers import GenerationConfig, PreTrainedModel

from flashspec.advisor.replay import GreedyTrace

__all__ = ["EosIds", "TracedRun", "eos_set", "greedy_trace", "plain_generation_config"]

#: One end-of-sequence id, several (chat models often have two), or none.
EosIds = int | Sequence[int] | None


def eos_set(eos_token_id: EosIds) -> frozenset[int]:
    """Return the end-of-sequence ids as a set."""
    if eos_token_id is None:
        return frozenset()
    if isinstance(eos_token_id, int):
        return frozenset({eos_token_id})
    return frozenset(int(t) for t in eos_token_id)


def plain_generation_config(eos_token_id: EosIds, max_new_tokens: int) -> GenerationConfig:
    """Build a neutral greedy config, without penalties or warpers from the checkpoint."""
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
        End-of-sequence id(s) for both models.

    Returns
    -------
    TracedRun
    """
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

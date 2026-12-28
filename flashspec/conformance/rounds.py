"""A test on the number of verification rounds, next to the test on the output.

Every engine verifies drafts in rounds, and each round adds the accepted drafts
plus one token. For a given output length, fewer rounds therefore mean more
accepted drafts. Drafts beyond the last token or beyond EOS cannot change the
number of rounds, so engines that treat them differently still agree on it.

A mistake in the acceptance step can be too small for the chi-square test on the
output and still move the number of rounds clearly. A wrong draft distribution
that is used consistently leaves the output right and also moves it.

The law covers standard verification (accept a draft ``x`` with probability
``min(1, p(x) / q(x))``, otherwise draw from ``max(p - q, 0)``) of one draft
sequence per round from a draft model. It does not cover block verification,
token matching (draw from ``p`` and accept if it equals the draft), n-gram
drafts or draft trees. A draft for the last output position cannot change the
number of rounds, so a mistake that is limited to it stays invisible.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import cast

import torch
from transformers import PreTrainedModel

from flashspec.conformance.reference import SamplingSettings, logits_processors

__all__ = ["DraftCounts", "Drafting", "detectable_rounds", "rounds_law", "rounds_p_value"]


@dataclass(frozen=True)
class DraftCounts:
    """What an engine has counted so far: verification rounds and accepted drafts."""

    rounds: int
    accepted: int


@dataclass(frozen=True)
class Drafting:
    """How an engine drafts, as far as it changes the number of rounds.

    Attributes
    ----------
    model : PreTrainedModel
        The draft model.
    tokens : int
        Draft tokens per round. Rounds near the end may use fewer.
    settings : SamplingSettings
        Settings the draft model samples with. They are often not the target's:
        vLLM gives the draft only the temperature.
    greedy : bool
        The draft model proposes its most likely token.
    first_token_alone : bool
        The engine draws the first new token without drafts and does not count
        that step as a round (vLLM and SGLang; not ``transformers``).
    min_confidence : float
        Drafting stops after a token the draft model gave a lower probability
        (``assistant_confidence_threshold`` in ``transformers``).
    warp_twice : bool
        Temperature, top-k, top-p and min-p act twice on the draft model's scores,
        as in ``transformers`` before 5.28.
    """

    model: PreTrainedModel
    tokens: int
    settings: SamplingSettings
    greedy: bool = False
    first_token_alone: bool = False
    min_confidence: float = 0.0
    warp_twice: bool = False

    def __post_init__(self) -> None:
        if self.tokens < 1:
            raise ValueError(f"tokens must be at least 1, got {self.tokens}")

    def describe(self) -> dict[str, object]:
        """Everything but the model, for a report."""
        return {
            "tokens": self.tokens,
            "settings": self.settings.label(),
            "greedy": self.greedy,
            "first_token_alone": self.first_token_alone,
            "min_confidence": self.min_confidence,
            "warp_twice": self.warp_twice,
        }


def _next_token_laws(
    model: PreTrainedModel,
    prompt: torch.Tensor,
    length: int,
    settings: SamplingSettings,
    warp_twice: bool = False,
) -> torch.Tensor:
    """Return the next-token distribution after every continuation of ``length`` tokens.

    Row ``i`` belongs to the continuation whose tokens are the digits of ``i`` in base
    ``vocab_size``, first token first.
    """
    vocab = int(model.config.vocab_size)
    grid = torch.cartesian_prod(*[torch.arange(vocab)] * length) if length else torch.zeros(1, 0)
    rows = grid.reshape(vocab**length, length).to(torch.long)
    ids = torch.cat([prompt.expand(len(rows), -1), rows], dim=1)
    processors = logits_processors(settings, prompt_len=len(prompt))
    if warp_twice:
        once = replace(
            settings, repetition_penalty=None, presence_penalty=None, frequency_penalty=None
        )
        processors.extend(logits_processors(once))
    device = next(model.parameters()).device
    laws = []
    with torch.no_grad():
        for part in torch.split(ids, 4096):
            part = part.to(device)
            logits = model(input_ids=part, use_cache=False).logits[:, -1, :].to(torch.float32)
            scores = processors(cast(torch.LongTensor, part), logits)
            laws.append(torch.softmax(scores.to(torch.float64), dim=-1).cpu())
    return torch.cat(laws)


def rounds_law(
    target: PreTrainedModel,
    prompt_ids: torch.Tensor,
    new_tokens: int,
    settings: SamplingSettings,
    drafting: Drafting,
    eos_token_id: int | None = None,
) -> list[float]:
    """Return ``P(R = r)`` for ``r = 0 .. new_tokens``, the rounds of one request.

    The cost is one forward pass of both models for every continuation shorter
    than ``new_tokens``, so this is for the kit's small vocabularies only.
    """
    if new_tokens < 1:
        raise ValueError("new_tokens must be at least 1")
    prompt = prompt_ids.reshape(-1).to(torch.long)
    vocab = int(target.config.vocab_size)

    def onward(values: torch.Tensor) -> torch.Tensor:
        """Values of the next length, by last token: nothing is left to do after EOS."""
        table = values.reshape(-1, vocab, new_tokens + 1).clone()
        if eos_token_id is not None:
            table[:, eos_token_id] = done
        return table

    done = torch.zeros(new_tokens + 1, dtype=torch.float64)
    done[0] = 1.0
    # after: law of the rounds still to come, per continuation of the current length.
    after = done.expand(vocab**new_tokens, -1)
    # inside[j]: the same within a round that may still accept j more drafts.
    inside: list[torch.Tensor] = []
    for length in range(new_tokens - 1, -1, -1):
        p = _next_token_laws(target, prompt, length, settings)
        fresh = onward(after)  # the round ends with this token
        if length == 0 and drafting.first_token_alone:
            return cast(list[float], torch.einsum("pt,ptr->pr", p, fresh)[0].tolist())
        q = _next_token_laws(drafting.model, prompt, length, drafting.settings, drafting.warp_twice)
        if drafting.greedy:
            q = torch.nn.functional.one_hot(q.argmax(-1), vocab).to(torch.float64)
        kept = torch.minimum(p, q)
        resampled = (p - q).clamp(min=0)  # already weighted by the chance of a rejection
        ends = [torch.einsum("pt,ptr->pr", p, fresh)]  # no drafts left: the bonus token
        unsure = (q < drafting.min_confidence)[..., None]
        # A draft for the last position is accepted or replaced: one token either way.
        left = min(drafting.tokens, new_tokens - length - 1)
        for j in range(1, left + 1):
            deeper = torch.where(unsure, onward(inside[0]), onward(inside[j - 1]))
            ends.append(
                torch.einsum("pt,ptr->pr", kept, deeper)
                + torch.einsum("pt,ptr->pr", resampled, fresh)
            )
        inside = ends
        after = torch.roll(ends[left], 1, dims=1)  # this round counts
    return cast(list[float], after[0].tolist())


def _moments(law: Sequence[float]) -> tuple[float, float]:
    mean = sum(r * x for r, x in enumerate(law))
    return mean, math.sqrt(max(0.0, sum((r - mean) ** 2 * x for r, x in enumerate(law))))


def rounds_p_value(total: int, law: Sequence[float], n: int) -> float | None:
    """Two-sided p-value of ``total`` rounds over ``n`` independent requests.

    The distribution of the total is computed from the law, without a normal
    approximation. Rounding limits it: values below about 1e-6 are too inexact to
    quote, only small enough to reject. None means that the law has a single value
    and the total agrees with it: nothing was tested.
    """
    mean, sd = _moments(law)
    if sd < 1e-9:
        return None if total == round(n * mean) else 0.0
    size = n * (len(law) - 1) + 1
    if not 0 <= total < size:
        return 0.0
    spectrum = torch.fft.rfft(torch.tensor(law, dtype=torch.float64), n=size)
    pmf = torch.fft.irfft(spectrum**n, n=size).clamp(min=0)
    p = 2 * min(float(pmf[: total + 1].sum()), float(pmf[total:].sum()))
    return 0.0 if p < 1e-12 else min(1.0, p)


def detectable_rounds(law: Sequence[float], n: int, alpha: float, power: float = 0.9) -> float:
    """Shift of the mean rounds per request that is rejected with about this power."""
    normal = NormalDist()
    return (normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)) * _moments(law)[1] / math.sqrt(n)

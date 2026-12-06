"""Exact distribution of a model's next ``k`` tokens by full recomputation.

For every prefix of up to ``k - 1`` new tokens, the target model is run
on the whole sequence (prompt plus prefix) with no KV cache, the sampling
settings are applied exactly as plain sampling applies them, and the
softmax gives the next-token distribution. Multiplying along each path
gives the probability of every continuation. Nothing here touches the
caching, rollback or drafting code that a speculative implementation
uses, which is what makes it a reference for that code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import cast

import torch
from transformers import PreTrainedModel
from transformers.generation.logits_process import (
    LogitsProcessorList,
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

__all__ = ["SamplingSettings", "exact_continuations", "logits_processors"]

Continuation = tuple[int, ...]


@dataclass(frozen=True)
class SamplingSettings:
    """Sampling settings shared by the reference and the engine under test.

    ``None`` leaves a setting off. Values follow ``transformers.generate``.
    """

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None

    def as_generate_kwargs(self) -> dict[str, float | int | None]:
        """Keyword arguments for ``generate`` that request these settings."""
        return asdict(self)

    def label(self) -> str:
        """Short human-readable description, e.g. ``"T=0.7, top_k=5"``."""
        parts = [f"T={self.temperature:g}"]
        for name in ("top_k", "top_p", "min_p", "repetition_penalty"):
            value = getattr(self, name)
            if value is not None:
                parts.append(f"{name}={value:g}")
        return ", ".join(parts)


def logits_processors(settings: SamplingSettings) -> LogitsProcessorList:
    """Build the processors plain sampling applies, in the same order.

    ``transformers`` applies the repetition penalty first, then the
    temperature, top-k, top-p and min-p warpers. A plain-sampling control
    run checks this order against the library on every conformance run.
    """
    processors = LogitsProcessorList()
    if settings.repetition_penalty is not None and settings.repetition_penalty != 1.0:
        processors.append(RepetitionPenaltyLogitsProcessor(settings.repetition_penalty))
    if settings.temperature != 1.0:
        processors.append(TemperatureLogitsWarper(settings.temperature))
    if settings.top_k is not None and settings.top_k > 0:
        processors.append(TopKLogitsWarper(settings.top_k))
    if settings.top_p is not None and settings.top_p < 1.0:
        processors.append(TopPLogitsWarper(settings.top_p))
    if settings.min_p is not None:
        processors.append(MinPLogitsWarper(settings.min_p))
    return processors


@torch.no_grad()
def exact_continuations(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    new_tokens: int,
    settings: SamplingSettings | None = None,
    eos_token_id: int | None = None,
) -> dict[Continuation, float]:
    """Return the exact probability of every continuation of the prompt.

    Parameters
    ----------
    model : PreTrainedModel
        The target model, in eval mode.
    prompt_ids : torch.Tensor
        Prompt token ids, shape ``(1, L)`` or ``(L,)``.
    new_tokens : int
        Maximum number of new tokens ``k``.
    settings : SamplingSettings, optional
        Sampling settings; defaults to plain sampling at temperature 1.
    eos_token_id : int, optional
        A continuation that emits this token ends there, as ``generate``
        stops a batch-1 sequence at EOS.

    Returns
    -------
    dict[tuple[int, ...], float]
        Probability of each continuation with nonzero probability, as
        token-id tuples of length ``k`` (or shorter when ending in EOS).
        The values sum to 1 up to float rounding.
    """
    if new_tokens < 1:
        raise ValueError("new_tokens must be at least 1")
    processors = logits_processors(settings or SamplingSettings())
    prompt = prompt_ids.reshape(-1).to(torch.long)
    device = next(model.parameters()).device
    finished: dict[Continuation, float] = {}
    frontier: dict[Continuation, float] = {(): 1.0}
    for _ in range(new_tokens):
        prefixes = list(frontier)
        batch = torch.stack(
            [torch.cat([prompt, torch.tensor(p, dtype=torch.long)]) for p in prefixes]
        ).to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, -1, :].to(torch.float32)
        scores = processors(cast(torch.LongTensor, batch), logits)
        dist = torch.softmax(scores.to(torch.float64), dim=-1).cpu()
        frontier_next: dict[Continuation, float] = {}
        for row, prefix in enumerate(prefixes):
            base = frontier[prefix]
            for token in torch.nonzero(dist[row] > 0).flatten().tolist():
                leaf = (*prefix, int(token))
                prob = base * float(dist[row, token])
                if eos_token_id is not None and token == eos_token_id:
                    finished[leaf] = prob
                else:
                    frontier_next[leaf] = prob
        frontier = frontier_next
    finished.update(frontier)
    return finished

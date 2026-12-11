"""Sampling support: the warpers ``transformers`` applies, and sampled traces.

With ``do_sample=True``, assisted generation accepts the draft's token ``x``
at an output position with probability ``min(1, p(x) / q(x))``, where ``p``
and ``q`` are the target's and the draft's distributions after the sampling
warpers, and otherwise samples from the residual ``(p - q)+``. Every output
token is then distributed as ``p``, so the output follows the target alone.

That gives an exact way to replay it. Sample the target's output ``y`` with
plain sampling. Given ``y``, position ``t`` is accepted with probability
``a_t = min(1, q_t(y_t) / p_t(y_t))``, independently of the other positions,
and a rejected draft token is distributed as ``(q_t - p_t)+``, independently
of ``y_t``. So one sampled path and a set of Bernoulli draws give traces the
greedy replay reads unchanged, and averaging over draws and paths gives the
expected number of rounds and drafted tokens.

The draft's ``q`` is the distribution ``transformers`` actually uses. In
``transformers`` 5.x the draft model's ``generate`` receives the target's
processor list, which already holds the warpers, and then adds the warpers
from the copied generation config again: the draft samples with every warper
applied twice (temperature ``T`` acts as ``T**2``). A test runs real assisted
sampling and checks both lists, so a change in ``transformers`` fails it.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from transformers import (
    GenerationConfig,
    LogitsProcessorList,
    MinPLogitsWarper,
    PreTrainedModel,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from flashspec.advisor.replay import GreedyTrace
from flashspec.advisor.trace import EosIds, eos_set, neutral_generation_configs

__all__ = [
    "UNSUPPORTED_SAMPLING_FIELDS",
    "check_generation_config",
    "SampledRun",
    "Sampling",
    "sampled_trace",
]

#: Sampling fields of ``GenerationConfig`` this module does not model, with
#: the value at which they have no effect.
UNSUPPORTED_SAMPLING_FIELDS: dict[str, Any] = {
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "top_h": None,
}


@dataclass(frozen=True)
class Sampling:
    """The sampling settings of a run; defaults are those of ``generate``.

    Attributes
    ----------
    temperature : float
        ``temperature``; 1.0 applies no temperature warper.
    top_k : int
        ``top_k``; 0 applies none. ``generate`` uses 50 when it is not set.
    top_p : float
        ``top_p``; 1.0 applies none.
    min_p : float or None
        ``min_p``; ``None`` applies none.
    """

    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0
    min_p: float | None = None

    def __post_init__(self) -> None:
        if not self.temperature > 0:
            raise ValueError("temperature must be positive")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.min_p is not None and not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")

    def generate_kwargs(self) -> dict[str, Any]:
        """Return the ``generate`` arguments for this setting."""
        kwargs: dict[str, Any] = {
            "do_sample": True,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
        }
        if self.min_p is not None:
            kwargs["min_p"] = self.min_p
        return kwargs

    def warpers(self) -> LogitsProcessorList:
        """Return the warpers ``generate`` builds, in its order.

        Mirrors the sampling branch of ``_get_logits_processor`` in
        ``transformers`` 5.x for a single sequence (``min_tokens_to_keep=1``).
        """
        processors: list[Any] = []
        if self.temperature != 1.0:
            processors.append(TemperatureLogitsWarper(self.temperature))
        if self.top_k != 0:
            processors.append(TopKLogitsWarper(top_k=self.top_k, min_tokens_to_keep=1))
        if self.top_p < 1.0:
            processors.append(TopPLogitsWarper(top_p=self.top_p, min_tokens_to_keep=1))
        if self.min_p is not None:
            processors.append(MinPLogitsWarper(min_p=self.min_p, min_tokens_to_keep=1))
        return LogitsProcessorList(processors)

    def draft_warpers(self) -> LogitsProcessorList:
        """Return the warpers the draft model runs in assisted sampling.

        ``transformers`` 5.x applies the target's warpers and then the same
        warpers again (see the module docstring).
        """
        return LogitsProcessorList([*self.warpers(), *self.warpers()])


def check_generation_config(config: GenerationConfig) -> list[str]:
    """Name the sampling fields set in ``config`` that are not modelled."""
    found = []
    for name, neutral in UNSUPPORTED_SAMPLING_FIELDS.items():
        value = getattr(config, name, None)
        if value is not None and value != neutral:
            found.append(f"{name}={value!r}")
    return found


def _probabilities(
    warpers: LogitsProcessorList, ids: torch.Tensor, logits: torch.Tensor
) -> torch.Tensor:
    """Apply ``warpers`` to one position's logits and return probabilities."""
    scores = warpers(cast(torch.LongTensor, ids), logits.float().unsqueeze(0).clone())[0]
    return torch.softmax(scores, dim=-1)


@dataclass
class _Position:
    accept: float  # a_t = min(1, q_t(y_t) / p_t(y_t))
    confidence: float  # q_t(y_t)
    rejected: list[int]  # draws of the draft's token given a rejection, one per draw
    rejected_confidence: list[float]  # q_t of each of them


class _SampledAfterMismatch:
    """Draft proposals after a rejected token, sampled once per draw and cached."""

    def __init__(
        self,
        draft: PreTrainedModel,
        prefix: Sequence[int],
        output: Sequence[int],
        positions: Sequence[_Position],
        draw: int,
        sampling: Sampling,
        eos_token_id: EosIds,
        seed: int,
    ) -> None:
        self._draft = draft
        self._prefix = list(prefix)
        self._output = output
        self._positions = positions
        self._draw = draw
        self._sampling = sampling
        self._eos_ids = eos_set(eos_token_id)
        self._eos = eos_token_id
        self._seed = seed
        self._cache: dict[int, list[float]] = {}
        self._complete: set[int] = set()

    def __call__(self, position: int, n: int) -> list[float]:
        wrong = self._positions[position].rejected[self._draw]
        if n <= 0 or wrong in self._eos_ids:
            return []
        have = self._cache.get(position, [])
        if len(have) >= n or position in self._complete:
            return have[:n]
        device = next(self._draft.parameters()).device
        ids = torch.tensor(
            [*self._prefix, *self._output[:position], wrong], dtype=torch.long, device=device
        ).view(1, -1)
        model: Any = self._draft
        # A fixed seed per (position, draw): the continuation is the same
        # however many tokens a policy asks for.
        with torch.no_grad(), neutral_generation_configs(self._draft), torch.random.fork_rng():
            torch.manual_seed(self._seed + 1_000_003 * self._draw + position)
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                logits_processor=self._sampling.draft_warpers(),
                max_new_tokens=n,
                eos_token_id=self._eos,
                pad_token_id=next(iter(self._eos_ids), 0),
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


@dataclass
class SampledRun:
    """A plain sampled run and the replay traces drawn along it.

    Attributes
    ----------
    prompt_length : int
        Prompt tokens.
    output : list[int]
        The target's new tokens.
    seconds : float
        Wall time of the plain sampled ``generate`` call.
    traces : list[GreedyTrace]
        One replay input per draw; replaying each and averaging gives the
        expected size of every quantity for this output.
    mean_accept : float
        Mean of ``a_t`` over the output positions.
    """

    prompt_length: int
    output: list[int]
    seconds: float
    traces: list[GreedyTrace] = field(default_factory=list)
    mean_accept: float = 0.0


@torch.no_grad()
def sampled_trace(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    sampling: Sampling,
    max_new_tokens: int,
    eos_token_id: EosIds,
    draws: int = 8,
    seed: int = 0,
) -> SampledRun:
    """Sample one output of ``target`` and draw replay traces along it.

    ``prompt_ids`` has shape ``(1, prompt_length)``. The caller isolates the
    generation configs (see :func:`neutral_generation_configs`).
    """
    if draws < 1:
        raise ValueError("draws must be >= 1")
    model: Any = target
    ids = prompt_ids
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        start = time.perf_counter()
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            **sampling.generate_kwargs(),
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            pad_token_id=next(iter(eos_set(eos_token_id)), 0),
            output_scores=True,
            return_dict_in_generate=True,
        )
        seconds = time.perf_counter() - start
    output = out.sequences[0, ids.shape[1] :].tolist()
    full = out.sequences[:, :-1] if len(output) > 0 else ids
    draft_logits = draft(input_ids=full, attention_mask=torch.ones_like(full)).logits[0]
    draft_warpers = sampling.draft_warpers()
    generator = torch.Generator().manual_seed(seed + 7919)
    prompt_length = ids.shape[1]
    positions: list[_Position] = []
    for t, token in enumerate(output):
        p = torch.softmax(out.scores[t][0].float(), dim=-1)
        prefix = out.sequences[:, : prompt_length + t]
        q = _probabilities(draft_warpers, prefix, draft_logits[prompt_length + t - 1])
        p_y, q_y = float(p[token]), float(q[token])
        accept = 1.0 if p_y <= 0 else min(1.0, q_y / p_y)
        residual = (q - p).clamp(min=0)
        if float(residual.sum()) > 0:
            rejected = torch.multinomial(
                residual / residual.sum(), draws, replacement=True, generator=generator
            )
            rejected_ids = rejected.tolist()
        else:  # q == p: every draft token is accepted
            rejected_ids = [token] * draws
        positions.append(
            _Position(
                accept=accept,
                confidence=q_y,
                rejected=rejected_ids,
                rejected_confidence=[float(q[x]) for x in rejected_ids],
            )
        )
    uniforms = torch.rand((draws, len(output)), generator=generator).tolist()
    ended_at_eos = bool(output) and output[-1] in eos_set(eos_token_id)
    has_eos = bool(eos_set(eos_token_id))
    prompt = ids[0].tolist()
    traces = []
    for k in range(draws):
        matches = [uniforms[k][t] < positions[t].accept for t in range(len(output))]
        confidence = [
            positions[t].confidence if matches[t] else positions[t].rejected_confidence[k]
            for t in range(len(output))
        ]
        traces.append(
            GreedyTrace(
                matches=matches,
                confidence=confidence,
                max_new_tokens=max_new_tokens,
                ended_at_eos=ended_at_eos,
                after_mismatch=_SampledAfterMismatch(
                    draft, prompt, output, positions, k, sampling, eos_token_id, seed
                ),
                draft_stops_at_eos=has_eos,
            )
        )
    mean_accept = sum(pos.accept for pos in positions) / max(len(positions), 1)
    return SampledRun(
        prompt_length=prompt_length,
        output=output,
        seconds=seconds,
        traces=traces,
        mean_accept=mean_accept,
    )

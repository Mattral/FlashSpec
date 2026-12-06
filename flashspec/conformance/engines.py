"""Adapters that draw one continuation from an implementation under test.

An adapter is a callable ``(prompt_ids, new_tokens, settings) -> tuple``
returning the generated token ids. Adapters raise :class:`UnsupportedSettingError`
for settings their engine cannot express, so a run records "not
supported" instead of testing something else by accident.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PreTrainedModel

from flashspec.conformance.reference import SamplingSettings
from flashspec.utils.config import DrafterStrategy

__all__ = [
    "Sampler",
    "UnsupportedSettingError",
    "flashspec_engine",
    "transformers_assisted",
    "transformers_plain",
]

Sampler = Callable[[torch.Tensor, int, SamplingSettings], tuple[int, ...]]


class UnsupportedSettingError(ValueError):
    """The engine cannot run with these settings."""


def _new_tokens(output: torch.Tensor, prompt_len: int, eos: int | None) -> tuple[int, ...]:
    tokens = output[0, prompt_len:].tolist()
    if eos is not None and eos in tokens:
        tokens = tokens[: tokens.index(eos) + 1]
    return tuple(int(t) for t in tokens)


@dataclass
class _TransformersSampler:
    target: PreTrainedModel
    draft: PreTrainedModel | None
    options: dict[str, Any] = field(default_factory=dict)

    def __call__(
        self, prompt_ids: torch.Tensor, new_tokens: int, settings: SamplingSettings
    ) -> tuple[int, ...]:
        prompt = prompt_ids.reshape(1, -1)
        eos = self.target.generation_config.eos_token_id
        kwargs: dict[str, Any] = {
            "do_sample": True,
            "max_new_tokens": new_tokens,
            "temperature": settings.temperature,
            "top_k": settings.top_k if settings.top_k is not None else 0,
            "top_p": settings.top_p if settings.top_p is not None else 1.0,
            "min_p": settings.min_p,
            "repetition_penalty": settings.repetition_penalty,
            **self.options,
        }
        if self.draft is not None:
            kwargs["assistant_model"] = self.draft
        # Explicit mask: without it ``generate`` infers one from the pad id,
        # and a prompt token equal to the pad id would be masked as padding.
        mask = torch.ones_like(prompt)
        model: Any = self.target  # generate() is not typed precisely enough for mypy
        with torch.no_grad():
            output = model.generate(prompt, attention_mask=mask, **kwargs)
        return _new_tokens(output, prompt.shape[1], eos)


def transformers_plain(target: PreTrainedModel, **options: Any) -> Sampler:  # noqa: ANN401
    """Plain ``generate(do_sample=True)``: the control that checks the reference."""
    return _TransformersSampler(target, None, dict(options))


def transformers_assisted(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    **options: Any,  # noqa: ANN401
) -> Sampler:
    """``generate(assistant_model=draft, do_sample=True)`` with extra ``generate`` options.

    Useful options: ``num_assistant_tokens``, ``num_assistant_tokens_schedule``,
    ``assistant_confidence_threshold``, ``cache_implementation="static"``,
    ``compile_config``.
    """
    return _TransformersSampler(target, draft, dict(options))


def flashspec_engine(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    gamma: int = 4,
    drafter_strategy: DrafterStrategy = "auto",
) -> Sampler:
    """FlashSpec's :class:`~flashspec.engine.speculative.SpeculativeEngine` with an HF drafter.

    FlashSpec exposes temperature; settings it has no option for, or refuses
    (``top_p < 1`` outside the lossy ``typical`` variant), raise
    :class:`UnsupportedSettingError`.
    """
    from flashspec.engine import HuggingFaceDrafter, TargetModel
    from flashspec.engine.speculative import SpeculativeEngine
    from flashspec.utils.config import BanditConfig, FlashSpecConfig, SamplingConfig

    device = next(target.parameters()).device
    dtype = next(target.parameters()).dtype
    target_model = TargetModel("oracle-target", device, dtype, model=target)
    drafter = HuggingFaceDrafter("oracle-draft", device, dtype, model=draft)
    engines: dict[SamplingSettings, SpeculativeEngine] = {}
    eos = target.generation_config.eos_token_id

    def sample(
        prompt_ids: torch.Tensor, new_tokens: int, settings: SamplingSettings
    ) -> tuple[int, ...]:
        if settings.top_k is not None or settings.min_p is not None:
            raise UnsupportedSettingError("FlashSpec has no top_k or min_p setting")
        if settings.repetition_penalty is not None:
            raise UnsupportedSettingError("FlashSpec has no repetition_penalty setting")
        engine = engines.get(settings)
        if engine is None:
            try:
                sampling = SamplingConfig(
                    gamma=gamma,
                    temperature=settings.temperature,
                    top_p=settings.top_p if settings.top_p is not None else 1.0,
                )
            except ValueError as exc:  # pydantic's ValidationError is a ValueError
                raise UnsupportedSettingError(f"FlashSpec refuses these settings: {exc}") from exc
            extra: dict[str, Any] = {}
            if drafter_strategy == "bandit":
                extra["bandit"] = BanditConfig(n_arms=1)  # one arm per drafter
            config = FlashSpecConfig(
                device=str(device),
                sampling=sampling,
                drafter_strategy=drafter_strategy,
                **extra,
            )
            engine = SpeculativeEngine(config, [drafter], target_model)
            engines[settings] = engine
        result = engine.generate(
            prompt_ids.reshape(1, -1).to(device),
            max_new_tokens=new_tokens,
            eos_token_ids=[eos] if eos is not None else None,
        )
        tokens = result.output_ids[0, : result.n_tokens_generated].tolist()
        return tuple(int(t) for t in tokens)

    return sample

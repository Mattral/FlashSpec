"""Adapters that draw one continuation from an implementation under test.

An adapter is a callable ``(prompt_ids, new_tokens, settings) -> tuple``
returning the generated token ids. Adapters raise :class:`UnsupportedSettingError`
for settings their engine cannot express, so a run records "not
supported" instead of testing something else by accident.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PreTrainedModel

from flashspec.conformance.reference import SamplingSettings
from flashspec.utils.config import DrafterStrategy

__all__ = [
    "ASSISTANT_OPTIONS",
    "Sampler",
    "UnsupportedSettingError",
    "VLLM_SEED_STRIDE",
    "flashspec_engine",
    "transformers_assisted",
    "transformers_plain",
    "vllm_engine",
]

Sampler = Callable[[torch.Tensor, int, SamplingSettings], tuple[int, ...]]


class UnsupportedSettingError(ValueError):
    """The engine cannot run with these settings."""


def _new_tokens(output: torch.Tensor, prompt_len: int, eos: int | None) -> tuple[int, ...]:
    tokens = output[0, prompt_len:].tolist()
    if eos is not None and eos in tokens:
        tokens = tokens[: tokens.index(eos) + 1]
    return tuple(int(t) for t in tokens)


#: Draft-length settings ``transformers`` reads from the assistant's config.
ASSISTANT_OPTIONS = (
    "num_assistant_tokens",
    "num_assistant_tokens_schedule",
    "assistant_confidence_threshold",
)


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
        assistant = {k: kwargs.pop(k) for k in ASSISTANT_OPTIONS if k in kwargs}
        if assistant and self.draft is None:
            raise ValueError(f"{sorted(assistant)} need an assistant model")
        # Explicit mask: without it ``generate`` infers one from the pad id,
        # and a prompt token equal to the pad id would be masked as padding.
        mask = torch.ones_like(prompt)
        model: Any = self.target  # generate() is not typed precisely enough for mypy
        if self.draft is None:
            with torch.no_grad():
                output = model.generate(prompt, attention_mask=mask, **kwargs)
            return _new_tokens(output, prompt.shape[1], eos)
        # transformers reads the draft-length settings from the assistant's own
        # generation_config and ignores them as generate() arguments. A fresh
        # copy per call also undoes the "heuristic" schedule's write-back.
        saved = self.draft.generation_config
        configured = copy.deepcopy(saved)
        configured.update(**assistant)  # type: ignore[no-untyped-call]
        self.draft.generation_config = configured
        try:
            with torch.no_grad():
                output = model.generate(
                    prompt, attention_mask=mask, assistant_model=self.draft, **kwargs
                )
        finally:
            self.draft.generation_config = saved
        return _new_tokens(output, prompt.shape[1], eos)


def transformers_plain(target: PreTrainedModel, **options: Any) -> Sampler:  # noqa: ANN401
    """Plain ``generate(do_sample=True)``: the control that checks the reference."""
    return _TransformersSampler(target, None, dict(options))


def transformers_assisted(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    **options: Any,  # noqa: ANN401
) -> Sampler:
    """``generate(assistant_model=draft, do_sample=True)`` with extra options.

    ``num_assistant_tokens``, ``num_assistant_tokens_schedule`` and
    ``assistant_confidence_threshold`` are set on the draft's
    ``generation_config`` for each call, which is where ``transformers``
    reads them (as ``generate`` arguments they are ignored, up to at least
    5.26). Other options, such as ``cache_implementation="static"`` or
    ``compile_config``, go to ``generate``.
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


#: Width of each case's block of vLLM request seeds. A case run with seed ``s``
#: uses request seeds ``s * VLLM_SEED_STRIDE + i`` for ``i < n``, so cases with
#: distinct seeds never share a request seed as long as ``n < VLLM_SEED_STRIDE``.
VLLM_SEED_STRIDE = 1 << 24


@dataclass
class _VllmSampler:
    llm: Any
    seeded: bool = True
    eos_token_id: int | None = None
    _calls: int = 0

    def _params(self, settings: SamplingSettings, new_tokens: int, seed: int | None) -> Any:  # noqa: ANN401
        from vllm import SamplingParams

        if settings.temperature <= 0:
            raise UnsupportedSettingError(
                "temperature 0 is greedy decoding: compare it token by token, not with chi-square"
            )
        # vLLM raises temperatures below 1e-2 to 1e-2 (with a warning) and
        # rejects ones above 2, so neither samples what the reference describes.
        if settings.temperature < 1e-2 or settings.temperature > 2:
            raise UnsupportedSettingError(
                f"vLLM does not sample at temperature {settings.temperature:g} as given"
            )
        # vLLM applies min_p before top_p; the reference (transformers) applies
        # top_p first. Together they give different distributions by design.
        if settings.min_p is not None and settings.top_p is not None:
            raise UnsupportedSettingError(
                "vLLM applies min_p before top_p, the reference applies top_p first"
            )
        return SamplingParams(
            n=1,
            temperature=settings.temperature,
            top_k=settings.top_k if settings.top_k is not None else 0,
            top_p=settings.top_p if settings.top_p is not None else 1.0,
            min_p=settings.min_p if settings.min_p is not None else 0.0,
            repetition_penalty=(
                settings.repetition_penalty if settings.repetition_penalty is not None else 1.0
            ),
            max_tokens=new_tokens,
            seed=seed,
            stop_token_ids=[self.eos_token_id] if self.eos_token_id is not None else None,
            detokenize=False,
        )

    def sample_many(
        self,
        prompt_ids: torch.Tensor,
        new_tokens: int,
        settings: SamplingSettings,
        n: int,
        seed: int,
    ) -> list[tuple[int, ...]]:
        """Draw ``n`` continuations in one ``generate`` call.

        Seeded mode gives request ``i`` the seed ``seed * VLLM_SEED_STRIDE + i``.
        vLLM derives every random draw by hashing the request seed and the
        position (block verification also mixes in the draft step), so
        distinct seeds give independent draws within a case regardless of
        batching.
        Unseeded mode leaves ``seed=None``, the default user path, where vLLM
        draws each request's seed from numpy, reseeded with the engine's
        ``seed`` at start-up: engines built with the same seed give the same
        draws, so give each engine its own seed.
        """
        from vllm.inputs import TokensPrompt

        if not 0 < n < VLLM_SEED_STRIDE:
            raise ValueError(f"n must be in (0, {VLLM_SEED_STRIDE}), got {n}")
        if self.seeded and seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")
        seeds = [seed * VLLM_SEED_STRIDE + i if self.seeded else None for i in range(n)]
        if self.seeded and len(set(seeds)) != n:  # independence is asserted, not assumed
            raise AssertionError("request seeds are not distinct")
        params = [self._params(settings, new_tokens, s) for s in seeds]
        prompt = TokensPrompt(prompt_token_ids=[int(t) for t in prompt_ids.reshape(-1).tolist()])
        outputs = self.llm.generate([prompt] * n, params, use_tqdm=False)
        samples = [tuple(int(t) for t in out.outputs[0].token_ids) for out in outputs]
        for sample in samples:  # a setup error must not be scored as an engine failure
            ends = self.eos_token_id is not None and sample[-1:] == (self.eos_token_id,)
            if len(sample) != new_tokens and not (ends and len(sample) < new_tokens):
                raise RuntimeError(
                    f"vLLM returned {len(sample)} tokens {sample}, expected {new_tokens} "
                    f"or fewer ending in EOS {self.eos_token_id}: check max_tokens and EOS setup"
                )
        return samples

    def __call__(
        self, prompt_ids: torch.Tensor, new_tokens: int, settings: SamplingSettings
    ) -> tuple[int, ...]:
        # One seed block per call, so repeated single calls on this sampler never
        # repeat a seed. A new sampler starts again at block 1: for distinct seeds
        # across cases, reuse one sampler or let run_case use sample_many.
        self._calls += 1
        return self.sample_many(prompt_ids, new_tokens, settings, 1, self._calls)[0]


def vllm_engine(
    llm: Any,  # noqa: ANN401
    *,
    seeded: bool = True,
    eos_token_id: int | None = None,
) -> Sampler:
    """Sample from a ready ``vllm.LLM``, plain or with a ``speculative_config``.

    The caller builds the ``LLM`` (model paths, ``speculative_config``,
    ``skip_tokenizer_init=True`` for token-id prompts), so this adapter only
    maps the kit's settings to ``SamplingParams``. vLLM is imported lazily and
    is not a dependency of FlashSpec. ``run_case`` uses :meth:`sample_many` to
    draw a whole case in one call.

    Parameters
    ----------
    llm : vllm.LLM
        The engine under test.
    seeded : bool
        Give each request its own seed (reproducible). ``False`` leaves seeds
        unset, which is how most users call vLLM; on GPU it also keeps vLLM's
        default fused sampler, which seeded requests turn off.
    eos_token_id : int or None
        The oracle's EOS token, passed as ``stop_token_ids`` so vLLM ends a
        continuation where the reference does (with ``skip_tokenizer_init``
        vLLM has no tokenizer EOS of its own). Outputs that are neither
        ``new_tokens`` long nor end in this token raise ``RuntimeError``.

    Settings vLLM cannot sample as the reference defines them are reported as
    unsupported: temperature 0 (greedy), temperatures below 1e-2 or above 2,
    and ``min_p`` together with ``top_p`` (applied in the opposite order).
    """
    return _VllmSampler(llm, seeded, eos_token_id)

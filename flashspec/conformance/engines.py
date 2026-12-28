"""Adapters that draw one continuation from an implementation under test.

An adapter is a callable ``(prompt_ids, new_tokens, settings) -> tuple``
returning the generated token ids. Adapters raise :class:`UnsupportedSettingError`
for settings their engine cannot express, so a run records "not
supported" instead of testing something else by accident.

An adapter may have a method ``draft_counts()`` that returns the engine's running
totals as :class:`~flashspec.conformance.rounds.DraftCounts`, or None if the engine
does not report them.
"""

from __future__ import annotations

import copy
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import transformers
from packaging.version import Version
from transformers import PreTrainedModel, StoppingCriteria, StoppingCriteriaList

from flashspec.conformance.reference import SamplingSettings
from flashspec.conformance.rounds import DraftCounts

if TYPE_CHECKING:
    from flashspec.utils.config import DrafterStrategy

__all__ = [
    "ASSISTANT_OPTIONS",
    "Sampler",
    "UnsupportedSettingError",
    "VLLM_SEED_STRIDE",
    "flashspec_engine",
    "sglang_engine",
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


#: Before this version, assisted generation also asks the stopping criteria about the
#: drafts of each round, before it verifies them.
_ASKS_ONCE_PER_ROUND = Version("5.18.dev0")


class _RoundCounter(StoppingCriteria):
    """Never stops; counts how often the target's ``generate`` asks it."""

    calls = 0

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        self.calls += 1
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


@dataclass
class _TransformersSampler:
    target: PreTrainedModel
    draft: PreTrainedModel | None
    options: dict[str, Any] = field(default_factory=dict)
    _rounds: int = 0
    _accepted: int = 0

    def draft_counts(self) -> DraftCounts:
        """Return the totals so far; every round adds its accepted drafts and one token."""
        return DraftCounts(self._rounds, self._accepted)

    def _count(self, tokens: tuple[int, ...], counter: _RoundCounter) -> tuple[int, ...]:
        drafts = self.draft is not None or self.options.get("prompt_lookup_num_tokens")
        twice = drafts and Version(transformers.__version__) < _ASKS_ONCE_PER_ROUND
        rounds = counter.calls // 2 if twice else counter.calls
        self._rounds += rounds
        self._accepted += len(tokens) - rounds
        return tokens

    def __call__(
        self, prompt_ids: torch.Tensor, new_tokens: int, settings: SamplingSettings
    ) -> tuple[int, ...]:
        if settings.output_penalties:
            raise UnsupportedSettingError(
                "transformers has no presence_penalty or frequency_penalty setting"
            )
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
        counter = _RoundCounter()
        kwargs["stopping_criteria"] = StoppingCriteriaList(
            [*(kwargs.get("stopping_criteria") or ()), counter]
        )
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
            return self._count(_new_tokens(output, prompt.shape[1], eos), counter)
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
        return self._count(_new_tokens(output, prompt.shape[1], eos), counter)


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
        if settings.output_penalties:
            raise UnsupportedSettingError(
                "FlashSpec has no presence_penalty or frequency_penalty setting"
            )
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


#: Width of each case's block of request seeds (vLLM and SGLang). A case run with seed
#: ``s`` uses request seeds ``s * VLLM_SEED_STRIDE + i`` for ``i < n``, so cases with
#: distinct seeds never share a request seed as long as ``n < VLLM_SEED_STRIDE``. vLLM mixes
#: draft step ``t`` in as ``seed ^ (t << 32)``, so with 3 draft tokens case seeds that differ
#: by 256, 512 or 768 can share draft-step seeds: keep the seeds of one suite closer together.
VLLM_SEED_STRIDE = 1 << 24


def _request_seeds(seed: int, n: int, seeded: bool) -> list[int | None]:
    """Return ``n`` distinct request seeds from the case's block, or ``n`` times None."""
    if not 0 < n < VLLM_SEED_STRIDE:
        raise ValueError(f"n must be in (0, {VLLM_SEED_STRIDE}), got {n}")
    if not seeded:
        return [None] * n
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    seeds: list[int | None] = [seed * VLLM_SEED_STRIDE + i for i in range(n)]
    if len(set(seeds)) != n:  # independence is asserted, not assumed
        raise AssertionError("request seeds are not distinct")
    return seeds


def _check_lengths(
    engine: str, samples: list[tuple[int, ...]], new_tokens: int, eos: int | None
) -> None:
    """Raise if a sample is neither full-length nor ends in EOS: a setup error, not a result."""
    for sample in samples:
        ends = eos is not None and sample[-1:] == (eos,)
        if len(sample) != new_tokens and not (ends and len(sample) < new_tokens):
            raise RuntimeError(
                f"{engine} returned {len(sample)} tokens {sample}, expected {new_tokens} "
                f"or fewer ending in EOS {eos}: check max_tokens and EOS setup"
            )


@dataclass
class _VllmSampler:
    llm: Any
    seeded: bool = True
    eos_token_id: int | None = None
    requests_per_call: int | None = None
    _calls: int = 0

    def draft_counts(self) -> DraftCounts | None:
        """Read vLLM's own counters; None if the ``LLM`` was built without statistics.

        Without a ``speculative_config`` vLLM has no such counters, so the totals are 0.

        ``LLM`` turns them off by default: pass ``disable_log_stats=False``. The counters
        belong to the process, so nothing else may send requests during a case.
        """
        try:
            metrics = self.llm.get_metrics()
        except AssertionError:  # vLLM's answer when statistics are off
            return None
        totals = {m.name: 0 for m in metrics}
        for metric in metrics:
            totals[metric.name] += int(getattr(metric, "value", 0))
        return DraftCounts(
            totals.get("vllm:spec_decode_num_drafts", 0),
            totals.get("vllm:spec_decode_num_accepted_tokens", 0),
        )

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
            presence_penalty=settings.presence_penalty or 0.0,
            frequency_penalty=settings.frequency_penalty or 0.0,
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
        """Draw ``n`` continuations, in one ``generate`` call unless ``requests_per_call`` is set.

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
        seeds = _request_seeds(seed, n, self.seeded)
        return self._draw(prompt_ids, [self._params(settings, new_tokens, s) for s in seeds])

    def _draw(
        self,
        prompt_ids: torch.Tensor,
        params: list[Any],
    ) -> list[tuple[int, ...]]:
        """Send one request per entry of ``params`` and return their tokens in that order."""
        from vllm.inputs import TokensPrompt

        prompt = TokensPrompt(prompt_token_ids=[int(t) for t in prompt_ids.reshape(-1).tolist()])
        size = self.requests_per_call or len(params)
        outputs: list[Any] = []
        for start in range(0, len(params), size):
            group = params[start : start + size]
            outputs += self.llm.generate([prompt] * len(group), group, use_tqdm=False)
        samples = [tuple(int(t) for t in out.outputs[0].token_ids) for out in outputs]
        _check_lengths("vLLM", samples, params[0].max_tokens, self.eos_token_id)
        return samples

    def __call__(
        self, prompt_ids: torch.Tensor, new_tokens: int, settings: SamplingSettings
    ) -> tuple[int, ...]:
        # Call k takes request seed k of block 1, so repeated single calls on this sampler
        # never repeat a seed. One block per call would not do: vLLM derives the seed of draft
        # step t as seed ^ (t << 32), which maps block b to block b ^ 256. A new sampler starts
        # again at the first seed: for distinct seeds across cases, reuse one sampler or let
        # run_case use sample_many. sample_many with seed 1 uses the same block, so do not
        # pool its samples with single calls.
        self._calls += 1
        seed = VLLM_SEED_STRIDE + self._calls if self.seeded else None
        return self._draw(prompt_ids, [self._params(settings, new_tokens, seed)])[0]


def vllm_engine(
    llm: Any,  # noqa: ANN401
    *,
    seeded: bool = True,
    eos_token_id: int | None = None,
    requests_per_call: int | None = None,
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
    requests_per_call : int or None
        Send at most this many requests per ``generate`` call and wait for them before the
        next call, which bounds vLLM's batch size. The request seeds stay the same. ``None``
        sends a whole case in one call.

    Settings vLLM cannot sample as the reference defines them are reported as
    unsupported: temperature 0 (greedy), temperatures below 1e-2 or above 2,
    and ``min_p`` together with ``top_p`` (applied in the opposite order).
    """
    if requests_per_call is not None and requests_per_call < 1:
        raise ValueError(f"requests_per_call must be at least 1, got {requests_per_call}")
    return _VllmSampler(llm, seeded, eos_token_id, requests_per_call)


#: How long :func:`sglang_engine` waits for SGLang to become idle before a cache flush.
_SGLANG_FLUSH_TIMEOUT_S = 30.0


@dataclass
class _SglangSampler:
    engine: Any
    seeded: bool = True
    eos_token_id: int | None = None
    flush_every: int | None = None
    _calls: int = 0
    _counts: DraftCounts = DraftCounts(0, 0)

    def draft_counts(self) -> DraftCounts:
        """Return the sum of the counts that came with the outputs.

        SGLang leaves them out where it verified no draft, so that adds nothing.
        """
        return self._counts

    def _count(self, meta: dict[str, Any]) -> None:
        if "spec_verify_ct" not in meta:  # no speculation, or no round before EOS
            return
        self._counts = DraftCounts(
            self._counts.rounds + int(meta["spec_verify_ct"]),
            self._counts.accepted + int(meta.get("spec_num_correct_drafts", 0)),
        )

    def _params(
        self, settings: SamplingSettings, new_tokens: int, seed: int | None
    ) -> dict[str, Any]:
        if settings.temperature <= 0:
            raise UnsupportedSettingError(
                "temperature 0 is greedy decoding: compare it token by token, not with chi-square"
            )
        if settings.temperature < 1e-6:  # SGLang decodes greedily below this
            raise UnsupportedSettingError(
                f"SGLang does not sample at temperature {settings.temperature:g} as given"
            )
        # The reference (transformers) also penalises prompt tokens, so the two define
        # different distributions.
        if settings.repetition_penalty not in (None, 1.0):
            raise UnsupportedSettingError(
                "SGLang's repetition_penalty counts generated tokens only, the reference "
                "counts the prompt too"
            )
        if settings.output_penalties:
            raise UnsupportedSettingError(
                "sglang_engine does not map presence_penalty or frequency_penalty yet"
            )
        # SGLang takes the top-p nucleus of the full distribution; the reference takes it
        # after top-k has renormalised.
        if settings.top_k is not None and settings.top_p not in (None, 1.0):
            raise UnsupportedSettingError(
                "SGLang applies top_p to the distribution before top_k, the reference after it"
            )
        args = getattr(self.engine, "server_args", None)
        if settings.min_p and getattr(args, "speculative_algorithm", None):
            raise UnsupportedSettingError("SGLang refuses min_p with speculative decoding")
        return {
            "n": 1,
            "temperature": settings.temperature,
            "top_k": settings.top_k if settings.top_k is not None else -1,
            "top_p": settings.top_p if settings.top_p is not None else 1.0,
            "min_p": settings.min_p if settings.min_p is not None else 0.0,
            "max_new_tokens": new_tokens,
            "sampling_seed": seed,
            "stop_token_ids": [self.eos_token_id] if self.eos_token_id is not None else None,
            # Without an EOS the reference never stops; the model's config may name one.
            "ignore_eos": self.eos_token_id is None,
            "no_stop_trim": True,  # keep the EOS in the output, as the reference does
        }

    def _flush(self) -> None:
        """Empty SGLang's caches, waiting for the previous requests to be torn down."""
        deadline = time.monotonic() + _SGLANG_FLUSH_TIMEOUT_S
        while True:
            if self.engine.flush_cache().success:
                return
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"SGLang's flush_cache kept failing for {_SGLANG_FLUSH_TIMEOUT_S:g} s"
                )
            time.sleep(0.005)

    def sample_many(
        self,
        prompt_ids: torch.Tensor,
        new_tokens: int,
        settings: SamplingSettings,
        n: int,
        seed: int,
    ) -> list[tuple[int, ...]]:
        """Draw ``n`` continuations.

        Without ``flush_every`` they are one ``generate`` call. With it, the engine's
        caches are flushed before every group of ``flush_every`` requests.
        Seeded mode gives request ``i`` the seed ``seed * VLLM_SEED_STRIDE + i``.
        """
        seeds = _request_seeds(seed, n, self.seeded)
        params = [self._params(settings, new_tokens, s) for s in seeds]
        prompt = [int(t) for t in prompt_ids.reshape(-1).tolist()]
        size = self.flush_every if self.flush_every is not None else n
        samples: list[tuple[int, ...]] = []
        for start in range(0, n, size):
            if self.flush_every is not None:
                self._flush()
            group = params[start : start + size]
            outputs = self.engine.generate(input_ids=[prompt] * len(group), sampling_params=group)
            samples += [tuple(int(t) for t in out["output_ids"]) for out in outputs]
            for out in outputs:
                self._count(out.get("meta_info") or {})
        _check_lengths("SGLang", samples, new_tokens, self.eos_token_id)
        return samples

    def __call__(
        self, prompt_ids: torch.Tensor, new_tokens: int, settings: SamplingSettings
    ) -> tuple[int, ...]:
        self._calls += 1  # one seed block per call
        return self.sample_many(prompt_ids, new_tokens, settings, 1, self._calls)[0]


def sglang_engine(
    engine: Any,  # noqa: ANN401
    *,
    seeded: bool = True,
    eos_token_id: int | None = None,
    flush_every: int | None = None,
) -> Sampler:
    """Sample from a ready ``sglang.Engine``, with or without speculative decoding.

    The caller builds the ``Engine`` (model path, ``speculative_algorithm``,
    ``skip_tokenizer_init=True`` for token-id prompts); this adapter maps the kit's
    settings to SGLang's sampling parameters. SGLang is not a dependency of FlashSpec.

    Parameters
    ----------
    engine : sglang.Engine
        The engine under test.
    seeded : bool
        Give each request its own ``sampling_seed`` (reproducible). ``False`` leaves
        seeds unset, as most users call SGLang. The two use different random number
        code, and seeded requests use the PyTorch sampler for top-k, top-p and min-p.
    eos_token_id : int or None
        The oracle's EOS token. ``None`` generates ``new_tokens`` tokens every time.
    flush_every : int or None
        Flush the engine's caches before every group of this many requests. N-gram
        speculation (``speculative_algorithm="NGRAM"``) drafts from a store that all
        requests share, so without flushes nearly every sample is drawn with a full
        store. Small groups test a store that is nearly empty.

    Settings SGLang does not sample as the reference defines them are reported as
    unsupported: temperature 0 (greedy) or below 1e-6, ``min_p`` on a speculative engine
    (SGLang refuses it), ``repetition_penalty`` (SGLang
    counts generated tokens only), and ``top_k`` together with ``top_p`` (applied in
    another order).
    """
    if flush_every is not None and flush_every < 1:
        raise ValueError(f"flush_every must be positive, got {flush_every}")
    algorithm = getattr(getattr(engine, "server_args", None), "speculative_algorithm", None)
    if flush_every is None and str(algorithm).upper().endswith("NGRAM"):
        warnings.warn(
            "n-gram drafts come from a store that all requests share: without flush_every "
            "nearly every sample is drawn with a full store, and errors with an emptier one "
            "go unnoticed",
            stacklevel=2,
        )
    return _SglangSampler(engine, seeded, eos_token_id, flush_every)

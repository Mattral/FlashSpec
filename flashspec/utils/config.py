"""Pydantic v2 configuration models for FlashSpec.

All runtime settings flow through these models.  No magic numbers live
anywhere else in the codebase — every constant is either defined here or
in the module that owns it.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

__all__ = [
    "DrafterStrategy",
    "BanditConfig",
    "SamplingConfig",
    "MetricsConfig",
    "FlashSpecConfig",
]


#: ``FlashSpecConfig.drafter_strategy`` values: ``"auto"`` plus the names in
#: :data:`flashspec.engine.arms.DRAFTER_STRATEGIES`.
DrafterStrategy = Literal["auto", "bandit", "composite-g4", "composite-g6-f2"]


class BanditConfig(BaseModel):
    """Configuration for the online bandit draft selector.

    Parameters
    ----------
    strategy : {"ucb1", "thompson", "oracle"}
        Which bandit algorithm to use.
    window_size : int
        Number of recent rounds to include in windowed statistics.
        Set to 0 to disable windowing (use all history).
    n_arms : int
        Number of draft-model arms available to the bandit.
    ucb_exploration_constant : float
        Exploration constant for UCB1 (the factor multiplying √(2 log t / n_k)).
        Default 1.0 matches the theoretical UCB1 derivation.
    thompson_prior_alpha : float
        Initial α of the Beta prior for Thompson sampling.
    thompson_prior_beta : float
        Initial β of the Beta prior for Thompson sampling.

    Raises
    ------
    ValueError
        If ``n_arms`` < 1 or ``window_size`` < 0.
    """

    strategy: Literal["ucb1", "thompson", "oracle"] = "ucb1"
    window_size: int = Field(default=500, ge=0)
    n_arms: int = Field(default=2, ge=1)
    ucb_exploration_constant: float = Field(default=1.0, gt=0.0)
    thompson_prior_alpha: float = Field(default=1.0, gt=0.0)
    thompson_prior_beta: float = Field(default=1.0, gt=0.0)

    model_config = {"frozen": True}


class SamplingConfig(BaseModel):
    """Configuration for speculative sampling.

    Parameters
    ----------
    gamma : int
        Speculation length — number of draft tokens proposed per step.
    temperature : float
        Sampling temperature applied to target logits before log-softmax.
        Use 1.0 for unscaled probabilities. ``0`` means greedy decoding and
        selects ``variant="greedy"``.
    top_p : float
        Only for ``variant="typical"``, where it is the typical-acceptance
        threshold (``typical_p``). Leave it at 1.0 otherwise: the lossless
        variants do not apply nucleus filtering, so a value below 1 raises
        instead of being silently ignored. (Up to 0.3.2 it was documented as
        a nucleus threshold but ignored by ``"rejection"``.)
    seed : int or None
        Random seed for reproducibility.  ``None`` means non-deterministic.
    variant : {"rejection", "typical", "greedy"}
        Sampling algorithm variant. ``"rejection"`` (Algorithm 1) and
        ``"greedy"`` are lossless. ``"greedy"`` accepts draft tokens up to
        the first one that differs from the target's argmax, so the output
        equals the target's own greedy decode. It requires
        ``temperature == 0`` and is chosen automatically for it.
        ``"typical"`` (Medusa-style typical acceptance) is **lossy**: its
        output distribution differs from the target's, and the engine logs
        a warning when it is selected. It also runs on the generic loop,
        not the batch-1 fast path.

    Raises
    ------
    ValueError
        If ``gamma`` < 1, ``temperature`` < 0, ``top_p`` not in (0, 1],
        ``top_p < 1`` with a variant other than ``"typical"``, or
        ``temperature == 0`` and ``variant`` disagree.
    """

    gamma: int = Field(default=4, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None
    variant: Literal["rejection", "typical", "greedy"] = "rejection"

    model_config = {"frozen": True}

    @model_validator(mode="before")
    @classmethod
    def _greedy_at_zero_temperature(cls, data: Any) -> Any:  # noqa: ANN401
        """Pick ``variant="greedy"`` for ``temperature == 0`` unless one was given."""
        if isinstance(data, dict) and data.get("temperature") == 0 and "variant" not in data:
            return {**data, "variant": "greedy"}
        return data

    @model_validator(mode="after")
    def _greedy_iff_zero_temperature(self) -> SamplingConfig:
        """Greedy decoding and ``temperature == 0`` go together."""
        if (self.variant == "greedy") != (self.temperature == 0.0):
            raise ValueError(
                f"variant='greedy' requires temperature=0 and temperature=0 requires "
                f"variant='greedy'; got variant={self.variant!r}, "
                f"temperature={self.temperature}."
            )
        return self

    @model_validator(mode="after")
    def _top_p_only_for_typical(self) -> SamplingConfig:
        """Refuse a nucleus threshold the lossless variants would not apply."""
        if self.top_p < 1.0 and self.variant != "typical":
            raise ValueError(
                f"top_p={self.top_p} has no effect with variant={self.variant!r}: the lossless "
                "variants sample from the full target distribution and do not apply nucleus "
                "filtering. Leave top_p at 1.0, or use variant='typical' (lossy), where top_p "
                "is the typical-acceptance threshold."
            )
        return self

    @property
    def greedy(self) -> bool:
        """True for ``variant="greedy"``."""
        return self.variant == "greedy"


class MetricsConfig(BaseModel):
    """Configuration for metrics collection.

    Parameters
    ----------
    track_acceptance : bool
        Whether to track per-step token acceptance rates.
    track_throughput : bool
        Whether to track tokens/s and MFU.
    track_latency : bool
        Whether to track p50/p95/p99 step latency.
    latency_window : int
        Rolling window size for latency percentile computation.
    profile_steps : bool
        Record a per-step draft/verify/sample/bookkeeping breakdown
        (:class:`flashspec.metrics.step_profile.StepProfiler`). Off by
        default; the benchmark harness turns it on.
    """

    track_acceptance: bool = True
    track_throughput: bool = True
    track_latency: bool = True
    latency_window: int = Field(default=1000, ge=10)
    profile_steps: bool = False

    model_config = {"frozen": True}


class FlashSpecConfig(BaseModel):
    """Top-level FlashSpec runtime configuration.

    Parameters
    ----------
    drafter_name : str
        Registry key of the draft model to use (e.g. ``"llama3-1b"``).
    target_name : str
        HuggingFace model identifier (or local path) for the target model.
    device : str
        PyTorch device string, e.g. ``"cuda:0"`` or ``"cpu"``.
    dtype : {"float32", "bfloat16", "float16"}
        Compute dtype for model forward passes.
    max_new_tokens : int
        Maximum tokens to generate per call.
    compile : bool or "auto"
        Batch-1 fast path on a static KV cache with CUDA-graph capture
        (``torch.compile(mode="reduce-overhead")``) of the fixed-shape
        drafter decode and target verify calls. ``"auto"`` (the default)
        turns it on when the device is CUDA, Triton is installed and
        transformers is 5.4 or later, and off otherwise. ``True`` forces
        it on any CUDA device; on other devices it is a no-op that logs a
        warning. ``False`` keeps the
        eager dynamic-cache path. The engine logs one line with the
        decision and the reason (see
        :func:`flashspec.utils.device.resolve_compile`).
    compile_max_cache_len : int
        Initial static cache capacity in tokens. A longer call grows it
        once (and recaptures the graphs).
    compile_fixed_shapes : bool
        With the compiled path on, pad every compiled call at the end to a
        few fixed widths: the target's verify to ``gamma_max + 1`` and a
        drafter's calls to ``(1, 2, 4, 8, 16, 32)``. Padded positions are
        cropped from the cache right after the forward and are never
        accepted. Variable gammas, short lookup proposals and catch-ups then
        replay a few CUDA graphs instead of recording one per length.
        ``False`` keeps the unpadded shapes of 0.2.0.
    drafter_strategy : {"auto", "bandit", "composite-g4", "composite-g6-f2"}
        Which arms the engine builds when it is not given ``arms``.
        ``"bandit"`` (the 0.2.0 behaviour) is one arm per drafter at
        ``sampling.gamma``, chosen online by the selector; with one drafter
        that is a fixed drafter. The multi-arm bandit is experimental: it
        lost to the best fixed arm in the Phase 6 run. A composite strategy
        is one fixed arm: prompt lookup when the context has a match, else
        the model drafter. ``"composite-g4"`` looks up and drafts 4 tokens;
        ``"composite-g6-f2"`` looks up 6 and drafts 2. Both ignore
        ``sampling.gamma``, need batch 1 and ``variant`` ``"rejection"`` or
        ``"greedy"`` (another call raises), use one bandit arm (an omitted
        ``bandit`` gets ``n_arms=1``; any other ``n_arms`` is an error),
        and get an :class:`flashspec.engine.ngram.NgramDrafter` added when
        none is among the drafters.
        ``"auto"`` (the default) picks like ``compile="auto"``:
        ``"composite-g6-f2"``, the winner of the pre-registered T4
        comparison (bundle ``fdd3be9``), when the engine is given one model
        drafter (and at most one lookup drafter); ``"bandit"`` otherwise.
        A call that composite-g6-f2 cannot run (batch > 1, or
        ``variant="typical"``) uses the model drafter at ``sampling.gamma``.
        The engine logs one line with the choice and the reason (see
        :attr:`flashspec.engine.SpeculativeEngine.drafter_strategy`).
        ``drafter_strategy="bandit"`` restores the 0.2.0 behaviour.
    eos_token_ids : tuple[int, ...]
        Token ids that end a sequence. Generation of a row stops right
        after it emits one of them; the stop token is kept. Empty (the
        default) always generates ``max_new_tokens``.
    bandit : BanditConfig
        Bandit algorithm settings.
    sampling : SamplingConfig
        Speculative sampling settings.
    metrics : MetricsConfig
        Metrics collection settings.

    Raises
    ------
    ValueError
        If ``max_new_tokens`` < 1 or ``device`` is an invalid string.
    """

    drafter_name: str = "llama3-1b"
    target_name: str = "meta-llama/Llama-3-8B-Instruct"
    device: str = "cuda:0"
    dtype: Literal["float32", "bfloat16", "float16"] = "bfloat16"
    max_new_tokens: int = Field(default=512, ge=1)
    eos_token_ids: tuple[int, ...] = ()
    drafter_strategy: DrafterStrategy = "auto"
    compile: bool | Literal["auto"] = "auto"
    compile_max_cache_len: int = Field(default=1024, ge=16)
    compile_fixed_shapes: bool = True
    bandit: BanditConfig = Field(default_factory=BanditConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    model_config = {"frozen": True}

    @model_validator(mode="before")
    @classmethod
    def _one_arm_for_composite(cls, data: Any) -> Any:  # noqa: ANN401
        """Default ``bandit.n_arms`` to 1 for a composite strategy (one arm)."""
        if (
            isinstance(data, dict)
            and str(data.get("drafter_strategy", "bandit")).startswith("composite")
            and "bandit" not in data
        ):
            return {**data, "bandit": BanditConfig(n_arms=1)}
        return data

    @model_validator(mode="after")
    def _composite_is_one_arm(self) -> FlashSpecConfig:
        """Reject a composite strategy with ``bandit.n_arms != 1``."""
        explicit = self.drafter_strategy not in ("auto", "bandit")
        if explicit and self.bandit.n_arms != 1:
            raise ValueError(
                f"drafter_strategy={self.drafter_strategy!r} is one fixed arm; "
                f"bandit.n_arms must be 1, got {self.bandit.n_arms}."
            )
        return self

    @model_validator(mode="after")
    def _validate_device_format(self) -> FlashSpecConfig:
        """Validate that device string is non-empty and plausibly formatted."""
        if not self.device.strip():
            raise ValueError(f"'device' must be a non-empty string, got: {self.device!r}")
        return self

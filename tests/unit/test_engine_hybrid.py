"""The engine on hybrid-attention models, and the draft distribution it is told about.

Without recorded past states, linear-attention layers (Qwen3.5) cannot roll
back, and sliding-window layers (Gemma 3, Mistral) cannot once their window
is reached. The engine's dynamic cache then falls back to cache-free
forwards; its static cache, which sets layer lengths itself, is not used for
such models. Either way the tokens must equal the cache-free engine's.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
import torch
from transformers import MistralConfig, MistralForCausalLM, PreTrainedModel

from flashspec.bandit.ucb import UCB1Selector
from flashspec.engine.hf_drafter import HuggingFaceDrafter
from flashspec.engine.speculative import SpeculativeEngine
from flashspec.engine.verifier import TargetModel
from flashspec.utils.config import BanditConfig, FlashSpecConfig, SamplingConfig
from tests.unit.test_advisor import _hybrid
from tests.unit.test_cache_parity import _llama


@pytest.fixture(autouse=True)
def _quiet_single_arm_warning() -> Iterator[None]:
    logger = logging.getLogger("flashspec.engine.speculative")
    previous = logger.level
    logger.setLevel(logging.ERROR)
    yield
    logger.setLevel(previous)


def _mistral(seed: int) -> PreTrainedModel:
    """Build a Mistral model whose sliding window (4096) a short run never reaches."""
    torch.manual_seed(seed)
    config = MistralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4096,
    )
    return MistralForCausalLM(config).eval()


def _models(kind: str) -> tuple[PreTrainedModel, PreTrainedModel]:
    if kind == "mistral":
        return _mistral(1), _mistral(0)
    return _hybrid(1, kind), _hybrid(0, kind)


def _engine(kind: str, temperature: float, cache: str, variant: str = "") -> SpeculativeEngine:
    draft_model, target_model = _models(kind)
    drafter = HuggingFaceDrafter("draft", device="cpu", temperature=temperature, model=draft_model)
    target = TargetModel("target", torch.device("cpu"), torch.float32, model=target_model)
    typical = {"variant": "typical", "top_p": 0.9} if variant == "typical" else {}
    if cache == "none":
        drafter._kv.disable()
        target._kv.disable()
    elif cache == "static":
        for owner in (drafter, target):
            owner.use_static_cache(64, compile_forward=False)
    config = FlashSpecConfig(
        drafter_strategy="bandit",
        device="cpu",
        dtype="float32",
        max_new_tokens=24,
        bandit=BanditConfig(n_arms=1, strategy="ucb1", window_size=0),
        sampling=SamplingConfig(gamma=4, temperature=temperature, **typical),
    )
    return SpeculativeEngine(
        config,
        [drafter],  # type: ignore[list-item]
        target,
        UCB1Selector(n_arms=1, window_size=0),
    )


def _generate(kind: str, temperature: float, cache: str, variant: str = "") -> torch.Tensor:
    engine = _engine(kind, temperature, cache, variant)
    torch.manual_seed(0)
    prompt = torch.randint(1, 64, (1, 8))
    torch.manual_seed(1)
    return engine.generate(prompt).output_ids


@pytest.mark.parametrize("cache", ["dynamic", "static"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("kind", ["linear", "sliding"])
def test_engine_on_hybrid_attention_matches_the_cache_free_engine(
    kind: str, temperature: float, cache: str
) -> None:
    """Same seed, same tokens as the engine without a cache: no crash, no silent error."""
    assert torch.equal(_generate(kind, temperature, cache), _generate(kind, temperature, "none"))


@pytest.mark.parametrize("cache", ["dynamic", "static"])
@pytest.mark.parametrize("kind", ["linear", "sliding"])
def test_typical_variant_on_hybrid_attention_matches_the_cache_free_engine(
    kind: str, cache: str
) -> None:
    """The generic loop starts the caches without reserving them first."""
    assert torch.equal(
        _generate(kind, 1.0, cache, "typical"), _generate(kind, 1.0, "none", "typical")
    )


def test_sliding_window_below_its_length_keeps_the_cache() -> None:
    """A window the run never reaches rolls back exactly: the cache stays in use."""
    engine = _engine("mistral", 0.0, "dynamic")
    torch.manual_seed(0)
    prompt = torch.randint(1, 64, (1, 8))
    cached = engine.generate(prompt).output_ids
    assert engine._target._kv.enabled
    assert all(drafter._kv.enabled for drafter in engine._drafters)
    assert torch.equal(cached, _generate("mistral", 0.0, "none"))


def test_temperature_zero_drafter_reports_the_distribution_it_draws_from() -> None:
    """Rejection sampling needs the log-probs the draft tokens were drawn from.

    At temperature 0 the drafter proposes the argmax, so that distribution is
    one-hot on each proposed token.
    """
    drafter = HuggingFaceDrafter("draft", device="cpu", temperature=0.0, model=_llama(2, 0))
    torch.manual_seed(0)
    prompt = torch.randint(0, 64, (2, 6))
    ids, logprobs = drafter.generate_draft(prompt, 4)
    probs = logprobs.exp()
    assert torch.equal(probs.argmax(dim=-1), ids)
    assert torch.equal(probs.max(dim=-1).values, torch.ones_like(ids, dtype=probs.dtype))

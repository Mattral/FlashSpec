"""Target and drafter of different families and shapes, in both roles.

The other engine tests pair Llama models of one width and one head count.
Here a Llama with its own width, depth and head count is paired with other
families: sliding windows, learned positions, mixture of experts, and a
state-space model that has no cache the engine can roll back.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import transformers

from flashspec.engine.hf_drafter import HuggingFaceDrafter
from flashspec.engine.speculative import SpeculativeEngine
from flashspec.engine.verifier import TargetModel
from flashspec.utils.config import FlashSpecConfig, SamplingConfig

_CPU = torch.device("cpu")
_NEW = 32
_COMMON: dict[str, Any] = {
    "vocab_size": 96,
    "pad_token_id": 0,
    "bos_token_id": None,
    "eos_token_id": None,
    "tie_word_embeddings": False,
    "initializer_range": 0.2,
}
_SHAPE: dict[str, Any] = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
}
_WINDOW = {**_SHAPE, "sliding_window": 16}
_FAMILIES: dict[str, tuple[str, dict[str, Any]]] = {
    "qwen2": ("Qwen2Config", _SHAPE),
    "qwen3": ("Qwen3Config", {**_SHAPE, "head_dim": 16}),
    "mistral": ("MistralConfig", _WINDOW),
    "gemma2": ("Gemma2Config", {**_WINDOW, "head_dim": 16}),
    "gemma3": ("Gemma3TextConfig", {**_WINDOW, "head_dim": 16}),
    "phi3": ("Phi3Config", _SHAPE),
    "gpt2": ("GPT2Config", {"n_embd": 64, "n_layer": 3, "n_head": 4, "n_positions": 128}),
    "mixtral": ("MixtralConfig", {**_SHAPE, "num_local_experts": 4}),
    "mamba": ("MambaConfig", {"hidden_size": 64, "num_hidden_layers": 2, "state_size": 8}),
}


def _model(config_name: str, shape: dict[str, Any], seed: int) -> Any:  # noqa: ANN401
    torch.manual_seed(seed)
    config = getattr(transformers, config_name)(**{**_COMMON, **shape})
    return transformers.AutoModelForCausalLM.from_config(config).float().eval()


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("role", ["target", "drafter"])
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_greedy_matches_the_target_alone(family: str, role: str, static: bool) -> None:
    """Greedy output is the target's own, whatever either model is built like."""
    other = _model(*_FAMILIES[family], seed=0)
    llama = _model(
        "LlamaConfig",
        {
            "hidden_size": 24,
            "intermediate_size": 40,
            "num_hidden_layers": 1,
            "num_attention_heads": 3,
            "num_key_value_heads": 1,
        },
        seed=1,
    )
    target_model, draft_model = (other, llama) if role == "target" else (llama, other)
    prompt = torch.randint(1, 96, (1, 20), generator=torch.Generator().manual_seed(3))
    ids = prompt
    with torch.no_grad():
        for _ in range(_NEW):
            logits = target_model(ids, use_cache=False).logits[:, -1]
            ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], 1)
    expected = ids[:, prompt.shape[1] :]
    # A target that repeats itself would make the comparison easy.
    assert len(set(expected[0].tolist())) >= 5

    target = TargetModel("target", _CPU, torch.float32, model=target_model)
    drafter = HuggingFaceDrafter("drafter", _CPU, torch.float32, model=draft_model)
    if static:
        target.use_static_cache(96, compile_forward=False)
        drafter.use_static_cache(96, compile_forward=False)
    config = FlashSpecConfig(device="cpu", sampling=SamplingConfig(temperature=0.0))
    engine = SpeculativeEngine(config, [drafter], target)
    for _ in range(2):  # the second call reuses the caches
        assert torch.equal(engine.generate(prompt, max_new_tokens=_NEW).output_ids, expected)

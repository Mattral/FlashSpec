"""Tiny oracle models whose exact output distribution can be computed.

An oracle pair is two real ``LlamaForCausalLM`` models with a small
vocabulary: a target and a draft. They use the full architecture (RoPE,
grouped-query attention, the KV cache, static caches and ``torch.compile``
all work as for any Llama), so a speculative decoding implementation runs
its normal code paths on them. Because the vocabulary is small, the exact
distribution of the target's next few tokens can be enumerated by full
forward passes (see :mod:`flashspec.conformance.reference`).

The draft is a noisy copy of the target. ``draft_noise`` sets how far it
drifts, which sets the acceptance rate: small noise accepts most drafted
tokens, large noise exercises the rejection and residual paths.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM

__all__ = ["OracleSpec", "build_oracle_pair", "save_oracle_pair"]


@dataclass(frozen=True)
class OracleSpec:
    """Shape and randomness of an oracle pair.

    Attributes
    ----------
    vocab_size : int
        Number of tokens. The reference enumerates ``vocab_size ** k`` leaves
        for ``k`` new tokens, so keep it small.
    hidden_size, intermediate_size, num_layers, num_heads, num_kv_heads : int
        Llama dimensions. ``num_kv_heads < num_heads`` exercises GQA.
    max_positions : int
        ``max_position_embeddings``; also the largest static cache length.
    logit_scale : float
        Multiplier on the output projection. Larger values give more peaked
        next-token distributions.
    draft_noise : float
        Relative Gaussian noise added to every draft weight.
    seed : int
        Seed for the target weights; the draft noise uses ``seed + 1``.
    eos_token_id : int or None
        Token that ends generation, or ``None`` for fixed-length runs.
    """

    vocab_size: int = 16
    hidden_size: int = 32
    intermediate_size: int = 64
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    max_positions: int = 128
    logit_scale: float = 20.0
    draft_noise: float = 0.5
    seed: int = 0
    eos_token_id: int | None = None


def _config(spec: OracleSpec) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=spec.vocab_size,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_hidden_layers=spec.num_layers,
        num_attention_heads=spec.num_heads,
        num_key_value_heads=spec.num_kv_heads,
        max_position_embeddings=spec.max_positions,
        bos_token_id=0,
        eos_token_id=spec.eos_token_id,
        pad_token_id=None,
        tie_word_embeddings=False,
    )


def _generation_config(spec: OracleSpec) -> GenerationConfig:
    # Explicit, so library defaults that change between releases cannot
    # alter what "plain sampling" means for these models. No pad token: a
    # pad id equal to a prompt token (such as BOS) makes ``generate`` mask
    # that token as padding when no attention mask is given.
    return GenerationConfig(  # type: ignore[no-untyped-call]
        bos_token_id=0,
        pad_token_id=None,
        eos_token_id=spec.eos_token_id,
    )


def build_oracle_pair(spec: OracleSpec | None = None) -> tuple[LlamaForCausalLM, LlamaForCausalLM]:
    """Build a deterministic (target, draft) pair in float32 on the CPU.

    Parameters
    ----------
    spec : OracleSpec, optional
        Shape and randomness; defaults to ``OracleSpec()``.

    Returns
    -------
    tuple[LlamaForCausalLM, LlamaForCausalLM]
        The target and the draft, in eval mode. The same ``spec`` gives
        bit-identical weights at any thread count, given the same torch and
        transformers versions and the same CPU dispatch level (torch's
        float32 normal sampling differs between AVX2, AVX-512 and the
        generic path; ``ATEN_CPU_CAPABILITY`` selects one).
    """
    spec = spec or OracleSpec()
    torch.manual_seed(spec.seed)
    target = LlamaForCausalLM(_config(spec))
    target.train(False)
    with torch.no_grad():
        target.lm_head.weight.mul_(spec.logit_scale)
    target.generation_config = _generation_config(spec)

    draft = copy.deepcopy(target)
    generator = torch.Generator().manual_seed(spec.seed + 1)
    with torch.no_grad():
        for param in draft.parameters():
            # math.fsum is exactly rounded: torch's mean depends on the thread count.
            values = param.detach().abs().flatten().tolist()
            scale = (math.fsum(values) / len(values)) or 1.0
            noise = torch.randn(param.shape, generator=generator, dtype=param.dtype)
            param.add_(noise * scale * spec.draft_noise)
    draft.generation_config = _generation_config(spec)
    return target, draft


def save_oracle_pair(spec: OracleSpec, directory: Path) -> Path:
    """Save an oracle pair so other engines can load it.

    Writes ``target/`` and ``draft/`` with ``save_pretrained``, a word-level
    tokenizer whose tokens are ``t0`` .. ``t{V-1}`` in each, and
    ``oracle.json`` with the spec.

    Parameters
    ----------
    spec : OracleSpec
        The pair to build and save.
    directory : Path
        Output directory; created if missing.

    Returns
    -------
    Path
        ``directory``.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    directory.mkdir(parents=True, exist_ok=True)
    target, draft = build_oracle_pair(spec)
    vocab = {f"t{i}": i for i in range(spec.vocab_size)}
    raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=raw,
        bos_token="t0",
        unk_token="t0",
        eos_token=f"t{spec.eos_token_id}" if spec.eos_token_id is not None else None,
    )
    for name, model in (("target", target), ("draft", draft)):
        model.save_pretrained(directory / name)
        tokenizer.save_pretrained(directory / name)
    (directory / "oracle.json").write_text(json.dumps(asdict(spec), indent=2) + "\n")
    return directory

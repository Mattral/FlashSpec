"""Target and drafter with one tokenizer but embedding tables of different sizes.

Qwen2.5-7B has 152,064 rows and Qwen2.5-0.5B has 151,936; the extra rows are
padding that the tokenizer never uses. The drafter's distribution is then cut
or padded to the target's width, which keeps it a distribution the drafter
really samples from, so Algorithm 1 stays exact.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from flashspec.bandit.ucb import UCB1Selector
from flashspec.engine.drafter import reported_vocab_size
from flashspec.engine.hf_drafter import HuggingFaceDrafter
from flashspec.engine.speculative import SpeculativeEngine
from flashspec.engine.verifier import TargetModel
from flashspec.sampling.rejection import rejection_step
from flashspec.utils.config import FlashSpecConfig, SamplingConfig

_CPU = torch.device("cpu")
# (target rows, drafter rows): the drafter narrower, then wider.
_SIZES = [(8, 5), (5, 8)]


def _llama(vocab: int, seed: int) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=None,
        initializer_range=0.5,
    )
    return LlamaForCausalLM(config).eval()


def _engine(
    sizes: tuple[int, int],
    *,
    static: bool = False,
    gamma: int = 2,
    strategy: str = "bandit",
    **sampling: object,
) -> tuple[SpeculativeEngine, LlamaForCausalLM]:
    target_model, draft_model = _llama(sizes[0], 0), _llama(sizes[1], 1)
    target = TargetModel("target", _CPU, torch.float32, model=target_model)
    drafter = HuggingFaceDrafter("drafter", _CPU, torch.float32, model=draft_model)
    if static:
        target.use_static_cache(64, compile_forward=False)
        drafter.use_static_cache(64, compile_forward=False)
    config = FlashSpecConfig(
        device="cpu",
        drafter_strategy=strategy,
        bandit={"n_arms": 1},
        sampling=SamplingConfig(gamma=gamma, **sampling),
    )
    return SpeculativeEngine(config, [drafter], target), target_model


@pytest.mark.parametrize("sizes", _SIZES)
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("strategy", ["auto", "bandit"])
@pytest.mark.parametrize("batch", [1, 2])
def test_greedy_is_the_targets_own_argmax(
    sizes: tuple[int, int], strategy: str, static: bool, batch: int
) -> None:
    """Greedy output equals the target decoding alone, on both caches and batched."""
    engine, target_model = _engine(sizes, static=static, strategy=strategy, temperature=0.0)
    # The prompt ends with the target's highest id, which a narrower drafter
    # has no embedding for.
    prompt = torch.tensor([[1, 2, 3, sizes[0] - 1]] * batch)
    out = engine.generate(prompt, max_new_tokens=24).output_ids
    assert torch.equal(out, _greedy(target_model, prompt, 24))


@pytest.mark.parametrize("sizes", _SIZES)
@pytest.mark.parametrize(
    ("batch", "n", "gamma"),
    [pytest.param(1, 2_000, 1, id="batch-1"), pytest.param(6_000, 6_000, 2, id="batched")],
)
def test_samples_follow_the_target(sizes: tuple[int, int], batch: int, n: int, gamma: int) -> None:
    """Chi-squared against the enumerated target, up to and including the bonus token."""
    vocab, length = sizes[0], gamma + 1
    engine, target_model = _engine(sizes, gamma=gamma, temperature=1.0)
    prompt = torch.tensor([[1, 2, vocab - 1]])
    paths = torch.cartesian_prod(*[torch.arange(vocab)] * length)
    with torch.no_grad():
        logits = target_model(torch.cat([prompt.expand(len(paths), -1), paths], 1)).logits
    steps = logits[:, 2 : 2 + length].double().log_softmax(-1)
    exact = steps.gather(-1, paths.unsqueeze(-1)).squeeze(-1).sum(-1).exp()
    assert abs(float(exact.sum()) - 1.0) < 1e-5

    torch.manual_seed(7)
    rows = [
        engine.generate(prompt.expand(batch, -1), max_new_tokens=length).output_ids
        for _ in range(n // batch)
    ]
    out = torch.cat(rows)
    assert int(out.min()) >= 0 and int(out.max()) < vocab
    weights = vocab ** torch.arange(length - 1, -1, -1)
    counts = torch.bincount((out * weights).sum(-1), minlength=len(paths)).double()
    expected = exact * n
    keep = expected >= 5
    chi2 = float(((counts - expected)[keep] ** 2 / expected[keep]).sum())
    rest = float(expected[~keep].sum())
    if rest > 0:
        chi2 += (float(counts[~keep].sum()) - rest) ** 2 / rest
    df = int(keep.sum()) - (0 if rest > 0 else 1)
    # Wilson-Hilferty upper 1e-4 point.
    limit = df * (1 - 2 / (9 * df) + 3.719 * (2 / (9 * df)) ** 0.5) ** 3
    assert chi2 < limit, (chi2, df, limit)


def _greedy(model: LlamaForCausalLM, prompt: torch.Tensor, n: int) -> torch.Tensor:
    ids = prompt
    with torch.no_grad():
        for _ in range(n):
            ids = torch.cat([ids, model(ids).logits[:, -1].argmax(-1, keepdim=True)], 1)
    return ids[:, prompt.shape[1] :]


@pytest.mark.parametrize("cached", [True, False])
def test_drafter_scores_match_what_it_sampled(cached: bool) -> None:
    """``generate_draft`` and ``compute_logprobs`` agree at every width, cached or not."""
    drafter = HuggingFaceDrafter("drafter", _CPU, torch.float32, model=_llama(6, 1))
    if not cached:
        drafter._kv.disable()
    context = torch.tensor([[1, 2, 3]])
    for size in (8, 5, 6, None):
        drafter.match_vocab(size)
        ids, logprobs = drafter.generate_draft(context, 3)
        assert logprobs.shape == (1, 3, size or 6)
        assert int(ids.max()) < min(size or 6, 6)
        assert torch.allclose(logprobs.exp().sum(-1), torch.ones(1, 3), atol=1e-5)
        assert torch.allclose(drafter.compute_logprobs(context, ids), logprobs, atol=1e-5)
    drafter.match_vocab(8)
    # Ids the drafter has no row for can be scored: probability zero.
    scores = drafter.compute_logprobs(context, torch.tensor([[7, 6, 1]]))
    assert scores.shape == (1, 3, 8)
    assert torch.isneginf(scores[..., 6:]).all()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_two_drafters_shared_between_engines(
    temperature: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Engines with targets of 8, 5 and 6 rows take turns with the same two drafters."""
    monkeypatch.setenv("FLASHSPEC_DEBUG_CACHE", "1")
    drafters = [
        HuggingFaceDrafter(f"d{rows}", _CPU, torch.float32, model=_llama(rows, rows))
        for rows in (5, 7)
    ]
    config = FlashSpecConfig(
        device="cpu",
        drafter_strategy="bandit",
        bandit={"n_arms": 2},
        sampling=SamplingConfig(gamma=2, temperature=temperature),
    )
    targets = [_llama(rows, 0) for rows in (8, 5, 6)]
    engines = [
        SpeculativeEngine(
            config,
            list(drafters),
            TargetModel("t", _CPU, torch.float32, model=model),
            UCB1Selector(n_arms=2),
        )
        for model in targets
    ]
    prompt = torch.tensor([[1, 2, 3, 4]])
    for _ in range(3):
        for engine, model in zip(engines, targets, strict=True):
            out = engine.generate(prompt, max_new_tokens=16).output_ids
            if temperature == 0.0:
                assert torch.equal(out, _greedy(model, prompt, 16))
            assert int(out.max()) < model.lm_head.out_features


class _Bare(torch.nn.Module):
    """A module that returns ``.logits`` and reports no vocabulary size."""

    def __init__(self, model: LlamaForCausalLM) -> None:
        super().__init__()
        self.inner = model

    def forward(self, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
        return SimpleNamespace(logits=self.inner(input_ids).logits)


def test_models_that_report_no_size_still_run() -> None:
    """Equal widths need no reported size, also right after a target of another size."""
    prompt = torch.tensor([[1, 2, 3, 4]])
    drafter = HuggingFaceDrafter("d", _CPU, torch.float32, model=_Bare(_llama(6, 1)))
    config = FlashSpecConfig(
        device="cpu",
        drafter_strategy="bandit",
        bandit={"n_arms": 1},
        sampling=SamplingConfig(gamma=2, temperature=1.0),
    )
    for model in (_llama(6, 0), _llama(5, 0), _Bare(_llama(6, 0))):
        target = TargetModel("t", _CPU, torch.float32, model=model)
        out = SpeculativeEngine(config, [drafter], target).generate(prompt, max_new_tokens=12)
        assert out.n_tokens_generated == 12


def test_size_is_read_from_a_multimodal_config() -> None:
    """Gemma 3 keeps ``vocab_size`` only in its text config."""
    text = SimpleNamespace(vocab_size=40)
    model = SimpleNamespace(config=SimpleNamespace(get_text_config=lambda: text))
    assert reported_vocab_size(model) == 40
    assert reported_vocab_size(SimpleNamespace(vocab_size=7)) == 7
    assert reported_vocab_size(object()) is None


class _TooWide:
    """A custom drafter that proposes id 7, whatever the target has."""

    def generate_draft(self, input_ids: torch.Tensor, gamma: int) -> tuple[torch.Tensor, ...]:
        logprobs = torch.full((input_ids.shape[0], gamma, 8), float("-inf"))
        logprobs[..., 7] = 0.0
        return torch.full((input_ids.shape[0], gamma), 7), logprobs


@pytest.mark.parametrize("batch", [1, 2])
def test_a_drafter_of_the_wrong_width_is_refused(batch: int) -> None:
    """The error names both widths and comes before the target sees the ids."""
    config = FlashSpecConfig(
        device="cpu",
        drafter_strategy="bandit",
        bandit={"n_arms": 1},
        sampling=SamplingConfig(gamma=2, temperature=1.0),
    )
    target = TargetModel("t", _CPU, torch.float32, model=_llama(5, 0))
    engine = SpeculativeEngine(config, [_TooWide()], target)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="over 8 ids, but the target has 5"):
        engine.generate(torch.ones(batch, 3, dtype=torch.long), max_new_tokens=4)
    with pytest.raises(ValueError, match="cover 5 ids and target_logprobs 8"):
        rejection_step(
            torch.zeros(1, 2, dtype=torch.long), torch.zeros(1, 2, 5), torch.zeros(1, 3, 8)
        )

"""Tests for flashspec.advisor: replay, exactness against transformers, costs, CLI.

The central check: for greedy decoding, replaying the recorded trace must
predict exactly how many target and draft forwards ``transformers``
assisted generation runs, for every draft-length policy. No timing is
involved there, so the test is deterministic.
"""

from __future__ import annotations

import copy
import importlib
import json
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from flashspec.advisor import (
    Costs,
    GreedyTrace,
    Iteration,
    Policy,
    advise,
    assisted_generate,
    greedy_trace,
    predict_seconds,
    replay,
)
from flashspec.advisor.__main__ import main, read_prompts
from flashspec.advisor.advise import _break_even
from flashspec.advisor.costs import measure_costs
from flashspec.advisor.trace import library_defaults

Pair = tuple[LlamaForCausalLM, LlamaForCausalLM]


def _trace(matches: list[int], max_new: int | None = None, **kwargs: object) -> GreedyTrace:
    return GreedyTrace(
        matches=[bool(m) for m in matches],
        confidence=kwargs.pop("confidence", [0.9] * len(matches)),  # type: ignore[arg-type]
        max_new_tokens=max_new or len(matches),
        **kwargs,  # type: ignore[arg-type]
    )


def test_full_agreement_drafts_the_full_length() -> None:
    """Every proposal is accepted; the last round is capped by max_new_tokens."""
    rounds = replay(_trace([1] * 12), Policy(4))
    assert [(r.drafted, r.accepted, r.emitted) for r in rounds] == [
        (4, 4, 5),
        (4, 4, 5),
        (1, 1, 2),
    ]


def test_no_agreement_emits_one_token_per_round() -> None:
    """With a wrong draft every round emits only the target's own token."""
    rounds = replay(_trace([0] * 5), Policy(3))
    assert [r.emitted for r in rounds] == [1] * 5
    assert [r.drafted for r in rounds] == [3, 3, 2, 1, 0]


def test_emitted_tokens_always_add_up() -> None:
    """Over random traces and policies, rounds cover the output exactly once."""
    rng = random.Random(0)
    for _ in range(300):
        n = rng.randint(1, 40)
        matches = [rng.random() < 0.7 for _ in range(n)]
        conf = [rng.random() for _ in range(n)]
        trace = GreedyTrace(
            matches,
            conf,
            max_new_tokens=n + rng.randint(0, 3),
            ended_at_eos=rng.random() < 0.5,
            after_mismatch=lambda u, k: [0.9] * k,
        )
        policy = Policy(
            rng.randint(1, 12),
            rng.choice(["constant", "heuristic"]),
            rng.choice([None, 0.3, 0.6]),
        )
        rounds = replay(trace, policy)
        assert sum(r.emitted for r in rounds) == n
        assert all(r.accepted <= r.drafted for r in rounds)


def test_confidence_threshold_stops_the_draft() -> None:
    """The draft stops after its first token below the threshold, inclusive."""
    trace = _trace([1, 1, 1, 1, 1, 1], max_new=10, confidence=[0.9, 0.2, 0.9, 0.9, 0.9, 0.9])
    first = replay(trace, Policy(5, confidence_threshold=0.4))[0]
    assert (first.drafted, first.accepted) == (2, 2)


def test_threshold_after_a_mismatch_uses_the_free_run() -> None:
    """Past a wrong token the draft's own confidences decide the length."""
    trace = _trace(
        [1, 0, 1, 1, 1, 1],
        max_new=10,
        after_mismatch=lambda u, k: [0.9, 0.1, 0.9][:k],
    )
    first = replay(trace, Policy(6, confidence_threshold=0.4))[0]
    assert (first.drafted, first.accepted) == (4, 1)


def test_threshold_needs_after_mismatch() -> None:
    """Without the draft's free run a threshold cannot be replayed."""
    with pytest.raises(ValueError, match="after_mismatch"):
        replay(_trace([0, 1, 1], max_new=10), Policy(4, confidence_threshold=0.4))


def test_heuristic_schedule_grows_and_shrinks() -> None:
    """+2 after a fully accepted draft, -1 otherwise."""
    rounds = replay(_trace([1] * 6 + [0] + [1] * 30, max_new=60), Policy(2, "heuristic"))
    assert [r.drafted for r in rounds[:4]] == [2, 4, 3, 5]


def test_eos_matched_by_the_draft_ends_its_proposals() -> None:
    """When the output ends at EOS and the draft agrees, the draft stops there too."""
    rounds = replay(_trace([1, 1, 1], max_new=20, ended_at_eos=True), Policy(8))
    assert [(r.drafted, r.emitted) for r in rounds] == [(3, 3)]


def _pair(seed: int, noise: float, eos: int | None) -> Pair:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=0,
        eos_token_id=eos,
        pad_token_id=None,
    )
    target = LlamaForCausalLM(config)
    target.lm_head.weight.data *= 8
    draft = copy.deepcopy(target)
    generator = torch.Generator().manual_seed(seed + 1)
    for p in draft.parameters():
        p.data += noise * p.data.std() * torch.randn(p.shape, generator=generator)
    target.train(False)
    draft.train(False)
    return target, draft


POLICIES = [
    Policy(1),
    Policy(4),
    Policy(20),
    Policy(3, "heuristic"),
    Policy(20, confidence_threshold=0.4),
    Policy(6, confidence_threshold=0.7),
]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("eos", [None, 5])
def test_replay_counts_the_forwards_transformers_runs(seed: int, eos: int | None) -> None:
    """Predicted target and draft forwards equal the counted ones, for every policy."""
    target, draft = _pair(seed, noise=(0.05, 0.2, 0.5)[seed], eos=eos)
    counts = {"target": 0, "draft": 0}

    def counter(name: str) -> object:
        def hook(*_: object) -> None:
            counts[name] += 1

        return hook

    target.register_forward_hook(counter("target"))  # type: ignore[arg-type]
    draft.register_forward_hook(counter("draft"))  # type: ignore[arg-type]
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(seed))
    run = greedy_trace(target, draft, prompt, 30, eos)
    for policy in POLICIES:
        counts.update(target=0, draft=0)
        out = assisted_generate(target, draft, prompt, 30, policy, eos)
        observed = dict(counts)
        assert out[0, prompt.numel() :].tolist() == run.output
        rounds = replay(run.trace, policy)
        assert observed == {
            "target": len(rounds),
            "draft": sum(r.drafted for r in rounds),
        }, policy.label()


@pytest.mark.parametrize("max_new", [1, 2, 3])
def test_replay_is_exact_for_tiny_budgets(max_new: int) -> None:
    """The draft-length cap near the end of the budget, including no draft at all."""
    target, draft = _pair(1, 0.1, 5)
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(9))
    run = greedy_trace(target, draft, prompt, max_new, 5)
    for policy in POLICIES:
        assert _counted(target, draft, prompt, max_new, policy, 5) == _replayed(run, policy)


def test_checkpoint_penalties_do_not_leak_into_the_trace() -> None:
    """A checkpoint's repetition penalty is turned off for every advisor call, and reported."""
    from flashspec.advisor.trace import checkpoint_overrides

    target, draft = _pair(0, 0.2, 5)
    for model in (target, draft):
        model.generation_config.repetition_penalty = 1.5
        model.generation_config.no_repeat_ngram_size = 2
    saved = (target.generation_config, draft.generation_config)
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(0))
    run = greedy_trace(target, draft, prompt, 30, 5)
    for policy in POLICIES:
        assert _counted(target, draft, prompt, 30, policy, 5) == _replayed(run, policy)
    assert (target.generation_config, draft.generation_config) == saved
    assert checkpoint_overrides(target) == {"repetition_penalty": 1.5, "no_repeat_ngram_size": 2}


def test_eos_defaults_to_the_target_s_like_generate() -> None:
    """Leaving eos_token_id out means the model's EOS, in the trace as in generate."""
    target, draft = _pair(2, 0.5, 5)
    prompt = torch.randint(1, 64, (7,), generator=torch.Generator().manual_seed(2))
    run = greedy_trace(target, draft, prompt, 30)
    assert run.trace.draft_stops_at_eos
    for policy in POLICIES:
        assert _counted(target, draft, prompt, 30, policy, None) == _replayed(run, policy)


def _counted(
    target: LlamaForCausalLM,
    draft: LlamaForCausalLM,
    prompt: torch.Tensor,
    max_new: int,
    policy: Policy,
    eos: int | None,
) -> dict[str, int]:
    counts = {"target": 0, "draft": 0}
    hooks = [
        model.register_forward_hook(
            lambda *_, name=name: counts.__setitem__(name, counts[name] + 1)
        )  # type: ignore[misc]
        for name, model in (("target", target), ("draft", draft))
    ]
    try:
        assisted_generate(target, draft, prompt, max_new, policy, eos)
    finally:
        for hook in hooks:
            hook.remove()
    return counts


def _replayed(run: object, policy: Policy) -> dict[str, int]:
    rounds = replay(run.trace, policy)  # type: ignore[attr-defined]
    return {"target": len(rounds), "draft": sum(r.drafted for r in rounds)}


def test_assisted_generate_restores_the_draft_config() -> None:
    """The policy is set on the draft for the call only."""
    target, draft = _pair(0, 0.1, None)
    before = draft.generation_config
    assisted_generate(target, draft, torch.tensor([1, 2, 3]), 5, Policy(3, "heuristic"), None)
    assert draft.generation_config is before


def _costs() -> Costs:
    return Costs(
        context=10,
        target_forward={1: 1.0, 2: 1.5, 3: 2.0},
        draft_token=0.1,
        round_overhead=0.01,
        call_overhead=0.3,
        max_draft=2,
        target_prefill={4: 5.0},
        target_first={4: 6.0},
        draft_prefill={4: 0.5},
    )


def test_predict_seconds_adds_the_parts() -> None:
    """First round: draft prefill, the rest of its draft, one forward over prompt and draft.

    Later rounds: overhead, draft tokens and one verify forward.
    """
    costs = _costs()
    rounds = replay(_trace([1, 1, 0, 0], max_new=10), Policy(2))
    first, rest = rounds[0], rounds[1:]
    assert first.drafted == 2
    expected = 0.3 + 0.01 + 6.0 + 0.5 + 0.1  # call, round, prompt+2 drafted, draft prefill, 1 token
    expected += sum(0.01 + r.drafted * 0.1 + costs.verify(r.verified) for r in rest)
    assert predict_seconds(rounds, 4, costs) == pytest.approx(expected)
    assert costs.first_forward(4, 1) == pytest.approx(5.5)  # interpolated in the draft length
    assert costs.verify(5) == pytest.approx(3.0)  # along the slope of the upper half


def test_one_new_token_is_one_target_forward() -> None:
    """With max_new_tokens=1 there is no draft: one prefill, nothing else."""
    rounds = replay(_trace([1], max_new=1), Policy(4))
    assert [(r.drafted, r.emitted) for r in rounds] == [(0, 1)]
    assert predict_seconds(rounds, 4, _costs()) == pytest.approx(0.3 + 0.01 + 5.0)


def test_forward_times_are_made_monotone_without_upward_bias() -> None:
    """Pool adjacent violators: a noisy dip is averaged, not lifted to the maximum."""
    from flashspec.advisor.costs import _isotonic

    assert _isotonic([1.0, 3.0, 2.0, 4.0]) == pytest.approx([1.0, 2.5, 2.5, 4.0])
    assert _isotonic([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]


def test_break_even() -> None:
    """Cheap rounds pay off at any acceptance; overpriced ones never do."""
    cheap = Costs(
        context=1,
        target_forward=dict.fromkeys(range(1, 10), 1.0),
        draft_token=0.0,
        round_overhead=0.0,
    )
    assert _break_even(cheap, 1.0, 4) == 0.0
    costly = Costs(
        context=1,
        target_forward=dict.fromkeys(range(1, 10), 10.0),
        draft_token=1.0,
        round_overhead=0.0,
    )
    assert _break_even(costly, 1.0, 4) is None
    middle = Costs(
        context=1,
        target_forward=dict.fromkeys(range(1, 10), 1.0),
        draft_token=0.25,
        round_overhead=0.0,
    )
    a = _break_even(middle, 1.0, 4)
    assert a is not None and 0 < a < 1
    assert (1 - a**5) / (1 - a) == pytest.approx(2.0, rel=1e-6)


def test_advise_returns_a_prediction_per_policy() -> None:
    """End to end on a tiny pair; the record is JSON-serialisable."""
    target, draft = _pair(1, 0.05, None)
    prompts = [
        torch.randint(1, 64, (6,), generator=torch.Generator().manual_seed(i)) for i in (0, 1)
    ]
    advice = advise(target, draft, prompts, 16, policies=POLICIES[:3], repeats=1)
    assert [p.policy for p in advice.predictions] == ["g=1", "g=4", "g=20"]
    assert all(p.speedup > 0 for p in advice.predictions)
    assert advice.recommended in (None, *[p.policy for p in advice.predictions])
    assert advice.timing_noise >= 0
    assert advice.threshold == pytest.approx(max(advice.margin, 1 + advice.timing_noise))
    if advice.recommended is not None:
        assert advice.best().speedup >= advice.threshold
    from dataclasses import asdict

    json.dumps(asdict(advice))


def test_plain_timing_is_spread_over_the_cost_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Five plain timings per prompt, interleaved with the cost stages, not one block."""
    import importlib

    advise_module = importlib.import_module("flashspec.advisor.advise")
    costs_module = importlib.import_module("flashspec.advisor.costs")

    events: list[str] = []
    real_plain, real_prefill = advise_module._time_plain, costs_module._prefill_time

    def plain(*args: object) -> float:
        events.append("plain")
        return real_plain(*args)  # type: ignore[arg-type]

    def prefill(*args: object, **kwargs: object) -> float:
        events.append("cost")
        return real_prefill(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(advise_module, "_time_plain", plain)
    monkeypatch.setattr(costs_module, "_prefill_time", prefill)
    target, draft = _pair(1, 0.05, None)
    prompts = [
        torch.randint(1, 64, (6,), generator=torch.Generator().manual_seed(i)) for i in (0, 1)
    ]
    advise(target, draft, prompts, 8, policies=POLICIES[:2])
    assert events.count("plain") == 10
    first_cost, last_cost = events.index("cost"), len(events) - events[::-1].index("cost")
    assert "plain" in events[:first_cost] and "plain" in events[last_cost:]


def test_draft_token_time_is_a_positive_slope() -> None:
    """The draft's per-token cost comes from timing its own generate loop."""
    from flashspec.advisor.costs import _draft_token_time

    _, draft = _pair(0, 0.1, None)
    assert _draft_token_time(draft, 8, 1) > 0


def test_read_prompts(tmp_path: Path) -> None:
    """Prompts come from JSONL or from non-empty text lines."""
    (tmp_path / "p.jsonl").write_text('{"prompt": "a b"}\n\n{"prompt": "c"}\n')
    (tmp_path / "p.txt").write_text("a b\n\nc\n")
    assert read_prompts(tmp_path / "p.jsonl") == ["a b", "c"]
    assert read_prompts(tmp_path / "p.txt") == ["a b", "c"]
    (tmp_path / "multi.jsonl").write_text('{"prompt": "def f():\\n    return 1"}\n')
    assert read_prompts(tmp_path / "multi.jsonl") == ["def f():\n    return 1"]
    (tmp_path / "set.json").write_text('{"prompts": [{"id": "1", "text": "x\\ny"}, {"text": "z"}]}')
    assert read_prompts(tmp_path / "set.json") == ["x\ny", "z"]
    (tmp_path / "list.json").write_text('["a", "b"]')
    assert read_prompts(tmp_path / "list.json") == ["a", "b"]
    (tmp_path / "bad.jsonl").write_text('{"text": "a"}\n')
    with pytest.raises(ValueError, match='"prompt" field'):
        read_prompts(tmp_path / "bad.jsonl")
    (tmp_path / "p.md").write_text("a\n")
    with pytest.raises(ValueError, match="unknown prompt file type"):
        read_prompts(tmp_path / "p.md")


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Save a tiny pair with a word-level tokenizer and run the CLI on it."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    vocab = {f"t{i}": i for i in range(64)}
    raw = Tokenizer(WordLevel(vocab, unk_token="t1"))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="t1")  # type: ignore[no-untyped-call]
    target, draft = _pair(2, 0.05, None)
    for name, model in (("target", target), ("draft", draft)):
        model.save_pretrained(tmp_path / name)
        tokenizer.save_pretrained(tmp_path / name)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("t3 t7 t11 t3 t7\nt2 t4 t6 t8\n")
    out = tmp_path / "advice.json"
    code = main(
        ["--target", str(tmp_path / "target"), "--draft", str(tmp_path / "draft")]
        + ["--prompts", str(prompts), "--max-new-tokens", "12", "--out", str(out)]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "recommendation:" in printed and "break-even acceptance" in printed
    assert "timing noise" in printed
    record = json.loads(out.read_text())
    assert record["prompts"] == 2 and len(record["predictions"]) == 12


def test_nnls_recovers_costs_and_stays_non_negative() -> None:
    """Exact data gives the exact costs; an infeasible optimum is clipped to the best feasible."""
    from flashspec.advisor.costs import _nnls

    shapes = ((36, 35), (21, 83), (18, 144), (18, 17), (11, 41), (9, 72))
    rows = [(1.0, r, d, 0.05 + 0.002 * r + 0.0005 * d) for r, d in shapes]
    assert _nnls(rows) == pytest.approx([0.05, 0.002, 0.0005])
    fitted = _nnls([(1.0, 10, 10, -1.0), (1.0, 10, 20, 0.5), (1.0, 5, 5, 0.2)])
    assert all(c >= 0 for c in fitted)


def test_validation_rules() -> None:
    """The pre-registered rules in benchmarks/advisor/validate.py, on made-up numbers."""
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "validate", root / "benchmarks/advisor/validate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rules = {
        "R1_accuracy": {"median_abs_relative_error": 0.10, "max_abs_relative_error": 0.20},
        "R2_decision": {"recommended_within": 0.95, "dont_speculate_ok_if_no_cell_above": 1.05},
        "R3_no_slowdown": {"min_measured_speedup": 1.0},
    }
    measured = {"g=1": 0.9, "g=4": 1.4}
    good = module._evaluate(rules, {"g=1": 0.92, "g=4": 1.38}, measured, "g=4")
    assert good["pass"]
    wrong_pick = module._evaluate(rules, {"g=1": 0.92, "g=4": 1.38}, measured, "g=1")
    assert not wrong_pick["R2_pass"] and not wrong_pick["R3_pass"]
    too_cautious = module._evaluate(rules, {"g=1": 0.92, "g=4": 1.38}, measured, None)
    assert not too_cautious["R2_pass"]
    inaccurate = module._evaluate(rules, {"g=1": 0.92, "g=4": 1.8}, measured, "g=4")
    assert not inaccurate["R1_pass"]
    # On assisted time: the speedups agree, but only because the two plain baselines differ.
    timed = {**rules, "R1_accuracy": {**rules["R1_accuracy"], "basis": "assisted_seconds"}}
    seconds = module._evaluate(
        timed,
        {"g=1": 0.92, "g=4": 1.38},
        measured,
        "g=4",
        {"g=1": 8.0, "g=4": 5.0},
        {"g=1": 10.0, "g=4": 6.0},
    )
    assert seconds["basis"] == "assisted_seconds" and not seconds["R1_pass"]
    assert seconds["relative_error"]["g=1"] == pytest.approx(-0.2)
    with pytest.raises(ValueError, match="basis"):
        module._evaluate(timed, {"g=1": 1.0}, {"g=1": 1.0}, None)


def test_every_timed_call_waits_for_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPU work is asynchronous: each timed call is bracketed by a synchronize."""
    from flashspec.advisor import costs

    events: list[str] = []
    monkeypatch.setattr(costs, "synchronize", lambda device: events.append("sync"))
    costs._median_seconds(lambda: events.append("call"), 3, torch.device("cpu"))
    timed = events[1:]  # the first call is the untimed warmup
    assert timed == ["sync", "call", "sync"] * 3


def test_library_defaults_match_the_installed_transformers() -> None:
    """The defaults policy is read from the installed library, not hardcoded."""
    from transformers import GenerationConfig

    from flashspec.advisor.advise import library_defaults, replay_verified

    defaults = GenerationConfig()._get_default_generation_params()
    policy = library_defaults()
    assert policy.num_assistant_tokens == defaults["num_assistant_tokens"]
    assert policy.schedule == defaults["num_assistant_tokens_schedule"]
    assert policy.confidence_threshold == defaults["assistant_confidence_threshold"]
    assert replay_verified()


def test_docs_validation_block_is_generated_from_stored_results() -> None:
    """docs/advisor.md shows exactly what the stored validation results say."""
    from scripts.advisor_report import BEGIN, END, render

    text = (Path(__file__).resolve().parents[2] / "docs" / "advisor.md").read_text()
    block = text[text.index(BEGIN) + len(BEGIN) : text.index(END)]
    assert block == render(), "run: python scripts/advisor_report.py"
    assert "No stored validation results yet." not in block


def test_docs_prose_about_the_validation_matches_the_results() -> None:
    """Each claim in the paragraph after the table, checked against the current run."""
    from scripts.advisor_report import assisted_time_errors

    root = Path(__file__).resolve().parents[2]
    report = json.loads((root / "benchmarks/results/advisor/validation-cpu-2.json").read_text())
    assert report["pass"] and not report["source"]["dirty"]
    worst_time: dict[str, float] = {}
    for pair in report["pairs"]:
        measured = pair["measured"]["speedup"]
        best = max(measured, key=lambda k: measured[k])
        chosen = pair["advice"]["recommended"]
        assert chosen == best or (chosen is None and measured[best] <= 1.0), pair["name"]
        worst_time[pair["name"]] = max(abs(e) for e in assisted_time_errors(pair).values())
    assert max(worst_time, key=lambda k: worst_time[k]) == "pythia-1b+410m"
    odd = next(p for p in report["pairs"] if p["name"] == "pythia-1b+410m")
    assert odd["evaluation"]["max_abs_error"] < worst_time["pythia-1b+410m"]
    assert odd["advice"]["plain_seconds"] > odd["measured"]["plain_seconds"]  # slower during advise
    assert "In the current run every pair passed" in (root / "docs/advisor.md").read_text()


def _hybrid(seed: int, kind: str = "linear") -> torch.nn.Module:
    """Build a tiny model with a linear-attention (Qwen3.5) or sliding-window (Gemma 3) layer."""
    from transformers import AutoConfig, AutoModelForCausalLM

    if kind == "sliding":
        config = AutoConfig.for_model(
            "gemma3_text",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=4,  # shorter than the measured context, as with long prompts
            layer_types=["sliding_attention", "full_attention"],
            max_position_embeddings=128,
            eos_token_id=None,
            pad_token_id=None,
            bos_token_id=None,
        )
        torch.manual_seed(seed)
        return AutoModelForCausalLM.from_config(config).train(False)
    config = AutoConfig.for_model(
        "qwen3_5_text",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_position_embeddings=128,
        eos_token_id=None,
        pad_token_id=None,
    )
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(config).train(False)


@pytest.mark.parametrize("kind", ["linear", "sliding"])
def test_advise_runs_on_a_hybrid_attention_pair(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Such caches crop only while recording past states, as in assisted generation.

    Each policy is charged with its own draft length (see ``Costs.verify``).
    """
    advise_module = importlib.import_module("flashspec.advisor.advise")

    charged: list[int | None] = []
    predict = advise_module.predict_seconds

    def charge(rounds: object, length: int, costs: Costs, draft_length: int | None = None) -> float:
        charged.append(draft_length)
        return predict(rounds, length, costs, draft_length)  # type: ignore[arg-type]

    monkeypatch.setattr(advise_module, "predict_seconds", charge)
    target, draft = _hybrid(0, kind), _hybrid(1, kind)
    prompts = [
        torch.randint(1, 64, (6,), generator=torch.Generator().manual_seed(s)) for s in (1, 2)
    ]
    advice = advise(target, draft, prompts, 8, None, policies=[Policy(1), Policy(4)])
    assert all(p.predicted_seconds > 0 for p in advice.predictions)
    assert set(charged) == {1, 4}


def _cache_states(model: torch.nn.Module) -> tuple[list[tuple[int, bool, int | None]], object]:
    """Spy on each forward's cache: input tokens, recording past states, recurrent states kept."""
    states: list[tuple[int, bool, int | None]] = []

    def record(_module: object, _args: object, kwargs: dict[str, object]) -> None:
        cache = kwargs.get("cache", kwargs.get("past_key_values"))
        layers = [layer for layer in getattr(cache, "layers", []) if hasattr(layer, "record_past")]
        layer = layers[0] if layers else None
        ids = kwargs["input_ids"]
        assert isinstance(ids, torch.Tensor)
        states.append(
            (
                ids.shape[1],
                bool(layer is not None and layer.record_past),
                getattr(layer, "recurrent_states_to_keep", None),
            )
        )

    return states, model.register_forward_pre_hook(record, with_kwargs=True)


def _run_one_by_one(state: tuple[int, bool, int | None]) -> tuple[int, bool, int | None]:
    """Return what a forward's cost depends on: tokens, recording, tokens run one by one."""
    tokens, recording, kept = state
    return tokens, recording, None if kept is None else min(kept, tokens)


@pytest.mark.parametrize(
    "policy", [Policy(2), Policy(4, confidence_threshold=0.4)], ids=["full", "threshold"]
)
@pytest.mark.parametrize("kind", ["linear", "sliding"])
def test_benchmarks_time_the_cache_state_of_assisted_generation(kind: str, policy: Policy) -> None:
    """Each forward of a real assisted run, spied, against the benchmark charged for it.

    Recording past states changes the cost of a forward: linear-attention
    layers run the recorded tokens one by one. The threshold policy drafts
    fewer tokens than its draft length, whose verify forwards differ. This
    random pair never accepts a draft; after a fully accepted round the
    draft's first forward covers two tokens, which the cost model charges
    as one drafted token.
    """
    from flashspec.advisor import costs

    target, draft = _hybrid(0, kind), _hybrid(1, kind)
    n, prompt = policy.num_assistant_tokens, torch.arange(1, 13)
    target_states, target_hook = _cache_states(target)
    draft_states, draft_hook = _cache_states(draft)
    try:
        assisted_generate(target, draft, prompt, 12, policy)
        real_first, *real_verify = target_states
        real_draft_prefill, *real_draft_steps = draft_states
        assert real_verify and real_draft_steps
        assert {s[0] for s in real_draft_steps} == {1}

        keeps_all = costs._verify_keeps_all(target, draft) if kind == "linear" else False
        target_states.clear()  # the probe's own forwards
        draft_states.clear()
        for state in set(real_verify):
            k = state[0]
            target_states.clear()
            costs._forward_times(target, 8, [k], 1, short=k <= n, keeps_all=keeps_all)
            timed = {_run_one_by_one(s) for s in target_states[1:]}
            assert timed == {_run_one_by_one(state)}, k

        if policy.confidence_threshold is None:  # a full first draft, as charged
            target_states.clear()
            costs._prefill_time(
                target, len(prompt) + n, 1, keep=n + 1, recording=n + 1 if keeps_all else n
            )
            assert set(target_states) == {real_first}

        draft_states.clear()
        keeps = library_defaults().num_assistant_tokens
        costs._prefill_time(draft, len(prompt), 1, recording=keeps)
        assert set(draft_states) == {real_draft_prefill}

        draft_states.clear()
        costs._draft_token_time(draft, 8, 1, recording=keeps)
        assert {s for s in draft_states if s[0] == 1} == set(real_draft_steps)
    finally:
        target_hook.remove()  # type: ignore[attr-defined]
        draft_hook.remove()  # type: ignore[attr-defined]


def _held_beyond_need(model: torch.nn.Module) -> tuple[list[tuple[int, int]], object]:
    """Spy on each forward: input tokens, and past tokens the cache holds beyond what it needs.

    Recording past states, linear-attention layers keep their whole
    convolution input and sliding-window layers every key, until a crop.
    """
    seen: list[tuple[int, int]] = []

    def record(_module: object, _args: object, kwargs: dict[str, object]) -> None:
        cache = kwargs.get("cache", kwargs.get("past_key_values"))
        extra = 0
        for layer in getattr(cache, "layers", []):
            conv = getattr(layer, "conv_states", None)
            if conv is not None and layer.is_conv_states_initialized[0]:
                extra = max(extra, conv[0].shape[-1] - layer.conv_kernel_size[0])
            window, keys = getattr(layer, "sliding_window", None), getattr(layer, "keys", None)
            if isinstance(window, int) and isinstance(keys, torch.Tensor) and keys.dim() > 2:
                extra = max(extra, keys.shape[-2] - window)
        ids = kwargs["input_ids"]
        assert isinstance(ids, torch.Tensor)
        seen.append((ids.shape[1], extra))

    return seen, model.register_forward_pre_hook(record, with_kwargs=True)


@pytest.mark.parametrize("kind", ["linear", "sliding"])
def test_draft_token_time_continues_a_cropped_cache(kind: str) -> None:
    """Timed drafts hold what real drafts after a rejected round hold, not the whole context.

    Assisted generation crops the draft's cache after each round. A cache
    recording since its prefill holds every past token, and each forward on
    it costs more as the context grows (Mattral/FlashSpec#73). This random
    pair rejects every draft, so every later round starts cropped; after a
    fully accepted round ``transformers`` does not crop.
    """
    from flashspec.advisor import costs

    target, draft = _hybrid(0, kind), _hybrid(1, kind)
    context = 40  # far beyond the convolution kernel and the sliding window
    seen, hook = _held_beyond_need(draft)
    try:
        assisted_generate(target, draft, torch.arange(1, context + 1) % 60 + 1, 12, Policy(2))
        # The draft's prefill proposes the first token; one more forward drafts the second.
        prefill = next(i for i, (tokens, _) in enumerate(seen) if tokens == context)
        first_round = seen[prefill + 1][1]
        later = [extra for tokens, extra in seen[prefill + 2 :] if tokens == 1]
        seen.clear()
        keeps = library_defaults().num_assistant_tokens
        costs._draft_token_time(draft, context, 1, recording=keeps)
        timed = [extra for tokens, extra in seen if tokens == 1]
    finally:
        hook.remove()  # type: ignore[attr-defined]
    assert first_round >= context - 8  # the first round's draft: not charged, see the docstring
    assert later and max(later) <= 2  # later rounds hold the tokens since the last crop
    assert timed and max(timed) <= max(costs.DRAFT_STEPS)  # so do the timed drafts


def test_verify_after_a_short_draft_uses_the_short_draft_table() -> None:
    """A verify forward over at most the policy's draft length ran every token one by one."""
    costs = Costs(
        context=8,
        target_forward={1: 1.0, 2: 2.0, 3: 3.0},
        draft_token=0.0,
        round_overhead=0.0,
        target_forward_short={1: 0.5, 2: 1.5},
        target_prefill={4: 1.0},
        draft_prefill={4: 0.5},
    )
    assert costs.verify(2, draft_length=2) == 1.5  # one drafted token of two
    assert costs.verify(3, draft_length=2) == 3.0  # a full draft of two
    assert costs.verify(2) == 2.0
    assert replace(costs, target_forward_short={}).verify(2, draft_length=2) == 2.0
    # Where transformers keeps every token of each verify forward, full drafts too.
    keeps_all = replace(costs, verify_keeps_all=True, target_forward_short={1: 0.5, 2: 1.5, 3: 2.5})
    assert keeps_all.verify(3, draft_length=2) == 2.5
    assert keeps_all.verify(2) == 1.5

    # predict_seconds charges each later round from the table its draft needs.
    rounds = [Iteration(0, 2, 2, 3), Iteration(3, 2, 2, 3), Iteration(6, 1, 0, 1)]
    assert predict_seconds(rounds, 4, costs, 2) - predict_seconds(rounds, 4, costs) == (
        pytest.approx(1.5 - 2.0)
    )


@pytest.mark.parametrize("kind", ["linear", "full"])
def test_measure_costs_sets_up_each_benchmark_as_assisted_generation(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short-draft verifies are timed only when recording matters; the draft prefill records."""
    from flashspec.advisor import costs as costs_module

    target, draft = _pair(0, 0.1, None) if kind == "full" else (_hybrid(0, kind), _hybrid(1, kind))
    prefills: list[tuple[object, int | None]] = []
    timed = costs_module._prefill_time

    def spy(
        model: object, length: int, repeats: int, keep: int = 1, recording: int | None = None
    ) -> float:
        prefills.append((model, recording))
        return timed(model, length, repeats, keep, recording)  # type: ignore[arg-type]

    monkeypatch.setattr(costs_module, "_prefill_time", spy)
    charged: list[int | None] = []
    predict = costs_module.predict_seconds

    def charge(rounds: object, length: int, costs: Costs, draft_length: int | None = None) -> float:
        charged.append(draft_length)
        return predict(rounds, length, costs, draft_length)  # type: ignore[arg-type]

    monkeypatch.setattr(costs_module, "predict_seconds", charge)
    measured = costs_module.measure_costs(
        target, draft, 8, [6], max_draft=3, repeats=1, calibration_tokens=2
    )
    assert bool(measured.target_forward_short) == (kind == "linear")
    if measured.target_forward_short:  # it covers the calibration runs' drafts
        longest = max(p.num_assistant_tokens for p in costs_module.CALIBRATION_POLICIES)
        # and, where every verify forward keeps all its tokens, their full drafts
        longest += int(measured.verify_keeps_all)
        assert max(measured.target_forward_short) >= longest
    assert {r for m, r in prefills if m is draft} == {library_defaults().num_assistant_tokens}
    first = 3 + int(measured.verify_keeps_all)  # recording as the installed version does
    assert {r for m, r in prefills if m is target and r is not None} == {first}
    assert set(charged) == {p.num_assistant_tokens for p in costs_module.CALIBRATION_POLICIES}


def test_measure_costs_refuses_different_vocabulary_sizes() -> None:
    """Assisted generation needs equal sizes; the refusal comes before any timing."""
    target, draft = (SimpleNamespace(config=SimpleNamespace(vocab_size=n)) for n in (152, 151))
    with pytest.raises(ValueError, match="152 token ids and the draft 151"):
        measure_costs(target, draft, context=8, prompt_lengths=[4], max_draft=2)  # type: ignore[arg-type]

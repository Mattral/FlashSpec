"""Tests for flashspec.conformance: oracle, exact reference, statistics, runner.

The sampling tests use small N with fixed seeds, so they are deterministic
and fast. They show both directions: a correct sampler passes and a
deliberately wrong one fails.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from transformers import LlamaForCausalLM

from flashspec.conformance import (
    Case,
    OracleSpec,
    SamplingSettings,
    UnsupportedSettingError,
    build_oracle_pair,
    chi_square_gof,
    exact_continuations,
    flashspec_engine,
    holm,
    make_binning,
    run_case,
    run_suite,
    transformers_assisted,
    transformers_plain,
)
from flashspec.conformance.__main__ import main
from flashspec.conformance.stats import chi_square_sf, null_tv_quantile
from flashspec.conformance.suites import DEFAULT_PROMPT

PROMPT = torch.tensor(DEFAULT_PROMPT, dtype=torch.long)
Pair = tuple[LlamaForCausalLM, LlamaForCausalLM]


@pytest.fixture(scope="module")
def pair() -> Pair:
    """One default oracle pair, shared by the module."""
    return build_oracle_pair(OracleSpec())


def test_oracle_is_deterministic_and_draft_differs() -> None:
    """The same spec gives identical weights; the draft is a different model."""
    t1, d1 = build_oracle_pair(OracleSpec(seed=3))
    t2, _ = build_oracle_pair(OracleSpec(seed=3))
    for a, b in zip(t1.parameters(), t2.parameters(), strict=True):
        assert torch.equal(a, b)
    assert not torch.equal(t1.lm_head.weight, d1.lm_head.weight)
    assert t1.config.pad_token_id is None  # a pad id equal to BOS would mask the prompt


def test_oracle_weights_do_not_depend_on_the_thread_count() -> None:
    """Target and draft are bit-identical at any torch thread count (machines differ)."""
    # Large enough that torch splits reductions across threads (the vLLM check's size).
    spec = OracleSpec(hidden_size=256, intermediate_size=512, seed=3)
    before = torch.get_num_threads()
    built = []
    try:
        for threads in (1, 3):
            torch.set_num_threads(threads)
            built.append(build_oracle_pair(spec))
    finally:
        torch.set_num_threads(before)
    (t1, d1), (t2, d2) = built
    for a, b in zip(
        [*t1.parameters(), *d1.parameters()], [*t2.parameters(), *d2.parameters()], strict=True
    ):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "settings",
    [
        SamplingSettings(),
        SamplingSettings(temperature=0.7),
        SamplingSettings(top_k=3),
        SamplingSettings(top_p=0.8),
        SamplingSettings(min_p=0.1),
        SamplingSettings(repetition_penalty=1.3),
    ],
    ids=lambda s: s.label(),
)
def test_exact_continuations_sum_to_one(pair: Pair, settings: SamplingSettings) -> None:
    """The exact distribution is a distribution under every setting."""
    target, _ = pair
    exact = exact_continuations(target, PROMPT, 2, settings)
    assert math.isclose(sum(exact.values()), 1.0, rel_tol=1e-6)
    assert all(len(c) == 2 for c in exact)


def test_top_k_limits_the_support(pair: Pair) -> None:
    """With top-k 3, two tokens have at most 9 continuations."""
    target, _ = pair
    exact = exact_continuations(target, PROMPT, 2, SamplingSettings(top_k=3))
    assert len(exact) <= 9


def test_eos_ends_a_continuation(pair: Pair) -> None:
    """A continuation stops at EOS, and EOS only appears last."""
    target, _ = pair
    exact = exact_continuations(target, PROMPT, 3, eos_token_id=5)
    assert any(len(c) < 3 and c[-1] == 5 for c in exact)
    assert all(5 not in c[:-1] for c in exact)
    assert math.isclose(sum(exact.values()), 1.0, rel_tol=1e-6)


def test_exact_matches_a_cached_forward(pair: Pair) -> None:
    """The recomputed first-token distribution equals a normal forward pass."""
    target, _ = pair
    exact = exact_continuations(target, PROMPT, 1)
    with torch.no_grad():
        probs = target(PROMPT.view(1, -1)).logits[0, -1].softmax(-1)
    for token in range(probs.numel()):
        assert math.isclose(exact.get((token,), 0.0), float(probs[token]), abs_tol=1e-6)


def test_chi_square_sf_known_value() -> None:
    """The upper 1% point of chi-square with 5 degrees of freedom is 15.086."""
    assert math.isclose(chi_square_sf(15.086, 5), 0.01, rel_tol=1e-3)
    assert chi_square_sf(0.0, 3) == pytest.approx(1.0)


def test_binning_pools_small_expected_counts() -> None:
    """Continuations with expected count below 5 share one bin."""
    exact = {(0,): 0.6, (1,): 0.3, (2,): 0.04, (3,): 0.03, (4,): 0.03}
    binning = make_binning(exact, n=100)
    assert binning.own == ((0,), (1,))
    assert binning.has_other and binning.probs[-1] == pytest.approx(0.1)
    assert binning.bin_of((3,)) == 2
    # Too little left for a valid shared bin: the smallest own bin folds in.
    folded = make_binning({(0,): 0.9, (1,): 0.08, (2,): 0.02}, n=100)
    assert folded.own == ((0,),) and folded.probs[-1] == pytest.approx(0.1)


def test_impossible_samples_fail_outright() -> None:
    """A sample the reference gives probability 0 fails the check."""
    exact = {(0,): 0.5, (1,): 0.5}
    samples = [(0,)] * 50 + [(1,)] * 49 + [(7,)]
    gof = chi_square_gof(samples, exact, make_binning(exact, 100))
    assert gof.impossible_samples == 1 and gof.p_value == 0.0 and not gof.passed_alone


def test_null_tv_quantile_is_deterministic_and_leaves_global_rng_alone() -> None:
    """The noise floor uses its own generator."""
    torch.manual_seed(1)
    before = torch.rand(1)
    torch.manual_seed(1)
    a = null_tv_quantile([0.5, 0.3, 0.2], 1000)
    after = torch.rand(1)
    assert a == null_tv_quantile([0.5, 0.3, 0.2], 1000)
    assert torch.equal(before, after)


def test_holm() -> None:
    """Holm-Bonferroni rejects in order of p-value."""
    assert holm([0.001, 0.02, 0.004], 0.01) == [True, False, True]
    assert holm([0.5, 0.6], 0.01) == [False, False]


def test_plain_sampling_passes_against_the_reference(pair: Pair) -> None:
    """Plain sampling (the control) matches the reference."""
    target, _ = pair
    case = Case("plain", lambda: transformers_plain(target), SamplingSettings(), control=True)
    record = run_case(case, target, PROMPT, new_tokens=2, n=600, seed=0)
    assert record["status"] == "ran"
    assert record["gof"]["impossible_samples"] == 0
    assert record["gof"]["p_value"] > 0.01


def test_a_wrong_sampler_fails(pair: Pair) -> None:
    """Sampling from the draft instead of the target is caught."""
    target, draft = pair
    case = Case("wrong", lambda: transformers_plain(draft), SamplingSettings())
    record = run_case(case, target, PROMPT, new_tokens=2, n=600, seed=0)
    assert record["gof"]["p_value"] < 1e-6


def test_flashspec_reports_refused_settings_as_unsupported(pair: Pair) -> None:
    """Settings FlashSpec refuses are recorded as unsupported."""
    target, draft = pair
    sampler = flashspec_engine(target, draft)
    with pytest.raises(UnsupportedSettingError, match="refuses"):
        sampler(PROMPT, 2, SamplingSettings(top_p=0.8))
    with pytest.raises(UnsupportedSettingError, match="top_k"):
        sampler(PROMPT, 2, SamplingSettings(top_k=5))
    case = Case("fs-topp", lambda: sampler, SamplingSettings(top_p=0.8))
    record = run_case(case, target, PROMPT, new_tokens=2, n=10, seed=0)
    assert record["status"] == "unsupported"


def test_cli_run_writes_a_report_with_provenance(tmp_path: Path) -> None:
    """The CLI runs the controls plus the chosen case and records its source."""
    out = tmp_path / "report.json"
    code = main(
        ["run", "--suite", "flashspec", "--only", "flashspec-auto-T1"]
        + ["--samples", "40", "--new-tokens", "2", "--out", str(out)]
    )
    report = json.loads(out.read_text())
    names = [c["name"] for c in report["cases"]]
    assert names == ["control-plain-T1", "control-plain-topp0.8", "flashspec-auto-T1"]
    assert code == (0 if report["verdict"] == "pass" else 1)
    assert set(report["source"]) <= {"commit", "dirty"}
    assert report["plan"]["n_per_case"] == 40


def test_cli_prints_must_fail_and_invalid_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The summary marks expected failures and lists why a suite is invalid."""
    import flashspec.conformance.__main__ as cli

    report = {
        "verdict": "invalid",
        "cases": [
            {
                "name": "mf",
                "status": "ran",
                "verdict": "fail",
                "must_fail": True,
                "gof": {"p_value": 0.0},
            },
            {
                "name": "a",
                "status": "ran",
                "verdict": "pass",
                "delta": 0.04,
                "gof": {"p_value": 0.5},
            },
            {"name": "b", "status": "ran", "verdict": "untested", "gof": {"p_value": 1.0}},
        ],
        "invalid_reasons": ["no test case ran"],
        "must_fail_not_run": ["mf-2"],
        "rounds": {"verdict": "not tested", "tests": 0, "failures": []},
    }
    monkeypatch.setattr(cli, "run_suite", lambda *a, **k: dict(report))
    code = main(["run", "--suite", "flashspec", "--only", "flashspec-auto-T1", "--samples", "10"])
    err = capsys.readouterr().err
    assert code == 1
    assert "fail (expected)" in err
    assert "p=0.5  delta=0.04" in err
    assert "untested" in err and "one bin: only an impossible sample can fail it" in err
    assert "invalid: no test case ran" in err
    assert "must-fail control not run: mf-2" in err
    assert "suite verdict: invalid" in err


@pytest.mark.parametrize(("rounds", "expected"), [("pass", 0), ("fail", 1), ("not tested", 0)])
def test_cli_exit_code_covers_the_rounds(
    rounds: str,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A suite whose output passes still exits with 1 if the rounds fail."""
    import flashspec.conformance.__main__ as cli

    failed = rounds == "fail"
    case = {"name": "a", "status": "ran", "verdict": "pass", "gof": {"p_value": 0.5}}
    if rounds != "not tested":
        case["rounds"] = {"status": "tested", "verdict": rounds, "p_value": 0.25}
    report = {
        "verdict": "pass",
        "cases": [case],
        "rounds": {"verdict": rounds, "failures": ["a"] if failed else []},
    }
    monkeypatch.setattr(cli, "run_suite", lambda *a, **k: dict(report))
    assert main(["run", "--suite", "flashspec", "--only", "a"]) == expected
    err = capsys.readouterr().err
    assert f"rounds verdict: {rounds}" in err and "suite verdict: pass" in err
    assert ("rounds differ from standard verification of the declared drafts: a" in err) is failed
    assert (f"rounds: {rounds} p=0.25" in err) is (rounds != "not tested")


def test_cli_export_oracle(tmp_path: Path) -> None:
    """export-oracle writes both models, a tokenizer and the spec."""
    assert main(["export-oracle", str(tmp_path / "oracle")]) == 0
    spec = json.loads((tmp_path / "oracle" / "oracle.json").read_text())
    assert spec["vocab_size"] == 16


def test_assistant_settings_take_effect_and_do_not_leak(pair: Pair) -> None:
    """Draft-length settings reach transformers; the draft's config is restored."""
    target, draft = pair
    original = draft.generation_config
    calls: list[int] = []
    handle = draft.register_forward_hook(lambda *_: calls.append(1))
    try:
        counts = []
        for tokens in (1, 6):
            sampler = transformers_assisted(
                target,
                draft,
                num_assistant_tokens=tokens,
                num_assistant_tokens_schedule="heuristic",
                assistant_confidence_threshold=0.0,
            )
            calls.clear()
            torch.manual_seed(0)
            for _ in range(5):
                sampler(PROMPT, 3, SamplingSettings())
            counts.append(len(calls))
    finally:
        handle.remove()
    assert counts[0] < counts[1]
    assert draft.generation_config is original
    assert original.num_assistant_tokens is None  # the heuristic's write-back did not stick


def test_docs_vllm_block_is_generated_from_frozen_runs() -> None:
    """The vLLM results in docs/conformance.md match the frozen stored reports."""
    from scripts.conformance_report import VLLM_BEGIN, VLLM_END, render_vllm

    text = (Path(__file__).resolve().parents[2] / "docs" / "conformance.md").read_text()
    block = text[text.index(VLLM_BEGIN) + len(VLLM_BEGIN) : text.index(VLLM_END)]
    assert block == render_vllm(), "run: python scripts/conformance_report.py"
    assert "lossless" not in block


def test_docs_sglang_block_is_generated_from_frozen_runs() -> None:
    """The SGLang results in docs/conformance.md match the frozen stored reports."""
    from scripts.conformance_report import SGLANG_BEGIN, SGLANG_END, render_sglang

    text = (Path(__file__).resolve().parents[2] / "docs" / "conformance.md").read_text()
    block = text[text.index(SGLANG_BEGIN) + len(SGLANG_BEGIN) : text.index(SGLANG_END)]
    assert block == render_sglang(), "run: python scripts/conformance_report.py"
    assert "lossless" not in block


def test_docs_results_block_is_generated_from_stored_reports() -> None:
    """docs/conformance.md shows exactly what the stored reports say."""
    from scripts.conformance_report import BEGIN, END, render

    text = (Path(__file__).resolve().parents[2] / "docs" / "conformance.md").read_text()
    block = text[text.index(BEGIN) + len(BEGIN) : text.index(END)]
    assert block == render(), "run: python scripts/conformance_report.py"
    assert "No stored reports yet." not in block


def test_gof_keeps_counts_and_bin_probabilities_to_rescore_the_statistic() -> None:
    """A stored result can be re-scored from its own fields."""
    exact = {(0,): 0.5, (1,): 0.3, (2,): 0.2}
    samples = [(0,)] * 52 + [(1,)] * 27 + [(2,)] * 21
    binning = make_binning(exact, len(samples))
    gof = chi_square_gof(samples, exact, binning)
    assert sum(gof.observed) == gof.n == 100
    rescored = sum(
        (c - p * gof.n) ** 2 / (p * gof.n) for c, p in zip(gof.observed, gof.bin_probs, strict=True)
    )
    assert rescored == pytest.approx(gof.statistic)


def test_vllm_block_lists_a_frozen_run_without_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frozen run that stopped before its decision is shown, not dropped."""
    import scripts.conformance_report as report_mod

    run = tmp_path / "label" / "stamp"
    run.mkdir(parents=True)
    (run / "report.json").write_text(json.dumps({"meta": {"frozen": True}}))
    monkeypatch.setattr(report_mod, "VLLM_RESULTS", tmp_path)
    monkeypatch.setattr(report_mod, "ROOT", tmp_path)
    assert "Incomplete frozen run (no decision, so INVALID)" in report_mod.render_vllm()


@pytest.mark.parametrize(
    "name", ["conformance_vllm_1.yaml", "conformance_vllm_1a.yaml", "conformance_vllm_1b.yaml"]
)
def test_detectable_tv_matches_the_pre_registered_deltas(name: str) -> None:
    """The deltas frozen in the vLLM configs, computed there by simulation, are reproduced."""
    import yaml

    from flashspec.conformance import detectable_tv

    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "benchmarks" / "configs" / name).read_text())
    n, tests = config["statistics"]["n_per_case"], config["expected_cases"]["test"]
    for setting in config["statistics"]["delta_per_setting"].values():
        got = detectable_tv(setting["bins"] - 1, n, 0.01 / tests)
        if setting["delta"] is None:
            assert got is None
        else:
            assert got == pytest.approx(setting["delta"], abs=2e-4)


def _always_zero(_: torch.Tensor, new_tokens: int, __: SamplingSettings) -> tuple[int, ...]:
    return (0,) * new_tokens


class _Exact:
    """Draws from the exact distribution, so it is a correct engine for any setting."""

    def __init__(self, target: LlamaForCausalLM) -> None:
        self.target = target

    def sample_many(
        self, prompt: torch.Tensor, new_tokens: int, settings: SamplingSettings, n: int, seed: int
    ) -> list[tuple[int, ...]]:
        exact = exact_continuations(self.target, prompt, new_tokens, settings, None)
        keys = list(exact)
        weights = torch.tensor([exact[k] for k in keys], dtype=torch.float64)
        gen = torch.Generator().manual_seed(seed)
        return [keys[i] for i in torch.multinomial(weights, n, True, generator=gen).tolist()]


def test_a_suite_whose_tests_cannot_reject_is_invalid(pair: Pair) -> None:
    """An engine that always returns the same tokens must not pass for lack of samples."""
    target, _ = pair
    cases = [Case("zero", lambda: _always_zero, SamplingSettings())]
    report = run_suite("x", cases, target, PROMPT, new_tokens=3, n=4, seed=0)
    assert report["verdict"] == "invalid"
    assert "1 of 1 test cases cannot reject at n=4" in report["invalid_reasons"][0]
    assert report["cases"][0]["verdict"] == "untested" and report["untested"] == ["zero"]
    assert report["cases"][0]["delta"] is None and report["cases"][0][
        "pooled_prob"
    ] == pytest.approx(1)
    more = run_suite("x", cases, target, PROMPT, new_tokens=3, n=400, seed=0)
    assert more["verdict"] == "fail" and more["untested"] == []


def test_one_untested_case_makes_a_passing_suite_invalid(pair: Pair) -> None:
    """A case with power must not hide another that could not reject."""
    target, _ = pair
    cases = [
        Case("zero", lambda: _always_zero, SamplingSettings()),
        Case("good", lambda: _Exact(target), SamplingSettings(temperature=0.5)),  # type: ignore[arg-type,return-value]
    ]
    report = run_suite("x", cases, target, PROMPT, new_tokens=3, n=30, seed=0)
    assert [c["verdict"] for c in report["cases"]] == ["untested", "pass"]
    assert report["verdict"] == "invalid"


def test_impossible_samples_fail_a_one_bin_suite(pair: Pair) -> None:
    """A proven failure is reported as a failure, whatever the number of samples."""
    target, _ = pair
    cases = [Case("ignores-topk", lambda: _always_zero, SamplingSettings(top_k=4))]
    report = run_suite("x", cases, target, PROMPT, new_tokens=3, n=20, seed=0)
    assert report["cases"][0]["gof"]["df"] == 0
    assert report["verdict"] == "fail" and report["invalid_reasons"] == []
    cases.append(Case("zero", lambda: _always_zero, SamplingSettings()))
    both = run_suite("x", cases, target, PROMPT, new_tokens=3, n=4, seed=0)
    assert [c["verdict"] for c in both["cases"]] == ["fail", "untested"]
    assert both["verdict"] == "fail" and both["untested"] == ["zero"]


def test_a_single_possible_continuation_can_pass(pair: Pair) -> None:
    """With top_k=1 any wrong token is impossible, so one bin is a complete check."""
    target, _ = pair
    cases = [Case("topk1", lambda: _Exact(target), SamplingSettings(top_k=1))]  # type: ignore[arg-type,return-value]
    report = run_suite("x", cases, target, PROMPT, new_tokens=3, n=20, seed=0)
    assert report["verdict"] == "pass" and report["cases"][0]["delta"] is None


def test_delta_uses_the_strictest_threshold_of_each_family(pair: Pair) -> None:
    """Delta is computed at alpha over the family size, and pooled_prob is the last bin."""
    from flashspec.conformance import detectable_tv

    target, _ = pair
    plain = SamplingSettings()
    cases = [
        Case("control", lambda: _Exact(target), plain, control=True),  # type: ignore[arg-type,return-value]
        Case("test-1", lambda: _Exact(target), plain),  # type: ignore[arg-type,return-value]
        Case("test-2", lambda: _Exact(target), plain),  # type: ignore[arg-type,return-value]
        Case("test-3", lambda: _Exact(target), plain),  # type: ignore[arg-type,return-value]
        Case("must-fail", lambda: _always_zero, plain, must_fail=True),
    ]
    report = run_suite("x", cases, target, PROMPT, new_tokens=2, n=2000, seed=0, alpha=0.01)
    assert report["verdict"] == "pass"
    for record, tests in zip(report["cases"], (1, 3, 3, 3, 3), strict=True):
        assert record["delta"] == detectable_tv(record["gof"]["df"], 2000, 0.01 / tests)
        assert record["pooled_prob"] == record["gof"]["bin_probs"][-1] > 0


@pytest.mark.parametrize("alpha", [-0.1, 0.0, 1.0])
def test_alpha_outside_the_unit_interval_is_refused(pair: Pair, alpha: float) -> None:
    """A bad alpha raises instead of searching for a threshold that does not exist."""
    with pytest.raises(ValueError, match="alpha"):
        run_suite("x", [], pair[0], PROMPT, new_tokens=1, n=10, seed=0, alpha=alpha)


def test_false_alarm_docs_match_the_stored_simulation() -> None:
    """The table is what the script renders from the stored result."""
    from scripts.conformance_report import (
        FALSE_ALARMS_BEGIN,
        FALSE_ALARMS_END,
        render_false_alarms,
    )

    text = (Path(__file__).parents[2] / "docs" / "conformance.md").read_text(encoding="utf-8")
    block = text.split(FALSE_ALARMS_BEGIN)[1].split(FALSE_ALARMS_END)[0]
    assert block == render_false_alarms(), "run: python scripts/conformance_report.py"


def test_vllm_docs_name_a_patched_vllm() -> None:
    """Only runs on a patched vLLM are marked, so their results are not read as the release's."""
    from scripts.conformance_report import render_vllm

    runs = [x for x in render_vllm().splitlines() if x.startswith("**`conformance_vllm_")]
    patched = [x.split("`")[1] for x in runs if "(patched), torch" in x]
    assert patched == ["conformance_vllm_3", "conformance_vllm_3a", "conformance_vllm_4"]
    assert len(runs) > len(patched)


def test_vllm_docs_compare_draft_counts_with_the_prediction() -> None:
    """The run that states predicted draft counts lists every test method with its difference."""
    import yaml

    from scripts.conformance_report import ROOT, render_vllm

    config = yaml.safe_load((ROOT / "benchmarks/configs/conformance_vllm_4.yaml").read_text())
    block = render_vllm().split("**`conformance_vllm_4` on")[1].split("\n\nAccepted drafts are")[0]
    table = block.split("largest difference from the prediction")[1].splitlines()[2:]
    rows = {x.split("`")[1]: x.split(" | ")[5] for x in table}
    methods = {k for k, v in config["methods"].items() if v["family"] == "test"}
    assert set(rows) == methods
    stated = {k: float(v) for k, v in rows.items() if v != "none stated"}
    assert set(stated) == set(config["expected_accept"]) == methods - {"plain"}
    assert max(stated.values()) <= config["accept_tolerance"]


def test_vllm_report_shows_graph_use() -> None:
    """Batches are summed over a method's cases; a method without any must not break the page."""
    from scripts.conformance_report import _vllm_methods

    batches = {
        "close/plain/seeded/T1": {"FULL": 5, "PIECEWISE": 2, "NONE": 1, "no_batch": 9},
        "close/plain/seeded/freq1": {"FULL": 1, "PIECEWISE": 0, "NONE": 0},
        "close/ngram/seeded/T1": {"no_batch": 2},
    }
    counters = {
        name: {"accepted_tokens_per_pos": [4, 2], "batches_by_graph_mode": modes}
        for name, modes in batches.items()
    }
    config = {
        "engine": {"num_speculative_tokens": 2},
        "methods": {"plain": {"spec": None}, "ngram": {"spec": {"method": "ngram"}}},
        "min_graph_share": {"any": 0.99},
    }
    tests = [{"name": n, "verdict": "pass", "gof": {"p_value": 0.5}} for n in batches]
    report = {"meta": {"n": 10}, "spec_counters": counters}
    rows = [x for x in _vllm_methods(report, config, tests) if x.startswith("| `")]
    assert rows[0].endswith("| no drafts | 88.88% | 6 / 2 / 1 |")
    assert rows[1].endswith("| 0.4 / 0.2 | none recorded | 0 / 0 / 0 |")
    config.update(accept_tolerance=0.03, expected_accept={"ngram": {"T1": [0.39, 0.22]}})
    rows = [x for x in _vllm_methods(report, config, tests) if x.startswith("| `")]
    assert rows[0].endswith("| no drafts | none stated | 88.88% | 6 / 2 / 1 |")
    assert rows[1].endswith("| 0.4 / 0.2 | 0.02 | none recorded | 0 / 0 / 0 |")

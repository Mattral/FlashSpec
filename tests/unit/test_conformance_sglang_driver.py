"""Tests for scripts/conformance_sglang.py without SGLang: plan, known-issue rule, full runs."""

from __future__ import annotations

import json
import random
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from transformers import AutoModelForCausalLM

from flashspec.conformance import (
    OracleSpec,
    SamplingSettings,
    build_oracle_pair,
    detectable_tv,
    exact_continuations,
)
from flashspec.conformance.stats import chi_square_sf, holm
from scripts import conformance_sglang as drv

CONFIG = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "configs" / "conformance_sglang_1b.yaml"
)
RULE = {
    "issue": "x#1",
    "method": "ngram-default",
    "comparison_method": "ngram-2",
    "p_min": 0.001,
    "min_z": 5.0,
}
FITS, NOT = {"p_reference": 0.4, "p_predicted": 0.0}, {"p_reference": 0.0, "p_predicted": 0.0}
PADDED = {"p_reference": 0.0, "p_predicted": 0.4}


def _config() -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load(CONFIG.read_text())
    return config


@pytest.mark.parametrize("name", ["conformance_sglang_1b", "conformance_sglang_1c"])
def test_config_states_the_cases_and_deltas_it_builds(name: str) -> None:
    """Case counts, unique names, primary cases and deltas agree with the config."""
    config = yaml.safe_load(CONFIG.with_name(f"{name}.yaml").read_text())
    plan = drv.build_plan(config, list(config["methods"]), list(config["settings"]))
    assert dict(Counter(c["family"] for c in plan)) == config["expected_cases"]
    names = [c["name"] for c in plan]
    assert len(set(names)) == len(names)
    # SGLang refuses min_p on a speculative engine; without speculation it is a control.
    assert {c["method"] for c in plan if c["setting"] == "minp0.12"} <= {"plain"}
    rule = config["known_issue"]
    assert {rule["method"], rule["comparison_method"]} <= set(config["methods"])
    stats = config["statistics"]
    assert set(stats["delta_per_setting"]) == set(config["settings"])
    alpha = stats["alpha_familywise"] / config["expected_cases"]["test"]
    for setting, row in stats["delta_per_setting"].items():
        delta = detectable_tv(row["bins"] - 1, stats["n_per_case"], alpha)
        assert (delta is None) == (row["delta"] is None), setting
        if delta is not None:
            assert delta == pytest.approx(row["delta"], abs=6e-5), setting


def test_the_follow_up_repeats_the_failing_cases_under_the_same_rule() -> None:
    """1c changes the engine, not the question: same oracle, probe, rule and engine arguments."""
    old = _config()
    new = yaml.safe_load(CONFIG.with_name("conformance_sglang_1c.yaml").read_text())
    for key in ("oracle", "known_issue", "decision_rule", "greedy_check", "cold_group"):
        assert new[key] == old[key], key
    assert {k: v for k, v in new["engine"].items() if k != "patch"} == old["engine"]
    cases = [
        {c["name"] for c in drv.build_plan(x, ["ngram-default"], list(x["settings"]))}
        for x in (old, new)
    ]
    assert cases[1] == {n for n in cases[0] if "/cold/" in n and not n.endswith("topp0.01")}


def test_the_driver_refuses_an_engine_the_config_does_not_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A patched config needs the patched image, and the other way round."""
    monkeypatch.setitem(sys.modules, "sglang", _FakeSglang(False))
    for name, patch in (("conformance_sglang_1c", None), ("conformance_sglang_1b", "x")):
        monkeypatch.delenv("SGLANG_PATCH", raising=False)
        if patch:
            monkeypatch.setenv("SGLANG_PATCH", patch)
        config = str(CONFIG.with_name(f"{name}.yaml"))
        monkeypatch.setattr(sys, "argv", ["x", "--config", config, "--out", str(tmp_path / "o")])
        with pytest.raises(SystemExit, match="SGLang patch"):
            drv.main()


def _suite(verdicts: dict[str, str]) -> dict[str, Any]:
    return {
        "cases": [{"name": k, "status": "ran", "verdict": v} for k, v in verdicts.items()],
        "failures": [k for k, v in verdicts.items() if v == "fail"],
        "plan": {"cases": list(verdicts)},
        "invalid_reasons": [],
    }


NG, NG2 = "c/ngram-default/cold/seeded/T1", "c/ngram-2/cold/seeded/T1"
CHAIN = "c/draft-chain/warm/seeded/T1"


@pytest.mark.parametrize(
    ("failing", "z", "default", "two", "outcome", "verdict"),
    [
        ([NG], {NG: 9}, PADDED, FITS, "reproduced", "KNOWN_BUG_REPRODUCTION"),
        ([], {}, FITS, FITS, "not_reproduced", "NO_DEVIATION_DETECTED"),
        # wrong in some other way, a broken comparison, or no probe: not a confirmation
        ([NG], {NG: 9}, NOT, FITS, "unclear", "FINDING"),
        ([NG], {NG: 9}, PADDED, NOT, "unclear", "FINDING"),
        ([NG], {NG: 9}, None, FITS, "unclear", "FINDING"),
        (
            [],
            {},
            {"p_reference": 0.4, "p_predicted": 0.4},
            FITS,
            "unclear",
            "NO_DEVIATION_DETECTED",
        ),
        # reproduced, but a case fails without the excess, or another engine fails
        ([NG], {NG: -9}, PADDED, FITS, "reproduced", "FINDING"),
        ([NG, CHAIN], {NG: 9, CHAIN: 9}, PADDED, FITS, "reproduced", "FINDING"),
    ],
)
def test_known_issue_rule(
    failing: list[str],
    z: dict[str, float],
    default: dict[str, float] | None,
    two: dict[str, float],
    outcome: str,
    verdict: str,
) -> None:
    """Only the pre-registered pattern counts, and it excuses only the cases it explains."""
    suite = _suite({k: "fail" if k in failing else "pass" for k in (NG, NG2, CHAIN)})
    probes = {"ngram-2": two, **({"ngram-default": default} if default else {})}
    issue = drv.known_issue(RULE, suite, z, probes)
    assert issue["outcome"] == outcome
    decision = drv.shared.decide(suite, [], {}, set(), frozen=True)
    final = drv.final_decision(decision, issue)
    assert final["verdict"] == verdict
    if CHAIN in failing:
        assert final["new_findings"] == [CHAIN]


def test_an_invalid_run_stays_invalid() -> None:
    """A reproduction inside an invalid run is not reported as one."""
    suite = _suite({NG: "fail", NG2: "pass"})
    suite["invalid_reasons"] = ["a control failed"]
    decision = drv.shared.decide(suite, [], {}, set(), frozen=True)
    issue = drv.known_issue(RULE, suite, {NG: 9}, {"ngram-default": PADDED, "ngram-2": FITS})
    assert drv.final_decision(decision, issue)["verdict"] == "INVALID"


def _kernel_draw(target: dict[int, float], children: list[int], rng: random.Random) -> int:
    """SGLang's TreeSpeculativeSamplingTargetOnly for one level, in plain Python."""
    coin, total, tried = rng.random(), 0.0, set()
    for token in children:
        total += target.get(token, 0.0)
        if target.get(token, 0.0) > 0 and coin < total:
            return token
        tried.add(token)
    rest = {t: p for t, p in target.items() if t not in tried}
    return rng.choices(list(rest), list(rest.values()))[0]


def test_the_padding_prediction_matches_the_kernels_loop() -> None:
    """padded_pairs is the exact law of the kernel's accept loop on the configured trees."""
    trees = _config()["known_issue"]["trees"]
    seconds = {
        0: {0: 0.05, 3: 0.3, 5: 0.4, 6: 0.25},
        3: {0: 0.15, 7: 0.5, 5: 0.35},
        9: {0: 0.04, 1: 0.5, 2: 0.46},
        10: {0: 0.2, 1: 0.8},
        12: {1: 1.0},
    }
    pairs = {(a, b): p / len(seconds) for a, row in seconds.items() for b, p in row.items()}
    predicted = drv.padded_pairs(pairs, trees)
    assert sum(predicted.values()) == pytest.approx(1.0)
    assert predicted[(10, 0)] == pytest.approx(0.2) and (10, 1) not in predicted
    rng = random.Random(0)
    samples = []
    for i in range(40000):
        a = list(seconds)[i % len(seconds)]
        tree = trees.get(a, trees["default"])
        children = ([tree["child"]] if tree["child"] is not None else []) + [0] * tree["pads"]
        samples.append((a, _kernel_draw(seconds[a], children, rng)))
    result = drv.probe_result(samples, pairs, predicted)
    assert result["p_predicted"] > 0.001 and result["p_reference"] < 1e-12
    single = [(a, _kernel_draw(seconds[a], [0], rng)) for a, _ in samples]
    assert drv.probe_result(single, pairs, predicted)["p_reference"] > 0.001


@pytest.mark.skipif(
    torch.backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
def test_the_stored_verdicts_hold_under_the_corrected_reference(tmp_path: Path) -> None:
    """The stored runs' reference had rounded rotary frequencies; re-score their counts.

    Same bins as in the run, probabilities from the reference the driver builds now.
    """
    oracle = _config()["oracle"]
    target, _ = build_oracle_pair(
        OracleSpec(hidden_size=256, intermediate_size=512, seed=oracle["seed"])
    )
    target = target.to(torch.float16)
    target.save_pretrained(tmp_path)
    cast = target.float().eval()
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    prompt = torch.tensor(drv.DEFAULT_PROMPT)
    n = _config()["statistics"]["n_per_case"]
    bins: dict[str, list[float]] = {}
    for name, kwargs in _config()["settings"].items():
        settings = SamplingSettings(**kwargs)
        used, right = (exact_continuations(m, prompt, 4, settings, None) for m in (cast, loaded))
        assert used.keys() == right.keys()
        assert 0 < sum(abs(p - right[c]) for c, p in used.items()) / 2 < 1e-4 or len(used) == 1
        binning = drv.make_binning(used, n)
        bins[name] = [0.0] * len(binning.probs)
        for c, p in right.items():
            bins[name][binning.bin_of(c)] += p
    for run in ("a10g-main/20261222T143042Z", "a10g-1c/20261222T170021Z"):
        path = CONFIG.parents[1] / "results" / "conformance_sglang" / run / "report.json"
        cases = json.loads(path.read_text())["suite"]["cases"]
        p_values = {}
        for case in cases:
            expected = [n * p for p in bins[case["name"].rsplit("/", 1)[1]]]
            observed = case["gof"]["observed"]
            stat = sum((o - e) ** 2 / e for o, e in zip(observed, expected, strict=True))
            p_values[case["name"]] = chi_square_sf(stat, len(expected) - 1)
        for control in (True, False):
            family = [c for c in cases if c["control"] == control and not c["must_fail"]]
            rejected = holm([p_values[c["name"]] for c in family], 0.01)
            assert rejected == [c["verdict"] == "fail" for c in family]
        assert all(p_values[c["name"]] < 1e-4 for c in cases if c["must_fail"])


def test_excess_z_and_marginal() -> None:
    """The z-score is signed, and the marginal sums over the other positions."""
    assert drv.excess_z(60, 100, 0.5) == pytest.approx(2.0)
    assert drv.excess_z(40, 100, 0.5) == pytest.approx(-2.0)
    assert drv.excess_z(100, 100, 1.0) == 0.0
    exact = {(0, 1): 0.2, (1, 0): 0.3, (0, 0): 0.5}
    assert drv.marginal(exact, 1, 0) == pytest.approx(0.7)
    assert drv.marginal(exact, 2, 0) == pytest.approx(0.8)


class _FakeSglang(types.ModuleType):
    """A stand-in for ``sglang`` whose engines sample from the exact distribution.

    ``padded`` adds the reported bug: after a flush, the first two tokens of the
    12-node n-gram engine follow ``padded_pairs``.
    """

    def __init__(self, padded: bool) -> None:
        super().__init__("sglang")
        self.__version__ = "1.0.1"
        self.live = 0
        self.built: list[dict[str, Any]] = []
        self.requests: list[Counter[Any]] = []  # per engine: sampled 4-token requests by setting
        module = self

        class Engine:
            def __init__(self, model_path: str, random_seed: int, **kwargs: Any) -> None:  # noqa: ANN401
                assert module.live == 0, "two engines alive at once"
                module.live += 1
                module.built.append({"seed": random_seed, "model_path": model_path, **kwargs})
                module.requests.append(Counter())
                self.requests = module.requests[-1]
                self.kwargs = kwargs
                self.server_args = types.SimpleNamespace(
                    speculative_algorithm=kwargs.get("speculative_algorithm")
                )
                self.target = AutoModelForCausalLM.from_pretrained(model_path).float().eval()
                # Offset by 1: at offset 0 one correct control lands below its 0.0025 cutoff. Over
                # 400 other streams that happened in 0.5% of draws, so it is chance, not bias.
                self.gen = torch.Generator().manual_seed(random_seed + 1)
                self.cold = False
                self.memo: dict[Any, Any] = {}

            def shutdown(self) -> None:
                module.live -= 1

            def flush_cache(self) -> types.SimpleNamespace:
                self.cold = True
                return types.SimpleNamespace(success=True)

            def _dist(self, ids: tuple[int, ...], p: dict[str, Any]) -> Any:  # noqa: ANN401
                bug = padded and self.cold and self.kwargs.get("speculative_algorithm") == "NGRAM"
                bug = bug and "speculative_num_draft_tokens" not in self.kwargs
                lossy = "speculative_accept_threshold_acc" in self.kwargs
                setting = SamplingSettings(
                    temperature=p["temperature"],
                    top_k=None if p["top_k"] == -1 else p["top_k"],
                    min_p=p["min_p"] or None,
                )
                key = (ids, setting, bug, p["max_new_tokens"])
                if key not in self.memo:
                    exact = exact_continuations(
                        self.target, torch.tensor(ids), p["max_new_tokens"], setting, None
                    )
                    if lossy:  # some other distribution
                        exact = {k: v**2 for k, v in exact.items()}
                    if bug:
                        exact = _pad(exact)
                    self.memo[key] = (list(exact), torch.tensor(list(exact.values())))
                return self.memo[key]

            def generate(
                self, *, input_ids: list[list[int]], sampling_params: list[dict[str, Any]]
            ) -> list[dict[str, Any]]:
                if sampling_params[0]["temperature"] == 0:
                    n_new = sampling_params[0]["max_new_tokens"]
                    path, _ = drv.shared.greedy_path(self.target, input_ids[0], n_new)
                    return [{"output_ids": path, "meta_info": {}}]
                if sampling_params[0]["min_p"] and self.server_args.speculative_algorithm:
                    raise ValueError(
                        "min_p is not supported with speculative decoding"
                    )  # as SGLang
                if sampling_params[0]["max_new_tokens"] == 4:
                    self.requests.update(
                        (p["top_k"], p["min_p"], p["sampling_seed"] is not None)
                        for p in sampling_params
                    )
                conts, probs = self._dist(tuple(input_ids[0]), sampling_params[0])
                picks = torch.multinomial(probs, len(input_ids), True, generator=self.gen)
                spec = "speculative_algorithm" in self.kwargs
                info = {"spec_num_proposed_drafts": 11, "spec_verify_ct": 1} if spec else {}
                return [{"output_ids": list(conts[i]), "meta_info": info} for i in picks.tolist()]

        self.Engine = Engine


def _pad(exact: dict[tuple[int, ...], float]) -> dict[tuple[int, ...], float]:
    pairs: dict[tuple[int, ...], float] = {}
    for ids, p in exact.items():
        pairs[ids[:2]] = pairs.get(ids[:2], 0.0) + p
    new = drv.padded_pairs(pairs, _config()["known_issue"]["trees"])
    return {ids: p * new.get(ids[:2], 0.0) / pairs[ids[:2]] for ids, p in exact.items()}


@pytest.mark.skipif(
    torch.backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
@pytest.mark.parametrize(
    ("padded", "verdict", "outcome"),
    [
        (False, "NO_DEVIATION_DETECTED", "not_reproduced"),
        (True, "KNOWN_BUG_REPRODUCTION", "reproduced"),
    ],
)
def test_the_whole_driver_tells_a_correct_engine_from_the_reported_bug(
    padded: bool, verdict: str, outcome: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end with a fake SGLang: engines, counters, greedy checks and the decision."""
    fake = _FakeSglang(padded)
    monkeypatch.setitem(sys.modules, "sglang", fake)
    monkeypatch.setenv("FLASHSPEC_COMMIT", "abc123")
    for key, value in _config()["engine"]["env"].items():
        monkeypatch.setenv(key, value)
    argv = ["x", "--config", str(CONFIG), "--out", str(tmp_path), "--n", "3000"]
    monkeypatch.setattr(sys, "argv", [*argv, "--settings", "T1,topk6,minp0.12"])
    drv.main()
    report = json.loads((tmp_path / "report.json").read_text())
    decision = report["decision"]
    assert decision["verdict"] == verdict, decision
    assert decision["known_issue"]["outcome"] == outcome
    assert decision["frozen"] is False and report["meta"]["flashspec_commit"] == "abc123"
    assert decision["cases_planned"] == 36 and len(report["greedy"]) == 7
    assert {m: p["n"] for m, p in report["probes"].items()} == {
        "ngram-default": 2000,
        "ngram-2": 2000,
    }
    assert fake.live == 0 and len(fake.built) == 8
    assert len({b["seed"] for b in fake.built}) == 8
    with_draft = [b for b in fake.built if "speculative_draft_model_path" in b]
    assert [b["speculative_algorithm"] for b in with_draft] == ["STANDALONE"] * 5
    cold = report["counters"]["close/ngram-default/cold/seeded/T1"]
    assert cold["flushes"] == 24 and cold["requests"] == 3000 and cold["draft_tokens"] == 33000
    assert sum(cold["token_counts"][1].values()) == 3000
    warm = report["counters"]["close/ngram-default/warm/seeded/T1"]
    assert warm["flushes"] == 0
    # Every engine gets the config's arguments and its own pair's draft ...
    shared_args = _config()["engine"]["kwargs"]
    assert all({k: b.get(k) for k in shared_args} == shared_args for b in fake.built)
    drafts = [Path(b["speculative_draft_model_path"]).parent.name for b in with_draft]
    assert drafts == ["wide", "close", "wide", "close", "wide"]
    # ... every case its own setting and seed mode ...
    modes = (True, False)
    plain = {(k, m, s): 3000 for k, m in ((-1, 0.0), (6, 0.0), (-1, 0.12)) for s in modes}
    assert fake.requests[0] == plain
    assert fake.requests[1] == {(k, 0.0, s): 6000 for k in (-1, 6) for s in modes}  # cold, warm
    # ... and the reference uses the rounded weights the engine was given.
    served = AutoModelForCausalLM.from_pretrained(fake.built[0]["model_path"])
    assert served.dtype == torch.float16
    exact = exact_continuations(
        served.float().eval(), torch.tensor(drv.DEFAULT_PROMPT), 4, SamplingSettings(), None
    )
    assert report["marginals"]["T1"] == pytest.approx(drv.marginal(exact, 2, 0), abs=1e-12)


@pytest.mark.skipif(
    torch.backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
def test_a_run_without_its_greedy_checks_gets_no_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver stops before a decision when a planned greedy check did not run."""
    monkeypatch.setitem(sys.modules, "sglang", _FakeSglang(False))
    for key, value in _config()["engine"]["env"].items():
        monkeypatch.setenv(key, value)

    class NoChecks(drv.Engines):
        def __init__(self, config: Any, dirs: Any, seeds: Any, on_build: Any) -> None:  # noqa: ANN401
            super().__init__(config, dirs, seeds, lambda *_: None)

    monkeypatch.setattr(drv, "Engines", NoChecks)
    argv = ["x", "--config", str(CONFIG), "--out", str(tmp_path), "--n", "50"]
    monkeypatch.setattr(sys, "argv", [*argv, "--settings", "T1", "--methods", "plain"])
    with pytest.raises(SystemExit, match="greedy checks missing"):
        drv.main()
    assert "decision" not in json.loads((tmp_path / "report.json").read_text())


def test_the_guides_example_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The SGLang example in docs/conformance.md runs as written, on the fake engine."""
    doc = (CONFIG.parents[2] / "docs" / "conformance.md").read_text()
    guide = doc[doc.index("`sglang_engine(engine)` adapts") :]
    code = guide.split("```python\n", 1)[1].split("```", 1)[0]
    monkeypatch.setitem(sys.modules, "sglang", _FakeSglang(False))
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "example", "exec"), {"__name__": "__main__"})  # noqa: S102
    assert capsys.readouterr().out.startswith("pass ")

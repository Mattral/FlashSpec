"""conformance_vllm_4: the scale reaches vLLM, the mistakes are real, the predictions hold."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from flashspec.conformance.engines import VLLM_SEED_STRIDE, vllm_engine
from scripts import conformance_vllm as drv
from scripts.draft_temperature_effect import effects, output_law, verified
from scripts.vllm_mistakes import EXTENSION, WrongDraftTemperature
from tests.unit.test_conformance_vllm_driver import _FakeLLM, _install_fake_vllm

CONFIG = Path(__file__).resolve().parents[2] / "benchmarks" / "configs" / "conformance_vllm_4.yaml"


def _config() -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load(CONFIG.read_text())
    return config


class _Speculator:
    def propose(self, batch: str, temperature: torch.Tensor, seeds: int = 0) -> tuple[Any, ...]:
        return batch, temperature.tolist(), seeds


def _worker(scaled: bool = True) -> WrongDraftTemperature:
    """Return a worker whose two request slots have temperatures 1 and 2 and scale 0.5."""
    worker = WrongDraftTemperature()
    own = types.SimpleNamespace(gpu=torch.tensor([1.0, 2.0]))
    draft = types.SimpleNamespace(gpu=torch.tensor([0.5, 1.0])) if scaled else own
    states = types.SimpleNamespace(temperature=own, draft_temperature=draft)
    worker.model_runner = types.SimpleNamespace(
        sampler=types.SimpleNamespace(sampling_states=states), speculator=_Speculator()
    )
    return worker


@pytest.mark.parametrize(("kind", "seen"), [("target", [1.0, 2.0]), ("next_slot", [1.0, 0.5])])
def test_a_mistake_changes_only_the_temperature_of_the_drafts(kind: str, seen: list[float]) -> None:
    """``propose`` gets the wrong temperature; the sampler's own state stays right."""
    worker = _worker()
    states = worker.model_runner.sampler.sampling_states
    right = states.draft_temperature.gpu
    assert worker.model_runner.speculator.propose("b", right, 7) == ("b", [0.5, 1.0], 7)
    assert worker.draft_at_wrong_temperature(kind) == kind
    assert worker.model_runner.speculator.propose("b", right, seeds=7) == ("b", seen, 7)
    assert states.draft_temperature.gpu.tolist() == [0.5, 1.0]
    states.temperature.gpu, states.draft_temperature.gpu = torch.ones(2), torch.tensor([0.5, 0.25])
    after = {"target": [1.0, 1.0], "next_slot": [0.25, 0.5]}[kind]  # vLLM swaps the buffers
    assert worker.model_runner.speculator.propose("b", right)[1] == after


def test_a_mistake_without_effect_is_refused() -> None:
    """Without a scale vLLM has one temperature, so the control would test nothing."""
    with pytest.raises(RuntimeError, match="does nothing"):
        _worker(scaled=False).draft_at_wrong_temperature("target")
    with pytest.raises(ValueError, match="unknown mistake"):
        _worker().draft_at_wrong_temperature("other")


def test_verification_is_exact_only_with_the_temperature_of_the_draws() -> None:
    """One step worked out by hand: p = (0.5, 0.5), drafts (0.8, 0.2) or taken for (0.6, 0.4)."""
    p, drawn = torch.tensor([[0.5, 0.5]]).double(), torch.tensor([[0.8, 0.2]]).double()
    out, rate = verified(p, drawn, drawn)
    assert out[0].tolist() == pytest.approx([0.5, 0.5]) and float(rate) == pytest.approx(0.7)
    out, rate = verified(p, drawn, torch.tensor([[0.6, 0.4]]).double())
    # 0.8 * 5/6 = 2/3 stays on the first token, the rest goes to the second one
    assert out[0].tolist() == pytest.approx([2 / 3, 1 / 3]) and float(rate) == pytest.approx(
        2 / 3 + 0.2
    )


def test_the_law_of_two_tokens_worked_out_by_hand() -> None:
    """The first token is plain; the second follows the rule above after every prefix."""
    p, draft = torch.tensor([0.5, 0.5]).double(), torch.tensor([0.8, 0.2]).double().log()

    def logits(prefixes: tuple[Any, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        return p.repeat(len(prefixes), 1), draft.repeat(len(prefixes), 1)

    law, rates = output_law(logits, 2, 1.0, 1.0)
    assert list(law.values()) == pytest.approx([0.25] * 4) and rates == pytest.approx([0.7])
    law, _ = output_law(logits, 2, 1.0, 2.0)  # taken for sqrt(0.8) : sqrt(0.2) = (2/3, 1/3)
    assert law[(0, 0)] == pytest.approx(0.5 * 0.6) and law[(1, 1)] == pytest.approx(0.5 * 0.4)


@pytest.mark.parametrize(("pair", "setting"), [("close", "combo"), ("wide", "combo")])
def test_the_config_states_the_effects_the_script_computes(pair: str, setting: str) -> None:
    """predicted_effect equals a fresh computation, and the floors stay below the predictions."""
    config = _config()
    stated = config["statistics"]["predicted_effect"][pair][setting]
    got = effects(config, pair, setting, list(stated))
    assert {s: {k: row[k] for k in ("target", "reverse")} for s, row in got.items()} == stated
    scales = [2.0] if pair == "wide" else list(stated)
    for scale in scales:
        first, reached = got[scale]["accept"], 1.0
        for rate, floor in zip(first, config["min_accept_share"][pair], strict=True):
            reached *= rate
            assert floor < 0.9 * reached


def test_the_tested_cases_can_show_the_mistake() -> None:
    """Every scaled test case has a predicted effect of at least twice its delta."""
    config = _config()
    stats = config["statistics"]
    checked = 0
    for name, method in config["methods"].items():
        scale = (method["spec"] or {}).get("draft_temperature_scale")
        if not scale:
            continue
        for setting in method.get("settings", config["settings"]):
            effect = stats["predicted_effect"][method["pairs"][0]][setting][scale]
            assert min(effect.values()) >= 2 * stats["delta_per_setting"][setting]["delta"], name
            checked += 1
    assert checked == 24 + 6  # every test with a scale but "zero", and the must-fail controls


def test_the_mixed_cases_ask_for_other_temperatures() -> None:
    """Companions differ from the case, or reading their slot would change nothing."""
    config = _config()
    for name, method in config["methods"].items():
        assert ("companions" in method) == name.endswith("-mixed")
        used = {config["settings"][s].get("temperature", 1.0) for s in method.get("settings", [])}
        assert not used & {c["temperature"] for c in method.get("companions", [])}


def test_mixed_batches_alternate_and_keep_the_seeds_of_the_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case requests keep their seeds; companions get the next ones; only the case is returned."""
    _install_fake_vllm(monkeypatch, tmp_path)
    calls: list[list[Any]] = []

    class LLM:
        def generate(self, prompts: Any, params: list[Any], use_tqdm: bool) -> list[Any]:  # noqa: ANN401
            calls.append(params)
            token = [int(10 * p.temperature) for p in params]
            return [
                types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[t, t])])
                for t in token
            ]

    inner = vllm_engine(LLM(), requests_per_call=4)
    mixed = drv.Mixed(inner, [{"temperature": 2.0}, {"temperature": 0.0}])
    got = mixed.sample_many(torch.tensor([1, 2]), 2, drv.SamplingSettings(temperature=0.5), 3, 9)
    assert got == [(5, 5)] * 3
    assert [len(c) for c in calls] == [4, 2]
    sent = [p for c in calls for p in c]
    assert [p.temperature for p in sent] == [0.5, 2.0, 0.5, 0.0, 0.5, 2.0]
    base = 9 * VLLM_SEED_STRIDE
    assert [p.seed - base for p in sent] == [0, 3, 1, 4, 2, 5]


@pytest.mark.skipif(
    torch.backends.cpu.get_cpu_capability() != "AVX2",
    reason="the pinned hashes hold under AVX2 dispatch (set ATEN_CPU_CAPABILITY=avx2)",
)
@pytest.mark.parametrize("scale_kept", [True, False])
def test_the_driver_runs_the_mistakes_and_checks_the_scale(
    scale_kept: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end on a fake vLLM: the mistake reaches the worker, a lost scale voids the run."""
    monkeypatch.setattr(drv, "require_patched", lambda root, patch: patch["sha256"]["after"])
    monkeypatch.setattr(_FakeLLM, "keeps_scale", scale_kept)
    methods = "plain-eager,standard-half,standard-half-mixed,target-standard-half"
    args = ("--settings", "T1", "--pairs", "close", "--methods", methods)
    _install_fake_vllm(monkeypatch, tmp_path, *args, config=CONFIG)
    drv.main()
    report = json.loads((tmp_path / "report.json").read_text())
    assert [b.get("worker_extension_cls") for b in _FakeLLM.built] == [None, None, None, EXTENSION]
    scales = [
        (b.get("speculative_config") or {}).get("draft_temperature_scale") for b in _FakeLLM.built
    ]
    assert scales == [None, 0.5, 0.5, 0.5]
    decision = report["decision"]
    if scale_kept:
        assert decision["verdict"] == "NO_DEVIATION_DETECTED", decision
        cases = {c["name"].split("/")[1]: c["verdict"] for c in report["suite"]["cases"]}
        assert cases["target-standard-half"] == "fail"
        assert cases["standard-half-mixed"] == "pass"
    else:
        assert decision["verdict"] == "INVALID"
        assert (
            sum(x.startswith("draft temperature scale") for x in decision["invalid_reasons"]) == 3
        )


def test_a_mistake_is_only_allowed_in_a_must_fail_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tested method can never run with the extension."""
    _install_fake_vllm(monkeypatch, tmp_path, config=CONFIG)
    config = _config()
    config["methods"]["standard-half"]["mistake"] = "target"
    engines = drv.Engines(config, {("close", "standard-half"): 1})
    with pytest.raises(ValueError, match="only a must-fail control"):
        engines.get(tmp_path / "close", "standard-half")

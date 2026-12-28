"""The ``vllm`` and ``sglang`` suites, run from the command line against stand-in engines.

Neither engine is installed in CI. The stand-ins load the oracle the suite saved,
draw every request from the target's exact distribution and count rounds as an
engine with the given options would, so the whole command runs end to end.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import types
import weakref
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM

from flashspec.conformance import (
    Drafting,
    SamplingSettings,
    exact_continuations,
    live,
    sglang_engine,
)
from flashspec.conformance.__main__ import main
from flashspec.conformance.rounds import rounds_law

GREEDY, SAMPLED = "greedy", "probabilistic"


class _Engine:
    """Draws from the target's exact law; ``flaw`` makes one part of it wrong."""

    made: list[types.SimpleNamespace]  # records: a list of engines would keep them alive
    alive: weakref.WeakSet[_Engine]
    flaw = ""
    seed: int
    kwargs: dict[str, Any]
    calls: list[int]

    def __init__(self, target: str, draft: str | None, lossy: bool, plan: dict[str, Any]) -> None:  # noqa: ANN401
        gc.collect()
        assert not list(self.alive), "the previous engine is still in memory"
        self.alive.add(self)
        self.target = AutoModelForCausalLM.from_pretrained(target, dtype=torch.float32).eval()
        dtype = json.loads((Path(target) / "config.json").read_text())["dtype"]
        self.record = types.SimpleNamespace(
            seed=self.seed, kwargs=self.kwargs, calls=self.calls, dtype=dtype
        )
        self.made.append(self.record)
        self.draft = draft and AutoModelForCausalLM.from_pretrained(draft, dtype=torch.float32)
        self.lossy, self.plan = lossy, plan
        self.rounds = self.accepted = 0
        self.generator = torch.Generator().manual_seed(len(self.made))

    def draw(
        self,
        ids: list[int],
        length: int,
        settings: SamplingSettings,
        n: int,
        temperature: float,
        stop: list[int] | None,
    ) -> list[tuple[list[int], int]]:
        """Return ``n`` continuations and the rounds each took."""
        prompt, eos = torch.tensor(ids), stop[0] if stop else None
        exact = exact_continuations(self.target, prompt, length, settings, eos)
        probs = torch.tensor(list(exact.values()))
        if self.lossy or (self.draft and self.flaw == "output"):
            probs = probs**2
        picks = torch.multinomial(probs, n, replacement=True, generator=self.generator).tolist()
        rounds = [0] * n
        if self.draft:
            draft_settings = (
                SamplingSettings(temperature=temperature) if self.plan["bare"] else settings
            )
            plan = Drafting(
                self.draft,
                self.plan["tokens"],
                draft_settings,
                greedy=self.plan["greedy"],
                first_token_alone=True,
            )
            law = torch.tensor(rounds_law(self.target, prompt, length, settings, plan, eos))
            rounds = torch.multinomial(law, n, replacement=True, generator=self.generator).tolist()
            if self.flaw == "rounds":  # one draft in five that should be kept is rejected
                rejected = torch.rand(n, generator=self.generator) < 0.2
                rounds = [length - 1 if no else r for r, no in zip(rounds, rejected, strict=True)]
        elif self.plan:  # n-gram drafts: some accepted
            rounds = [length - 2] * n
        self.rounds += sum(rounds)
        self.accepted += sum(length - 1 - r for r in rounds if r)
        return [(list(list(exact)[i]), r) for i, r in zip(picks, rounds, strict=True)]


class _LLM(_Engine):
    def __init__(self, model: str, seed: int, **kwargs: Any) -> None:  # noqa: ANN401
        self.seed, self.kwargs, self.calls = seed, kwargs, []
        config = kwargs.get("speculative_config") or {}
        plan = {
            "tokens": config.get("num_speculative_tokens"),
            "greedy": config.get("draft_sample_method", GREEDY) == GREEDY,
            "bare": True,
        }
        lossy = config.get("rejection_sample_method") == "fly"
        super().__init__(model, config.get("model"), lossy, plan if config else {})

    def get_metrics(self) -> list[Any]:
        assert self.kwargs["disable_log_stats"] is False, "Stat logging disabled"
        values = {"num_drafts": self.rounds, "num_accepted_tokens": self.accepted}
        return [
            types.SimpleNamespace(name=f"vllm:spec_decode_{k}", value=v) for k, v in values.items()
        ]

    def generate(self, prompts: list[Any], params: list[Any], use_tqdm: bool = True) -> list[Any]:
        p = params[0]
        settings = SamplingSettings(
            temperature=p.temperature,
            top_k=p.top_k or None,
            top_p=None if p.top_p == 1.0 else p.top_p,
            min_p=p.min_p or None,
            repetition_penalty=None if p.repetition_penalty == 1.0 else p.repetition_penalty,
        )
        ids = prompts[0].prompt_token_ids
        drawn = self.draw(ids, p.max_tokens, settings, len(params), p.temperature, p.stop_token_ids)
        return [
            types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=tokens)])
            for tokens, _ in drawn
        ]


class _SglangEngine(_Engine):
    def __init__(self, model_path: str, random_seed: int, **kwargs: Any) -> None:  # noqa: ANN401
        self.seed, self.kwargs, self.calls = random_seed, kwargs, []  # -1 flush, -2 shutdown
        self.server_args = types.SimpleNamespace(
            speculative_algorithm=kwargs.get("speculative_algorithm")
        )
        plan = {"tokens": kwargs.get("speculative_num_steps"), "greedy": True, "bare": False}
        super().__init__(
            model_path,
            kwargs.get("speculative_draft_model_path"),
            "speculative_accept_threshold_acc" in kwargs,
            plan if self.server_args.speculative_algorithm else {},
        )

    def shutdown(self) -> None:
        self.calls.append(-2)

    def flush_cache(self) -> Any:  # noqa: ANN401
        self.calls.append(-1)
        return types.SimpleNamespace(success=True)

    def generate(self, *, input_ids: list[Any], sampling_params: list[Any]) -> list[Any]:
        self.calls.append(len(input_ids))
        p = sampling_params[0]
        settings = SamplingSettings(
            temperature=p["temperature"],
            top_k=None if p["top_k"] == -1 else p["top_k"],
            top_p=None if p["top_p"] == 1.0 else p["top_p"],
            min_p=p["min_p"] or None,
        )
        length = p["max_new_tokens"]
        stop = p["stop_token_ids"]
        drawn = self.draw(input_ids[0], length, settings, len(input_ids), p["temperature"], stop)
        return [
            {
                "output_ids": tokens,
                "meta_info": {
                    "spec_verify_ct": r,
                    "spec_num_correct_drafts": length - 1 - r if r else 0,
                },
            }
            for tokens, r in drawn
        ]


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch) -> type[_Engine]:
    """Install stand-ins for both packages; engines made are listed on the class."""
    vllm, inputs = types.ModuleType("vllm"), types.ModuleType("vllm.inputs")
    vllm.LLM = _LLM  # type: ignore[attr-defined]
    vllm.SamplingParams = types.SimpleNamespace  # type: ignore[attr-defined]
    vllm.inputs = inputs  # type: ignore[attr-defined]
    inputs.TokensPrompt = types.SimpleNamespace  # type: ignore[attr-defined]
    sglang = types.ModuleType("sglang")
    sglang.Engine = _SglangEngine  # type: ignore[attr-defined]
    for name, module in {"vllm": vllm, "vllm.inputs": inputs, "sglang": sglang}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(live, "version", lambda package: "9.9")
    for name in ("SGLANG_ENABLE_COLOCATED_BATCH_GEN", "VLLM_WORKER_MULTIPROC_METHOD"):
        monkeypatch.setenv(name, "")  # both suites set theirs; this undoes it after the test
        monkeypatch.delenv(name)
    monkeypatch.setattr(_Engine, "made", [], raising=False)
    monkeypatch.setattr(_Engine, "alive", weakref.WeakSet(), raising=False)
    return _Engine


Run = Callable[..., tuple[int, dict[str, Any]]]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    """Run the command and return its exit code and its report.

    Three new tokens are 16 times faster to enumerate than the suites' default of four.
    """

    def go(*arguments: str) -> tuple[int, dict[str, Any]]:
        out = tmp_path / "report.json"
        fast = ["--samples", "1500", "--new-tokens", "3", "--threads", "2"]
        code = main(["run", *fast, "--out", str(out), *arguments])
        return code, json.loads(out.read_text())

    return go


@pytest.mark.parametrize("suite", ["vllm", "sglang"])
def test_a_correct_engine_passes_the_whole_suite(
    engines: type[_Engine], run: Run, suite: str
) -> None:
    """Every case runs, the lossy option fails, and one engine lives at a time."""
    code, report = run("--suite", suite, "--engine-arg", "enforce=true")
    cases = {c["name"]: c for c in report["cases"]}
    assert (code, report["verdict"], report["rounds"]["verdict"]) == (0, "pass", "pass")
    assert report["engine"] == {"name": suite, "version": "9.9", "arguments": {"enforce": True}}
    assert cases["draft-lossy-T1"]["verdict"] == "fail"
    assert all(c["status"] == "ran" for c in cases.values())
    modelled = [n for n in cases if n.startswith("draft-") and n[6:11] not in ("block", "lossy")]
    assert len(modelled) == report["rounds"]["tests"] == {"vllm": 10, "sglang": 4}[suite]
    # the drafts are good enough to test both keeping and rejecting them
    laws = [cases[n]["rounds"]["law"] for n in modelled]
    assert all(min(law[1], law[2]) > 0.05 for law in laws)
    # one engine per configuration, each with its own seed and the caller's argument
    assert len(engines.made) == {"vllm": 5, "sglang": 4}[suite]
    assert len({e.seed for e in engines.made}) == len(engines.made)
    assert all(e.kwargs["enforce"] is True for e in engines.made)
    assert {e.dtype for e in engines.made} == {"float32" if suite == "vllm" else "float16"}


def test_sglang_flushes_ngram_drafts_and_shuts_every_engine_down(
    engines: type[_Engine], run: Run
) -> None:
    """The n-gram store starts empty for every group; the other engines keep one call."""
    run("--suite", "sglang", "--samples", "300", "--only", "ngram-T1", "draft-T1")
    calls = {e.kwargs.get("speculative_algorithm"): e.calls for e in engines.made}
    assert calls["NGRAM"] == [-1, 128, -1, 128, -1, 44, -2]
    assert calls["STANDALONE"] == [300, -2]
    assert calls[None][-1] == -2


@pytest.mark.parametrize(
    ("suite", "flaw", "case"),
    [
        ("vllm", "rounds", "draft-greedy-T1"),
        ("vllm", "output", "draft-sampled-T1"),
        ("sglang", "rounds", "draft-T1"),
    ],
)
def test_a_wrong_engine_fails(
    engines: type[_Engine],
    run: Run,
    monkeypatch: pytest.MonkeyPatch,
    suite: str,
    flaw: str,
    case: str,
) -> None:
    """Drafts rejected too often fail only the rounds; wrong outputs do not pass."""
    monkeypatch.setattr(_Engine, "flaw", flaw)
    code, report = run("--suite", suite, "--only", case, "draft-lossy-T1")
    assert code == 1
    if flaw == "rounds":
        assert (report["verdict"], report["rounds"]["failures"]) == ("pass", [case])
    else:
        assert (report["verdict"], report["failures"]) == ("fail", [case])


def test_a_crash_keeps_the_finished_cases_and_closes_the_engine(
    engines: type[_Engine],
    run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An engine that dies in the third case gives exit code 3, not a verdict."""
    generate = _SglangEngine.generate

    def crash(self: _SglangEngine, **kwargs: Any) -> list[Any]:  # noqa: ANN401
        if len(self.calls) == 2:
            raise RuntimeError("engine died")
        return generate(self, **kwargs)

    monkeypatch.setattr(_SglangEngine, "generate", crash)
    code, report = run("--suite", "sglang", "--samples", "100")
    assert code == 3
    assert [c["name"] for c in report["cases"]] == ["control-plain-T1", "control-plain-topk6"]
    assert "verdict" not in report
    assert report["engine"]["name"] == "sglang"
    assert [e.calls for e in engines.made] == [[100, 100, -2]]
    assert "engine died" in (err := capsys.readouterr().err)
    assert "stopped after 2 finished cases" in err


@pytest.mark.parametrize("suite", ["vllm", "sglang"])
def test_eos_reaches_the_engine(engines: type[_Engine], run: Run, suite: str) -> None:
    """With ``--eos`` the engine stops where the reference does."""
    case = {"vllm": "draft-greedy-T1", "sglang": "draft-T1"}[suite]
    code, report = run("--suite", suite, "--eos", "11", "--only", case, "draft-lossy-T1")
    assert (code, report["verdict"], report["rounds"]["verdict"]) == (0, "pass", "pass")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--suite", "vllm", "--engine-arg", "seed=3"], "the vllm suite sets seed itself"),
        (
            ["--suite", "sglang", "--engine-arg", "speculative_num_steps=2"],
            "the sglang suite sets speculative_num_steps itself",
        ),
        (["--suite", "vllm", "--engine-arg", "dtype"], "needs KEY=VALUE, got 'dtype'"),
        (["--suite", "sglang", "--engine-arg", "dtype=bfloat16"], "dtype must be float32 or"),
        (["--suite", "vllm", "--new-tokens", "2"], "needs --new-tokens 3 or more"),
        (["--suite", "transformers", "--engine-arg", "a=1"], "is for the vllm and sglang suites"),
    ],
)
def test_unusable_arguments_are_refused_before_an_engine_starts(
    engines: type[_Engine],
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    message: str,
) -> None:
    """The command names the argument and exits with 2."""
    small = ["--samples", "50", "--only", "none"]  # quick to fail if it is not refused
    assert main(["run", *small, *arguments]) == 2
    assert message in capsys.readouterr().err
    assert not engines.made


def test_engine_arguments_are_json_or_text(engines: type[_Engine], tmp_path: Path) -> None:
    """Numbers and objects arrive as such, other values as text, over the suite's defaults."""
    out = tmp_path / "report.json"
    values = ["dtype=float16", "max_model_len=64", 'x={"a": [1, null]}', "y=a=b"]
    options = [part for v in values for part in ("--engine-arg", v)]
    fixed = ["run", "--suite", "vllm", "--samples", "50", "--only", "none", "--out", str(out)]
    main([*fixed, *options])
    assert json.loads(out.read_text())["plan"]["new_tokens"] == 4  # the suite's default
    got = engines.made[0].kwargs
    expected = {"dtype": "float16", "max_model_len": 64, "x": {"a": [1, None]}, "y": "a=b"}
    assert {k: got[k] for k in expected} == expected


def test_a_missing_engine_is_explained(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without vLLM the command says where to install FlashSpec."""

    def missing(package: str) -> str:
        raise PackageNotFoundError(package)

    monkeypatch.setattr(live, "version", missing)
    assert main(["run", "--suite", "vllm"]) == 2
    assert "vllm is not installed here" in capsys.readouterr().err


def test_ngram_engines_without_flushes_warn(recwarn: pytest.WarningsRecorder) -> None:
    """Only an n-gram engine without ``flush_every`` gives the warning."""

    def engine(algorithm: str | None) -> Any:  # noqa: ANN401
        return types.SimpleNamespace(
            server_args=types.SimpleNamespace(speculative_algorithm=algorithm)
        )

    for algorithm in (None, "STANDALONE"):
        sglang_engine(engine(algorithm))
    sglang_engine(engine("NGRAM"), flush_every=128)
    sglang_engine(types.SimpleNamespace())
    assert not recwarn.list
    with pytest.warns(UserWarning, match="flush_every"):
        sglang_engine(engine("NGRAM"))


def test_no_token_lies_near_a_cutoff_of_the_sglang_suite(tmp_path: Path) -> None:
    """In float16 the settings keep the distribution they have in float32."""
    from flashspec.conformance import OracleSpec
    from flashspec.conformance.suites import DEFAULT_PROMPT

    suite = live.LIVE_SUITES["sglang"]
    spec = OracleSpec(hidden_size=256, intermediate_size=512, seed=suite.oracle_seed)
    live.save_oracle_pair(spec, tmp_path)
    prompt = torch.tensor(DEFAULT_PROMPT)
    half = live._load(tmp_path / "target", torch.float16)
    half.save_pretrained(tmp_path / "target")
    full = live._load(tmp_path / "target")
    cases = suite.cases(None, tmp_path, full, None)  # type: ignore[arg-type]
    for case in {c.settings: c for c in cases}.values():
        laws = [exact_continuations(m, prompt, 4, case.settings) for m in (full, half)]
        assert laws[0].keys() == laws[1].keys(), case.name
        off = sum(abs(laws[0][k] - laws[1][k]) for k in laws[0]) / 2
        assert off < 0.01 and math.isfinite(off), case.name

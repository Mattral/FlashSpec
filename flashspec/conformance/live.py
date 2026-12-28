"""Suites that start vLLM or SGLang and check it: ``run --suite vllm`` and ``--suite sglang``.

Each suite saves an oracle pair, starts one engine at a time from it and shuts
the engine down before the next one starts. The engines are imported only when
a suite runs; neither is a dependency of FlashSpec.
"""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

from flashspec.conformance.check import Case
from flashspec.conformance.engines import Sampler, sglang_engine, vllm_engine
from flashspec.conformance.oracle import OracleSpec, save_oracle_pair
from flashspec.conformance.reference import SamplingSettings
from flashspec.conformance.rounds import Drafting

__all__ = ["LIVE_SUITES", "LiveSuite", "SuiteSetupError", "open_live_suite"]

#: Draft tokens per round in both suites.
_DRAFT_TOKENS = 3
#: Requests per cache flush for SGLang's n-gram drafts, as in the stored runs.
_FLUSH_EVERY = 128


class SuiteSetupError(ValueError):
    """The suite cannot start as asked: an unusable argument or a missing engine."""


@dataclass
class _Engines:
    """Keep one engine alive at a time; build it when a case first needs it."""

    start: Callable[..., Any]
    stop: Callable[[Any], None]
    arguments: dict[str, Any]
    seed: int
    engine: Any = None
    name: str | None = None
    started: list[str] = field(default_factory=list)

    def get(self, name: str, **arguments: Any) -> Any:  # noqa: ANN401
        """Return the engine called ``name``, replacing the live one if it is another."""
        if name != self.name:
            self.close()
            # Unseeded parts of an engine depend on its seed, so each gets its own.
            seed = 1000 * self.seed + len(self.started)
            self.engine = self.start(seed=seed, **{**self.arguments, **arguments})
            self.name = name
            self.started.append(name)
        return self.engine

    def close(self) -> None:
        """Shut the live engine down and free its memory."""
        if self.engine is not None:
            engine, self.engine, self.name = self.engine, None, None
            self.stop(engine)
            del engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


@dataclass(frozen=True)
class LiveSuite:
    """What a suite needs besides its cases.

    Attributes
    ----------
    package : str
        The engine's package name.
    oracle_seed : int
        Default seed of the oracle's weights.
    draft_noise : float
        Default noise of the draft's weights. With 0.1 many drafts are accepted; with the
        0.5 of the other suites most requests reject every draft.
    half : bool
        Round the oracle to float16 before saving it.
    reserved : tuple of str
        Engine arguments the suite sets itself; a trailing ``*`` matches a prefix.
    engines, cases : Callable
        Build the engine holder and the cases.
    """

    package: str
    oracle_seed: int
    draft_noise: float
    half: bool
    reserved: tuple[str, ...]
    engines: Callable[[Path, dict[str, Any], int], _Engines]
    cases: Callable[[_Engines, Path, PreTrainedModel, int | None], list[Case]]

    def refuse_unusable(self, arguments: Mapping[str, Any]) -> None:
        """Raise if an argument would change what the cases test."""
        if arguments.get("dtype", "float32") not in ("float32", "float16"):
            # The reference is computed in float32; bfloat16 is too far from it.
            raise SuiteSetupError("dtype must be float32 or float16")
        for name in arguments:
            if any(
                name.startswith(key[:-1]) if key.endswith("*") else name == key
                for key in self.reserved
            ):
                raise SuiteSetupError(f"the {self.package} suite sets {name} itself")


def _load(path: Path, dtype: torch.dtype = torch.float32) -> PreTrainedModel:
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    model.eval()  # type: ignore[no-untyped-call]
    return model


def _vllm_engines(directory: Path, arguments: dict[str, Any], seed: int) -> _Engines:
    # vLLM's default, fork, fails once CUDA is initialised in this process.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM

    fixed = {
        "model": str(directory / "target"),
        "skip_tokenizer_init": True,
        "disable_log_stats": False,  # vLLM counts rounds only with statistics on
    }
    defaults = {
        "dtype": "float32",
        "max_model_len": 128,
        "max_logprobs": 0,  # the GPU warm-up asks for more logprobs than 16 tokens
        "gpu_memory_utilization": 0.3,
    }
    return _Engines(LLM, lambda llm: None, {**defaults, **arguments, **fixed}, seed)


def _vllm_cases(
    engines: _Engines, directory: Path, draft: PreTrainedModel, eos: int | None
) -> list[Case]:
    s = {
        "T1": SamplingSettings(),
        "T0.7": SamplingSettings(temperature=0.7),
        "T1.3-topk5": SamplingSettings(temperature=1.3, top_k=5),
        "topp0.8": SamplingSettings(top_p=0.8),
        "minp0.1": SamplingSettings(min_p=0.1),
        "rep1.3": SamplingSettings(repetition_penalty=1.3),
    }

    def plain() -> Sampler:
        return vllm_engine(engines.get("plain"), eos_token_id=eos)

    def speculative(name: str, config: dict[str, Any]) -> Callable[[], Sampler]:
        full = {
            "method": "draft_model",
            "model": str(directory / "draft"),
            "num_speculative_tokens": _DRAFT_TOKENS,
            **config,
        }
        return lambda: vllm_engine(engines.get(name, speculative_config=full), eos_token_id=eos)

    def case(name: str, key: str, config: dict[str, Any], **extra: Any) -> Case:  # noqa: ANN401
        options = tuple((k, repr(v)) for k, v in sorted(config.items()))
        return Case(
            f"{name}-{key}",
            speculative(name, config),
            s[key],
            options=options,
            speculative=True,
            **extra,
        )

    def drafting(key: str, greedy: bool) -> Drafting:
        # vLLM gives its draft model the temperature and no other setting.
        return Drafting(
            draft,
            _DRAFT_TOKENS,
            SamplingSettings(temperature=s[key].temperature),
            greedy=greedy,
            first_token_alone=True,
        )

    cases = [
        Case(f"control-plain-{key}", plain, s[key], control=True)
        for key in ("T1", "T1.3-topk5", "topp0.8", "rep1.3")
    ]
    greedy = {"draft_sample_method": "greedy"}
    sampled = {"draft_sample_method": "probabilistic"}
    cases += [case("draft-greedy", key, greedy, drafting=drafting(key, True)) for key in s]
    cases += [
        case("draft-sampled", key, sampled, drafting=drafting(key, False))
        for key in ("T1", "T0.7", "topp0.8", "rep1.3")
    ]
    block = {**sampled, "rejection_sample_method": "block"}
    cases.append(case("draft-block", "T1", block))
    # vLLM's documented lossy method: the suite must notice it.
    lossy = {
        **sampled,
        "rejection_sample_method": "fly",
        "fly_window_size": 1,
        "fly_entropy_threshold": 0.0,
    }
    cases.append(case("draft-lossy", "T1", lossy, must_fail=True))
    return cases


def _sglang_engines(directory: Path, arguments: dict[str, Any], seed: int) -> _Engines:
    # The scheduler waits for a whole generate call, so that a group sent after a cache
    # flush does not draft from its own early requests.
    os.environ.setdefault("SGLANG_ENABLE_COLOCATED_BATCH_GEN", "1")
    import sglang

    def start(seed: int, **kwargs: Any) -> Any:  # noqa: ANN401
        return sglang.Engine(random_seed=seed, **kwargs)

    fixed = {"model_path": str(directory / "target"), "skip_tokenizer_init": True}
    defaults = {
        "dtype": "float16",  # SGLang's CUDA kernels have no float32 version
        "context_length": 64,
        "mem_fraction_static": 0.3,
        "max_running_requests": _FLUSH_EVERY,
        "log_level": "warning",
    }
    return _Engines(
        start, lambda engine: engine.shutdown(), {**defaults, **arguments, **fixed}, seed
    )


def _sglang_cases(
    engines: _Engines, directory: Path, draft: PreTrainedModel, eos: int | None
) -> list[Case]:
    # With the suite's oracle seed no token lies near these cutoffs, where float16 would
    # change the distribution (benchmarks/configs/conformance_sglang_1b.yaml).
    s = {
        "T1": SamplingSettings(),
        "T0.7": SamplingSettings(temperature=0.7),
        "topk6": SamplingSettings(top_k=6),
        "topp0.86": SamplingSettings(top_p=0.86),
        "minp0.12": SamplingSettings(min_p=0.12),
    }
    chain = {
        "speculative_algorithm": "STANDALONE",
        "speculative_draft_model_path": str(directory / "draft"),
        "speculative_num_steps": _DRAFT_TOKENS,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": _DRAFT_TOKENS + 1,
    }

    def case(name: str, key: str, config: dict[str, Any], **extra: Any) -> Case:  # noqa: ANN401
        flush_every = _FLUSH_EVERY if name == "ngram" else None

        def sampler() -> Sampler:
            return sglang_engine(
                engines.get(name, **config), eos_token_id=eos, flush_every=flush_every
            )

        shown = {k: v for k, v in config.items() if k != "speculative_draft_model_path"}
        options = tuple((k, repr(v)) for k, v in sorted(shown.items()))
        return Case(f"{name}-{key}", sampler, s[key], options=options, speculative=True, **extra)

    cases = [
        Case(
            f"control-plain-{key}",
            lambda: sglang_engine(engines.get("plain"), eos_token_id=eos),
            s[key],
            control=True,
        )
        for key in ("T1", "topk6", "topp0.86", "minp0.12")
    ]
    for key in ("T1", "T0.7", "topk6", "topp0.86"):
        plan = Drafting(draft, _DRAFT_TOKENS, s[key], greedy=True, first_token_alone=True)
        cases.append(case("draft", key, chain, drafting=plan))
    cases += [case("ngram", key, {"speculative_algorithm": "NGRAM"}) for key in ("T1", "topk6")]
    # SGLang's documented lossy option: accept with probability min(1, p / 0.5).
    lossy = {**chain, "speculative_accept_threshold_acc": 0.5}
    cases.append(case("draft-lossy", "T1", lossy, must_fail=True))
    return cases


LIVE_SUITES = {
    "vllm": LiveSuite(
        "vllm",
        0,
        0.1,
        False,
        ("model", "seed", "skip_tokenizer_init", "disable_log_stats", "speculative_config"),
        _vllm_engines,
        _vllm_cases,
    ),
    "sglang": LiveSuite(
        "sglang",
        3,
        0.1,
        True,
        ("model_path", "random_seed", "skip_tokenizer_init", "speculative_*"),
        _sglang_engines,
        _sglang_cases,
    ),
}


@contextmanager
def open_live_suite(
    name: str, spec: OracleSpec, directory: Path, arguments: Mapping[str, Any], seed: int
) -> Iterator[tuple[PreTrainedModel, list[Case], dict[str, Any]]]:
    """Yield the reference model, the cases and a record of the engine; close it at the end.

    ``directory`` receives the oracle pair. ``arguments`` go to every engine of the suite.
    """
    suite = LIVE_SUITES[name]
    suite.refuse_unusable(arguments)
    try:
        installed = version(suite.package)
    except PackageNotFoundError:
        raise SuiteSetupError(
            f"{suite.package} is not installed here: install flashspec into the environment "
            f"that has {suite.package}, and run the suite there"
        ) from None
    save_oracle_pair(spec, directory)
    if suite.half:
        for part in ("target", "draft"):
            _load(directory / part, torch.float16).save_pretrained(directory / part)
    # The reference is what the engine loads, read back from disk.
    target, draft = _load(directory / "target"), _load(directory / "draft")
    engines = suite.engines(directory, dict(arguments), seed)
    record = {"name": suite.package, "version": installed, "arguments": dict(arguments)}
    try:
        yield target, suite.cases(engines, directory, draft, spec.eos_token_id), record
    finally:
        engines.close()

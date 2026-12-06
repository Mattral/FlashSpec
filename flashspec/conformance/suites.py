"""Predefined conformance suites.

Each suite is a list of :class:`~flashspec.conformance.check.Case` over one
oracle pair. Plain-sampling controls come first: they validate the
reference before any engine is judged against it.
"""

from __future__ import annotations

from transformers import CompileConfig, PreTrainedModel

from flashspec.conformance.check import Case
from flashspec.conformance.engines import (
    flashspec_engine,
    transformers_assisted,
    transformers_plain,
)
from flashspec.conformance.reference import SamplingSettings

__all__ = ["SUITES", "build_suite"]

# Repeats a pattern so prompt-lookup drafting finds matches.
DEFAULT_PROMPT = (0, 3, 7, 11, 3, 7, 11, 3)

_SETTINGS = {
    "T1": SamplingSettings(),
    "T0.7": SamplingSettings(temperature=0.7),
    "T1.3-topk5": SamplingSettings(temperature=1.3, top_k=5),
    "topp0.8": SamplingSettings(top_p=0.8),
    "minp0.1": SamplingSettings(min_p=0.1),
    "rep1.3": SamplingSettings(repetition_penalty=1.3),
}


def _transformers(target: PreTrainedModel, draft: PreTrainedModel) -> list[Case]:
    s = _SETTINGS
    cases = [
        Case("control-plain-T1", lambda: transformers_plain(target), s["T1"], control=True),
        Case(
            "control-plain-topk5", lambda: transformers_plain(target), s["T1.3-topk5"], control=True
        ),
        Case("control-plain-rep1.3", lambda: transformers_plain(target), s["rep1.3"], control=True),
    ]
    for key in ("T1", "T0.7", "T1.3-topk5", "topp0.8", "minp0.1", "rep1.3"):
        cases.append(
            Case(
                f"assisted-dynamic-{key}",
                lambda: transformers_assisted(target, draft, num_assistant_tokens=4),
                s[key],
                options=(("cache", "dynamic"), ("num_assistant_tokens", "4")),
            )
        )
    cases += [
        Case(
            "assisted-heuristic-T1",
            lambda: transformers_assisted(
                target, draft, num_assistant_tokens=4, num_assistant_tokens_schedule="heuristic"
            ),
            s["T1"],
            options=(("schedule", "heuristic"),),
        ),
        Case(
            "assisted-confidence0.4-T1",
            lambda: transformers_assisted(
                target, draft, num_assistant_tokens=6, assistant_confidence_threshold=0.4
            ),
            s["T1"],
            options=(("assistant_confidence_threshold", "0.4"),),
        ),
        Case(
            "assisted-static-T1",
            lambda: transformers_assisted(
                target, draft, num_assistant_tokens=4, cache_implementation="static"
            ),
            s["T1"],
            options=(("cache", "static"),),
        ),
        Case(
            "assisted-static-rep1.3",
            lambda: transformers_assisted(
                target, draft, num_assistant_tokens=4, cache_implementation="static"
            ),
            s["rep1.3"],
            options=(("cache", "static"),),
        ),
        Case(
            "assisted-static-compiled-T1",
            lambda: transformers_assisted(
                target,
                draft,
                num_assistant_tokens=4,
                cache_implementation="static",
                compile_config=CompileConfig(fullgraph=False, dynamic=False),
            ),
            s["T1"],
            options=(("cache", "static"), ("compile", "CompileConfig(fullgraph=False)")),
        ),
        Case(
            "prompt-lookup-T1",
            lambda: transformers_plain(target, prompt_lookup_num_tokens=3),
            s["T1"],
            options=(("prompt_lookup_num_tokens", "3"),),
        ),
    ]
    return cases


def _flashspec(target: PreTrainedModel, draft: PreTrainedModel) -> list[Case]:
    s = _SETTINGS
    return [
        Case("control-plain-T1", lambda: transformers_plain(target), s["T1"], control=True),
        Case(
            "control-plain-topp0.8", lambda: transformers_plain(target), s["topp0.8"], control=True
        ),
        Case("flashspec-auto-T1", lambda: flashspec_engine(target, draft), s["T1"]),
        Case("flashspec-auto-T0.7", lambda: flashspec_engine(target, draft), s["T0.7"]),
        Case("flashspec-auto-topp0.8", lambda: flashspec_engine(target, draft), s["topp0.8"]),
        Case(
            "flashspec-bandit-T1",
            lambda: flashspec_engine(target, draft, drafter_strategy="bandit"),
            s["T1"],
            options=(("drafter_strategy", "bandit"),),
        ),
    ]


SUITES = {"transformers": _transformers, "flashspec": _flashspec}


def build_suite(name: str, target: PreTrainedModel, draft: PreTrainedModel) -> list[Case]:
    """Return the cases of a named suite for this oracle pair."""
    try:
        return SUITES[name](target, draft)
    except KeyError:
        raise ValueError(f"unknown suite {name!r}; known: {sorted(SUITES)}") from None

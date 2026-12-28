"""Predefined conformance suites.

Each suite is a list of :class:`~flashspec.conformance.check.Case` over one
oracle pair. Plain-sampling controls come first: they validate the
reference before any engine is judged against it.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import transformers
from packaging.version import Version
from transformers import CompileConfig, PreTrainedModel

from flashspec.conformance.check import Case
from flashspec.conformance.engines import (
    flashspec_engine,
    transformers_assisted,
    transformers_plain,
)
from flashspec.conformance.reference import SamplingSettings
from flashspec.conformance.rounds import Drafting

__all__ = ["SUITES", "build_suite"]

# Repeats a pattern so prompt-lookup drafting finds matches.
DEFAULT_PROMPT = (0, 3, 7, 11, 3, 7, 11, 3)

#: First ``transformers`` version that applies the draft model's temperature, top-k, top-p
#: and min-p once (huggingface/transformers issue 52027). Development versions of 5.28
#: from before the fix still do it twice, and fail the rounds test for that reason.
_WARPS_ONCE = Version("5.28.dev0")
#: What ``transformers`` uses when the assistant's config does not set them.
_DRAFT_DEFAULTS: dict[str, Any] = {
    "num_assistant_tokens": 20,
    "assistant_confidence_threshold": 0.4,
}

_SETTINGS = {
    "T1": SamplingSettings(),
    "T0.7": SamplingSettings(temperature=0.7),
    "T1.3-topk5": SamplingSettings(temperature=1.3, top_k=5),
    "topp0.8": SamplingSettings(top_p=0.8),
    "minp0.1": SamplingSettings(min_p=0.1),
    "rep1.3": SamplingSettings(repetition_penalty=1.3),
}


def _assisted(
    name: str,
    target: PreTrainedModel,
    draft: PreTrainedModel,
    settings: SamplingSettings,
    **options: Any,  # noqa: ANN401
) -> Case:
    """Build an assisted-generation case that records exactly the options it runs with."""
    drafts = _DRAFT_DEFAULTS | options
    threshold = drafts["assistant_confidence_threshold"]
    drafting = Drafting(
        draft,
        drafts["num_assistant_tokens"],
        settings,
        min_confidence=threshold,
        warp_twice=Version(transformers.__version__) < _WARPS_ONCE,
    )
    # With scikit-learn, transformers changes the threshold between rounds.
    modelled = not (threshold and find_spec("sklearn"))
    return Case(
        name,
        lambda: transformers_assisted(target, draft, **options),
        settings,
        options=tuple((key, repr(value)) for key, value in sorted(options.items())),
        speculative=True,
        drafting=drafting if modelled else None,
    )


def _transformers(target: PreTrainedModel, draft: PreTrainedModel) -> list[Case]:
    s = _SETTINGS
    fixed = {"num_assistant_tokens": 4, "assistant_confidence_threshold": 0.0}
    static = {**fixed, "cache_implementation": "static"}
    cases = [
        Case("control-plain-T1", lambda: transformers_plain(target), s["T1"], control=True),
        Case(
            "control-plain-topk5", lambda: transformers_plain(target), s["T1.3-topk5"], control=True
        ),
        Case("control-plain-rep1.3", lambda: transformers_plain(target), s["rep1.3"], control=True),
    ]
    for key in ("T1", "T0.7", "T1.3-topk5", "topp0.8", "minp0.1", "rep1.3"):
        cases.append(_assisted(f"assisted-dynamic-{key}", target, draft, s[key], **fixed))
    cases += [
        _assisted("assisted-defaults-T1", target, draft, s["T1"]),
        _assisted(
            "assisted-heuristic-T1",
            target,
            draft,
            s["T1"],
            num_assistant_tokens=4,
            num_assistant_tokens_schedule="heuristic",
            assistant_confidence_threshold=0.0,
        ),
        _assisted(
            "assisted-confidence0.4-T1",
            target,
            draft,
            s["T1"],
            num_assistant_tokens=6,
            assistant_confidence_threshold=0.4,
        ),
        _assisted("assisted-static-T1", target, draft, s["T1"], **static),
        _assisted("assisted-static-rep1.3", target, draft, s["rep1.3"], **static),
        _assisted(
            "assisted-static-compiled-T1",
            target,
            draft,
            s["T1"],
            **static,
            compile_config=CompileConfig(fullgraph=False, dynamic=False),
        ),
        Case(
            "prompt-lookup-T1",
            lambda: transformers_plain(target, prompt_lookup_num_tokens=3),
            s["T1"],
            options=(("prompt_lookup_num_tokens", "3"),),
            speculative=True,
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

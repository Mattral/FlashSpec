"""Check that a speculative decoding implementation is lossless.

The kit builds tiny oracle models (real Llama architecture, 16-token
vocabulary), computes the exact distribution of the target's next few
tokens by full recomputation, samples continuations from the
implementation under test and runs a pre-registered chi-square test.

Quick start::

    python -m flashspec.conformance run --suite transformers --samples 20000

See ``docs/conformance.md`` for the method, the statistics and how to read
a report.
"""

from __future__ import annotations

from flashspec.conformance.check import Case, run_case, run_suite
from flashspec.conformance.engines import (
    VLLM_SEED_STRIDE,
    Sampler,
    UnsupportedSettingError,
    flashspec_engine,
    sglang_engine,
    transformers_assisted,
    transformers_plain,
    vllm_engine,
)
from flashspec.conformance.oracle import OracleSpec, build_oracle_pair, save_oracle_pair
from flashspec.conformance.reference import SamplingSettings, exact_continuations
from flashspec.conformance.rounds import DraftCounts, Drafting
from flashspec.conformance.stats import (
    GoodnessOfFit,
    chi_square_gof,
    detectable_tv,
    holm,
    make_binning,
)

__all__ = [
    "VLLM_SEED_STRIDE",
    "Case",
    "DraftCounts",
    "Drafting",
    "GoodnessOfFit",
    "OracleSpec",
    "Sampler",
    "SamplingSettings",
    "UnsupportedSettingError",
    "build_oracle_pair",
    "chi_square_gof",
    "detectable_tv",
    "exact_continuations",
    "flashspec_engine",
    "holm",
    "make_binning",
    "run_case",
    "run_suite",
    "save_oracle_pair",
    "sglang_engine",
    "transformers_assisted",
    "transformers_plain",
    "vllm_engine",
]

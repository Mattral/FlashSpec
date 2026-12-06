"""Break-even advisor: will assisted generation be faster here, and how to set it.

Greedy decoding with ``transformers`` assisted generation. See
``docs/advisor.md`` and ``python -m flashspec.advisor --help``.
"""

from flashspec.advisor.advise import (
    DEFAULT_POLICIES,
    TRANSFORMERS_DEFAULTS,
    Advice,
    Prediction,
    advise,
)
from flashspec.advisor.costs import Costs, assisted_generate, measure_costs, predict_seconds
from flashspec.advisor.replay import GreedyTrace, Iteration, Policy, replay
from flashspec.advisor.trace import TracedRun, greedy_trace

__all__ = [
    "DEFAULT_POLICIES",
    "TRANSFORMERS_DEFAULTS",
    "Advice",
    "Costs",
    "GreedyTrace",
    "Iteration",
    "Policy",
    "Prediction",
    "TracedRun",
    "advise",
    "assisted_generate",
    "greedy_trace",
    "measure_costs",
    "predict_seconds",
    "replay",
]

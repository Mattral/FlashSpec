"""FlashSpec — Adaptive speculative-decoding inference engine.

Adaptive speculative-decoding inference engine with Triton-optimised
verification and online bandit draft selection.

Public API surface (changes need maintainer approval):

    flashspec.SpeculativeEngine
    flashspec.GenerationResult
    flashspec.FlashSpecConfig
    flashspec.BanditConfig
    flashspec.SamplingConfig
    flashspec.MetricsConfig
    flashspec.register          (draft model decorator)
    flashspec.get_drafter
    flashspec.list_drafters
    flashspec.TRITON_AVAILABLE  (bool — True only on Linux with triton installed)

References
----------
.. [1] Leviathan et al. (2023), "Fast Inference from Transformers via
   Speculative Decoding", arXiv:2211.17192.
.. [2] Myet (2025), "FlashSpec: Adaptive Speculative Decoding with Online
   Bandit Draft Selection and Triton-Optimised Verification".
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flashspec.engine.drafter import get_drafter, list_drafters, register
    from flashspec.engine.speculative import GenerationResult, SpeculativeEngine
    from flashspec.kernels import TRITON_AVAILABLE
    from flashspec.utils.config import BanditConfig, FlashSpecConfig, MetricsConfig, SamplingConfig

__all__ = [
    "BanditConfig",
    "FlashSpecConfig",
    "GenerationResult",
    "MetricsConfig",
    "SamplingConfig",
    "SpeculativeEngine",
    "TRITON_AVAILABLE",
    "get_drafter",
    "list_drafters",
    "register",
]

__version__ = "0.7.0"
__author__ = "Min Htet Myet (Mattral)"

#: Where each public name lives. They load on first use, so that importing
#: ``flashspec.conformance`` or ``flashspec.advisor`` does not load the engine.
_HOME = {
    "BanditConfig": "flashspec.utils.config",
    "FlashSpecConfig": "flashspec.utils.config",
    "GenerationResult": "flashspec.engine.speculative",
    "MetricsConfig": "flashspec.utils.config",
    "SamplingConfig": "flashspec.utils.config",
    "SpeculativeEngine": "flashspec.engine.speculative",
    "TRITON_AVAILABLE": "flashspec.kernels",
    "get_drafter": "flashspec.engine.drafter",
    "list_drafters": "flashspec.engine.drafter",
    "register": "flashspec.engine.drafter",
}
#: Sub-packages that ``import flashspec`` used to load, still reachable as attributes.
_SUBPACKAGES = frozenset({"bandit", "engine", "kernels", "metrics", "sampling", "utils"})


def _load(name: str) -> Any:  # noqa: ANN401
    """Load a public name or sub-package on first use."""
    if name in _HOME:
        value = getattr(import_module(_HOME[name]), name)
        globals()[name] = value
        return value
    if name in _SUBPACKAGES:
        return import_module(f"flashspec.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if not TYPE_CHECKING:  # a visible module __getattr__ would hide misspelled names from type checkers
    __getattr__ = _load  # PEP 562


def __dir__() -> list[str]:
    """List the lazily loaded names too."""
    return sorted({*globals(), *__all__, *_SUBPACKAGES})

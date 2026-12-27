"""The conformance kit loads without the engine; the public names still work."""

from __future__ import annotations

import subprocess
import sys

import pytest

import flashspec

ENGINE_PARTS = ("bandit", "engine", "kernels", "metrics", "sampling", "serve", "utils", "advisor")


def _loaded_after(statement: str) -> set[str]:
    """Sub-packages of flashspec that a new interpreter has loaded after ``statement``."""
    code = (
        f"{statement}\nimport sys\n"
        "print(*{m.split('.')[1] for m in sys.modules if m.startswith('flashspec.')})"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return set(done.stdout.split())


@pytest.mark.parametrize(
    "statement",
    [
        "import flashspec.conformance",
        "import flashspec.conformance.__main__",
        "from flashspec.conformance import vllm_engine, sglang_engine",
    ],
)
def test_kit_loads_without_the_engine(statement: str) -> None:
    """A kit user gets none of the engine's code."""
    loaded = _loaded_after(statement)
    assert "conformance" in loaded
    assert not loaded & set(ENGINE_PARTS)


def test_public_names_load_the_engine_on_first_use() -> None:
    """``import flashspec`` alone loads nothing; using a name or sub-package loads it."""
    assert _loaded_after("import flashspec") == set()
    assert "engine" in _loaded_after("from flashspec import SpeculativeEngine")
    assert "engine" in _loaded_after("import flashspec; flashspec.engine.TargetModel")


def test_every_public_name_resolves() -> None:
    """The lazy table and ``__all__`` agree, and every name works."""
    assert set(flashspec._HOME) == set(flashspec.__all__)
    for name in flashspec.__all__:
        assert getattr(flashspec, name) is not None
        assert name in dir(flashspec)


def test_unknown_name_raises() -> None:
    """A typo gives the usual error."""
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        flashspec.nothing  # noqa: B018

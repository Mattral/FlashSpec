"""Build the README's "API at a glance" block and the docs' server-flag table from the code.

    python scripts/readme_api.py           # rewrite both blocks
    python scripts/readme_api.py --check   # exit 1 if either block is stale

Every name and default is read from the installed ``flashspec`` package:
the README table lists the main objects with the first line of each
docstring (fields and signatures stay in the API reference), and the
defaults that change behaviour are read from the configs. The server's
flags come from its ``argparse`` parser and go to ``docs/api/index.md``.
``tests/unit/test_readme.py`` fails when either block differs from what
this script renders.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

__all__ = [
    "BEGIN",
    "END",
    "SERVER_BEGIN",
    "SERVER_END",
    "render",
    "render_server",
    "replace_block",
]

BEGIN = "<!-- BEGIN GENERATED: api (scripts/readme_api.py) -->"
END = "<!-- END GENERATED: api -->"
SERVER_BEGIN = "<!-- BEGIN GENERATED: server-flags (scripts/readme_api.py) -->"
SERVER_END = "<!-- END GENERATED: server-flags -->"
README = Path(__file__).resolve().parents[1] / "README.md"
API_DOCS = Path(__file__).resolve().parents[1] / "docs" / "api" / "index.md"
SERVER_DOCS_URL = "https://github.com/Mattral/FlashSpec/blob/main/docs/api/index.md#server-flags"


def _entries() -> list[tuple[str, Any]]:
    """(import path, object), in the order a caller meets them."""
    import flashspec
    from flashspec import engine
    from flashspec.bandit import ThompsonSelector, UCB1Selector

    return [
        ("flashspec.FlashSpecConfig", flashspec.FlashSpecConfig),
        ("flashspec.SamplingConfig", flashspec.SamplingConfig),
        ("flashspec.BanditConfig", flashspec.BanditConfig),
        ("flashspec.SpeculativeEngine", flashspec.SpeculativeEngine),
        ("flashspec.SpeculativeEngine.generate", flashspec.SpeculativeEngine.generate),
        ("flashspec.GenerationResult", flashspec.GenerationResult),
        ("flashspec.engine.TargetModel", engine.TargetModel),
        ("flashspec.engine.HuggingFaceDrafter", engine.HuggingFaceDrafter),
        ("flashspec.engine.load_drafters", engine.load_drafters),
        ("flashspec.engine.NgramDrafter", engine.NgramDrafter),
        ("flashspec.engine.ArmSpec", engine.ArmSpec),
        ("flashspec.bandit.UCB1Selector", UCB1Selector),
        ("flashspec.bandit.ThompsonSelector", ThompsonSelector),
        ("flashspec.engine.DraftModel", engine.DraftModel),
        ("flashspec.register", flashspec.register),
    ]


def _value(value: Any) -> str:  # noqa: ANN401
    """Default text: strings in double quotes, everything else as repr."""
    if isinstance(value, str):
        return f'"{value}"'
    return repr(value)


def _cell(text: str) -> str:
    """Escape the pipes of a table cell."""
    return text.replace("|", "\\|")


def _summary(obj: Any) -> str:  # noqa: ANN401
    doc = inspect.getdoc(obj) or ""
    line = doc.strip().splitlines()[0] if doc.strip() else ""
    for role in (":meth:", ":class:", ":func:"):
        line = line.replace(role, "")
    return line.replace("``", "`")


def _row(path: str, obj: Any) -> str:  # noqa: ANN401
    return f"| `{path}` | {_cell(_summary(obj))} |"


def _server_rows() -> list[str]:
    from flashspec.serve.__main__ import build_parser

    rows = []
    for action in build_parser()._actions:
        if not action.option_strings or action.dest == "help":
            continue
        flag = max(action.option_strings, key=len)
        default = "required" if action.required else f"`{_cell(_value(action.default))}`"
        choices = ", ".join(_value(c) for c in action.choices) if action.choices else ""
        repeat = " (repeatable)" if isinstance(action, argparse._AppendAction) else ""
        rows.append(f"| `{flag}`{repeat} | {default} | {_cell(choices)} |")
    return rows


def render_server() -> str:
    """Return the docs' server-flag table, between (not including) its markers."""
    return (
        "\n".join(
            [
                "Generated from the server's parser by `scripts/readme_api.py`; a test fails "
                "when it is stale.",
                "",
                "| flag | default | choices |",
                "|---|---|---|",
                *_server_rows(),
            ]
        )
        + "\n"
    )


def render() -> str:
    """Return the README block's markdown, between (not including) the markers."""
    from flashspec import FlashSpecConfig, SamplingConfig
    from flashspec.engine.speculative import AUTO_STRATEGY
    from flashspec.utils.config import BanditConfig

    config, sampling, bandit = FlashSpecConfig(), SamplingConfig(), BanditConfig()
    lines = [
        "Generated from the code by `scripts/readme_api.py`; a test fails when it is stale. "
        "Fields and signatures are in the "
        "[API reference](https://flashspec.readthedocs.io/en/latest/api/).",
        "",
        "| API | What it does |",
        "|---|---|",
        *(_row(path, obj) for path, obj in _entries()),
        "| `flashspec.TRITON_AVAILABLE` | `True` only on Linux with Triton installed. |",
        "",
        "Defaults that change behaviour:",
        "",
        f"- `compile={_value(config.compile)}`: the compiled path (static KV cache, CUDA graphs) "
        "runs when the device is CUDA, Triton is installed and transformers is 5.4 or later.",
        f"- `temperature={_value(sampling.temperature)}`: the default samples "
        f"(`variant={_value(sampling.variant)}`); `temperature=0.0` is greedy.",
        f"- `drafter_strategy={_value(config.drafter_strategy)}`: one model drafter runs "
        f"`{_value(AUTO_STRATEGY)}`; otherwise one arm per drafter at "
        f"`gamma={_value(sampling.gamma)}`.",
        f"- `BanditConfig(n_arms={_value(bandit.n_arms)})`: a `BanditConfig` you pass must match "
        "the number of arms.",
        f"- `device={_value(config.device)}` and `max_new_tokens={_value(config.max_new_tokens)}` "
        "unless you set them.",
        "",
        f"Server flags: [docs/api/index.md]({SERVER_DOCS_URL}).",
    ]
    return "\n".join(lines) + "\n"


def replace_block(text: str, block: str, begin: str = BEGIN, end: str = END) -> str:
    """Return ``text`` with the content between the markers replaced by ``block``."""
    start = text.index(begin) + len(begin)
    stop = text.index(end)
    return text[:start] + "\n" + block + text[stop:]


def main(argv: list[str] | None = None) -> int:
    """Rewrite the README block, or with ``--check`` report whether it is current."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--readme", type=Path, default=README)
    parser.add_argument("--api-docs", type=Path, default=API_DOCS)
    args = parser.parse_args(argv)
    stale = 0
    for path, block, begin, end in (
        (args.readme, render(), BEGIN, END),
        (args.api_docs, render_server(), SERVER_BEGIN, SERVER_END),
    ):
        text = path.read_text(encoding="utf-8")
        updated = replace_block(text, block, begin, end)
        if args.check:
            if updated != text:
                print(f"{path}: a generated block is stale; run python scripts/readme_api.py")
                stale = 1
            else:
                print(f"{path}: the generated block is current")
        else:
            path.write_text(updated, encoding="utf-8")
    return stale


if __name__ == "__main__":
    raise SystemExit(main())

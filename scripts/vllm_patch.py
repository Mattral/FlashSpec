"""Apply the vLLM patch a conformance config states, or check that it is in place.

    python scripts/vllm_patch.py --config benchmarks/configs/conformance_vllm_3.yaml

The config names one file of the installed vLLM, the exact text to replace, and the file's
sha256 before and after. Anything else than those two states is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import shutil
from pathlib import Path
from typing import Any

import yaml


def file_sha256(root: Path, patch: dict[str, Any]) -> str:
    """Hash the patched file of the vLLM installed at ``root``."""
    return hashlib.sha256((root / patch["file"]).read_bytes()).hexdigest()


def require_patched(root: Path, patch: dict[str, Any]) -> str:
    """Return the file's hash; stop unless it is the one the config states for the patch."""
    got = file_sha256(root, patch)
    if got != patch["sha256"]["after"]:
        raise SystemExit(f"{patch['file']} is not the patched file the config names: {got}")
    return got


def apply(root: Path, patch: dict[str, Any]) -> bool:
    """Patch the file. Return False when it was patched already."""
    got = file_sha256(root, patch)
    if got == patch["sha256"]["after"]:
        return False
    if got != patch["sha256"]["before"]:
        raise SystemExit(f"{patch['file']} is not the file the patch was written for: {got}")
    path = root / patch["file"]
    text = path.read_text()
    for edit in patch["edits"]:
        if text.count(edit["old"]) != 1:
            raise SystemExit(f"{patch['file']}: the text to replace is not there exactly once")
        text = text.replace(edit["old"], edit["new"])
    if hashlib.sha256(text.encode()).hexdigest() != patch["sha256"]["after"]:
        raise SystemExit(f"{patch['file']}: the edits do not give the file the config names")
    # Installers such as uv hard-link packages from a cache. Writing in place would patch the cached
    # copy too, and a reinstall would bring the patched file back.
    new = path.with_name(path.name + ".patched")
    new.write_text(text)
    shutil.copymode(path, new)
    new.replace(path)
    return True


def main() -> None:
    """Patch the vLLM of this Python environment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    patch = yaml.safe_load(parser.parse_args().config.read_text())["engine"].get("patch")
    if patch is None:
        print("the config states no patch")
        return
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise SystemExit("vLLM is not installed here")
    changed = apply(Path(spec.origin).parent, patch)
    print(f"{patch['file']}: {'patched' if changed else 'was patched already'}")


if __name__ == "__main__":
    main()

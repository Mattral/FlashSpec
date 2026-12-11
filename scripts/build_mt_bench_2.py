"""Build ``mt_bench_2``: fresh MT-Bench prompts for the advisor's sampling validation.

Run once; the output is committed:

    python scripts/build_mt_bench_2.py <path to question.jsonl>

Input: ``fastchat/llm_judge/data/mt_bench/question.jsonl`` from LMSYS
FastChat (Apache-2.0) at commit ``b494d0c6``, checked against the sha256
below:
https://github.com/lm-sys/FastChat/blob/b494d0c6b4e7935f1764f8439e75da3e66beccc7/fastchat/llm_judge/data/mt_bench/question.jsonl

Selection, fixed before any measurement: skip the questions in
``mt_bench.json`` (already used); then, for each of the eight categories in
file order, take the first three remaining questions. Rows 0-7 are the first
of each category (for tuning); rows 8-23 are the second and third of each
category (held out for testing). Only the first turn is kept.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"
COMMIT = "b494d0c6b4e7935f1764f8439e75da3e66beccc7"
PER_CATEGORY = 3


def build(source: Path) -> dict[str, object]:
    """Return the prompt set built from ``source``."""
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"sha256 mismatch: {digest}")
    rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    used_set = json.loads((ROOT / "benchmarks/prompt_sets/mt_bench.json").read_text())
    used = {str(p["id"]) for p in used_set["prompts"]}
    by_text = {str(r["question_id"]): r["turns"][0] for r in rows}
    for p in used_set["prompts"]:  # the used set came from this file
        if by_text[str(p["id"])] != p["text"]:
            raise SystemExit(f"mt_bench.json id {p['id']} does not match the source")
    categories: list[str] = []
    picked: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        category = r["category"]
        if category not in picked:
            categories.append(category)
            picked[category] = []
        if str(r["question_id"]) in used or len(picked[category]) >= PER_CATEGORY:
            continue
        picked[category].append(
            {"id": str(r["question_id"]), "category": category, "text": r["turns"][0]}
        )
    prompts = [picked[c][0] for c in categories]
    prompts += [p for c in categories for p in picked[c][1:]]
    return {
        "dataset": "mt_bench_2",
        "license": "Apache-2.0",
        "copyright": "LMSYS FastChat, Apache License 2.0",
        "source": (
            f"https://github.com/lm-sys/FastChat/blob/{COMMIT}/"
            "fastchat/llm_judge/data/mt_bench/question.jsonl"
        ),
        "source_sha256": SHA256,
        "selection": (
            "questions not in mt_bench.json; per category in file order, the first three. "
            "Rows 0-7: the first of each category (tuning). Rows 8-23: the second and third "
            "of each category (held out for testing)."
        ),
        "note": "First turn only. Second turns and reference answers are not included.",
        "built_by": "scripts/build_mt_bench_2.py",
        "prompts": prompts,
    }


def main() -> int:
    """Write ``benchmarks/prompt_sets/mt_bench_2.json``."""
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = ROOT / "benchmarks/prompt_sets/mt_bench_2.json"
    out.write_text(json.dumps(build(Path(sys.argv[1])), indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

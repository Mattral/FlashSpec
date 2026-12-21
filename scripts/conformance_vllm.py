"""Run the pre-registered vLLM conformance check (benchmarks/configs/conformance_vllm_1.yaml).

Needs vLLM (the version the config names) and, for the frozen run, a GPU:

    python scripts/conformance_vllm.py --config benchmarks/configs/conformance_vllm_1.yaml --out OUT

The report (OUT/report.json) is written after every case. ``--n``, ``--pairs``,
``--settings`` and ``--methods`` shrink the run for smoke tests; any of them marks
the report ``frozen: false``, and only a frozen report answers the question.

Two checks run:

* the sampling suite (flashspec.conformance.run_suite): every method x seed mode x
  setting, chi-square against the exact reference, Holm per family, must-fail controls;
* a greedy check per pair and method: one temperature-0 continuation, which must
  equal the reference's argmax path (chi-square has nothing to say at temperature 0).

The verdict follows the config's decision rule (see ``decide``).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flashspec.conformance import (  # noqa: E402
    Case,
    OracleSpec,
    SamplingSettings,
    build_oracle_pair,
    run_suite,
    vllm_engine,
)
from flashspec.conformance.suites import DEFAULT_PROMPT  # noqa: E402


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Engines:
    """Keep one vLLM engine alive at a time (memory) and rebuild only when the key changes.

    ``on_build(pair_dir, method, llm)`` runs once per new engine (the greedy check).
    """

    def __init__(self, config: dict[str, Any], on_build: Any = None) -> None:  # noqa: ANN401
        self.config = config
        self.on_build = on_build
        self.key: tuple[str, str] | None = None
        self.llm: Any = None

    def get(self, pair_dir: Path, method: str) -> Any:  # noqa: ANN401
        """Return the engine for this pair and method, building it if needed."""
        from vllm import LLM

        key = (str(pair_dir), method)
        if key != self.key:
            self.close()
            eng = self.config["engine"]
            kwargs: dict[str, Any] = {
                "model": str(pair_dir / "target"),
                "skip_tokenizer_init": True,
                "dtype": eng["dtype"],
                "max_model_len": eng["max_model_len"],
                "enforce_eager": eng["enforce_eager"],
                "max_logprobs": eng["max_logprobs"],
                "seed": 0,
            }
            spec = self.config["methods"][method]["spec"]
            if spec is not None:
                kwargs["speculative_config"] = {
                    "method": "draft_model",
                    "model": str(pair_dir / "draft"),
                    "num_speculative_tokens": eng["num_speculative_tokens"],
                    **spec,
                }
            _log(f"engine: building {method} for {pair_dir.name}")
            self.llm = LLM(**kwargs)
            self.key = key
            if self.on_build is not None:
                self.on_build(pair_dir, method, self.llm)
        return self.llm

    def close(self) -> None:
        """Drop the live engine and free its memory."""
        self.llm = None
        self.key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def greedy_path(
    target: torch.nn.Module, prompt: list[int], new_tokens: int
) -> tuple[list[int], list[float]]:
    """Return the reference argmax path and the top-1 minus top-2 probability gap per step."""
    ids = list(prompt)
    gaps: list[float] = []
    with torch.no_grad():
        for _ in range(new_tokens):
            logits = target(torch.tensor([ids])).logits[0, -1].double()
            top = logits.softmax(-1).topk(2)
            gaps.append(float(top.values[0] - top.values[1]))
            ids.append(int(top.indices[0]))
    return ids[len(prompt) :], gaps


def greedy_check(
    llm: Any,  # noqa: ANN401
    prompt: list[int],
    expected: list[int],
    gaps: list[float],
    near_tie: float,
) -> dict[str, Any]:
    """Compare one temperature-0 vLLM continuation with the reference argmax path."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    params = SamplingParams(n=1, temperature=0.0, max_tokens=len(expected), detokenize=False)
    out = llm.generate([TokensPrompt(prompt_token_ids=prompt)], params, use_tqdm=False)
    got = list(out[0].outputs[0].token_ids)
    first = next((i for i, (a, b) in enumerate(zip(got, expected, strict=False)) if a != b), None)
    if first is None and len(got) != len(expected):
        first = min(len(got), len(expected))
    record: dict[str, Any] = {"expected": expected, "got": got, "gaps": gaps}
    if first is None:
        record["status"] = "match"
    elif first < len(gaps) and gaps[first] < near_tie:
        record.update(status="near_tie", first_mismatch=first)
    else:
        record.update(status="mismatch", first_mismatch=first)
    return record


def decide(
    suite: dict[str, Any], greedy: list[dict[str, Any]], finished: bool, frozen: bool
) -> dict[str, Any]:
    """Apply the config's decision rule; return verdict and reasons."""
    reasons = list(suite.get("invalid_reasons", []))
    if not finished:
        reasons.append("the run did not finish every case")
    for g in greedy:
        if g["family"] == "control" and g["status"] != "match":
            reasons.append(f"greedy control {g['name']}: {g['status']}")
    findings = list(suite.get("failures", []))
    findings += [g["name"] for g in greedy if g["family"] == "test" and g["status"] == "mismatch"]
    if reasons:
        verdict = "INVALID"
    elif findings:
        verdict = "FINDING"  # KNOWN_BUG_REPRODUCTION is decided by hand, against linked issues
    else:
        verdict = "NO_DEVIATION_DETECTED"
    return {
        "verdict": verdict,
        "frozen": frozen,
        "invalid_reasons": reasons,
        "findings": findings,
        "near_ties": [g["name"] for g in greedy if g["status"] == "near_tie"],
    }


def main() -> None:
    """Run the check and write OUT/report.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, help="override n_per_case (smoke only)")
    parser.add_argument("--pairs", help="comma-separated subset (smoke only)")
    parser.add_argument("--settings", help="comma-separated subset (smoke only)")
    parser.add_argument("--methods", help="comma-separated subset (smoke only)")
    args = parser.parse_args()

    import vllm

    config = yaml.safe_load(args.config.read_text())
    if vllm.__version__ != config["engine"]["vllm"]:
        raise SystemExit(
            f"vLLM {vllm.__version__} installed, config names {config['engine']['vllm']}"
        )
    frozen = not (args.n or args.pairs or args.settings or args.methods)
    n = args.n or config["statistics"]["n_per_case"]
    pick = lambda arg, items: [x for x in items if arg is None or x in arg.split(",")]  # noqa: E731
    pairs = pick(args.pairs, list(config["oracle"]["pairs"]))
    settings = pick(args.settings, list(config["settings"]))
    methods = pick(args.methods, list(config["methods"]))
    new_tokens = config["new_tokens"]
    alpha = config["statistics"]["alpha_familywise"]
    seed = config["statistics"]["seed"]
    excludes = set(config.get("must_fail_excludes", []))
    prompt = list(DEFAULT_PROMPT)
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "report.json"

    # Build both oracle pairs first; the target weights do not depend on draft_noise.
    oracle = config["oracle"]
    built: dict[str, tuple[Any, Path]] = {}
    for pair in pairs:
        spec = OracleSpec(
            hidden_size=oracle["hidden_size"],
            intermediate_size=oracle["intermediate_size"],
            seed=oracle["seed"],
            draft_noise=oracle["pairs"][pair]["draft_noise"],
        )
        target, draft = build_oracle_pair(spec)
        pair_dir = args.out / "oracles" / pair
        target.save_pretrained(pair_dir / "target")
        draft.save_pretrained(pair_dir / "draft")
        built[pair] = (target.float().eval(), pair_dir)
    reference_target = built[pairs[0]][0]
    for pair, (target, _) in built.items():
        for a, b in zip(
            target.state_dict().values(), reference_target.state_dict().values(), strict=True
        ):
            if not torch.equal(a, b):
                raise SystemExit(f"target weights of pair {pair} differ from pair {pairs[0]}")

    greedy: list[dict[str, Any]] = []
    paths = {built[p][1]: (p, *greedy_path(built[p][0], prompt, new_tokens)) for p in pairs}

    def run_greedy(pair_dir: Path, method: str, llm: Any) -> None:  # noqa: ANN401
        family = config["methods"][method]["family"]
        name = f"{paths[pair_dir][0]}/{method}/greedy"
        if family not in ("control", "test") or any(g["name"] == name for g in greedy):
            return
        record = greedy_check(
            llm,
            prompt,
            paths[pair_dir][1],
            paths[pair_dir][2],
            config["greedy_check"]["near_tie_gap"],
        )
        record.update(name=name, family=family)
        greedy.append(record)
        _log(f"greedy {name}: {record['status']}")

    engines = Engines(config, on_build=run_greedy)
    cases: list[Case] = []
    for pair in pairs:
        _, pair_dir = built[pair]
        for method in methods:
            family = config["methods"][method]["family"]
            for mode in config["seed_modes"]:
                for name in settings:
                    if family == "must_fail" and name in excludes:
                        continue
                    cases.append(
                        Case(
                            f"{pair}/{method}/{mode}/{name}",
                            (
                                lambda d=pair_dir, m=method, s=(mode == "seeded"): vllm_engine(
                                    engines.get(d, m), seeded=s
                                )
                            ),
                            SamplingSettings(**(config["settings"][name] or {})),
                            control=family == "control",
                            must_fail=family == "must_fail",
                        )
                    )

    meta = {
        "config": str(args.config),
        "config_text": args.config.read_text(),
        "frozen": frozen,
        "n": n,
        "vllm": vllm.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    def save(suite: dict[str, Any], finished: bool) -> None:
        body = {"meta": meta, "greedy": greedy, "suite": suite}
        if finished:
            body["decision"] = decide(suite, greedy, finished=True, frozen=frozen)
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=1, default=str))
        os.replace(tmp, report_path)

    # Cases are ordered pair -> method, so each engine is built once per pair.
    suite = run_suite(
        config["name"],
        cases,
        built[pairs[0]][0],
        torch.tensor(prompt, dtype=torch.long),
        new_tokens=new_tokens,
        n=n,
        seed=seed,
        alpha=alpha,
        spec={"oracle": oracle, "engine": config["engine"]},
        progress=_log,
        checkpoint=lambda partial: save(partial, finished=False),
    )
    engines.close()
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    expected_greedy = {
        f"{p}/{m}/greedy"
        for p in pairs
        for m in methods
        if config["methods"][m]["family"] in ("control", "test")
    }
    missing = expected_greedy - {g["name"] for g in greedy}
    if missing:  # every such engine ran sampling cases, so its greedy check must exist
        raise SystemExit(f"greedy checks missing: {sorted(missing)}")
    save(suite, finished=True)
    decision = decide(suite, greedy, finished=True, frozen=frozen)
    _log(f"decision: {json.dumps(decision)}")


if __name__ == "__main__":
    main()

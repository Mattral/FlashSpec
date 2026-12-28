"""Command line: ``python -m flashspec.conformance``.

Subcommands
-----------
run            Run a suite and write a JSON report.
export-oracle  Save an oracle pair (models and tokenizer) for other engines.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel

from flashspec.conformance.check import Case, run_suite
from flashspec.conformance.live import LIVE_SUITES, SuiteSetupError, open_live_suite
from flashspec.conformance.oracle import OracleSpec, build_oracle_pair, save_oracle_pair
from flashspec.conformance.suites import DEFAULT_PROMPT, SUITES, build_suite


def _spec(args: argparse.Namespace) -> OracleSpec:
    return OracleSpec(
        seed=args.oracle_seed or 0,
        draft_noise=OracleSpec.draft_noise if args.draft_noise is None else args.draft_noise,
        logit_scale=args.logit_scale,
        eos_token_id=args.eos,
    )


def _source() -> dict[str, object]:
    """Commit and dirty flag when running from a git checkout, else empty."""
    here = Path(__file__).resolve().parent

    def git(*cmd: str) -> str:
        return subprocess.run(
            ["git", "-C", str(here), *cmd], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {}


def _engine_arguments(pairs: list[str]) -> dict[str, object]:
    """Parse ``KEY=VALUE`` pairs; a value that is not JSON is taken as text."""
    arguments: dict[str, object] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key:
            raise SuiteSetupError(f"--engine-arg needs KEY=VALUE, got {pair!r}")
        try:
            arguments[key] = json.loads(value)
        except json.JSONDecodeError:
            arguments[key] = value
    return arguments


def _run(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    try:
        arguments = _engine_arguments(args.engine_arg)
        if args.suite not in LIVE_SUITES:
            if arguments:
                raise SuiteSetupError("--engine-arg is for the vllm and sglang suites")
            spec = _spec(args)
            pair = build_oracle_pair(spec)
            return _check(args, spec, pair[0], build_suite(args.suite, *pair), None)
        if args.oracle_seed is None:
            args.oracle_seed = LIVE_SUITES[args.suite].oracle_seed
        if args.draft_noise is None:
            args.draft_noise = LIVE_SUITES[args.suite].draft_noise
        # vLLM's CPU attention and SGLang need larger attention heads than the default oracle.
        if args.new_tokens is not None and args.new_tokens < 3:
            # The engine draws the first token alone, and one more token takes one round.
            raise SuiteSetupError(f"the {args.suite} suite needs --new-tokens 3 or more")
        spec = replace(_spec(args), hidden_size=256, intermediate_size=512)
        with (
            tempfile.TemporaryDirectory(prefix="flashspec-oracle-") as folder,
            open_live_suite(args.suite, spec, Path(folder), arguments, args.seed) as opened,
        ):
            target, cases, engine = opened
            return _check(args, spec, target, cases, engine)
    except SuiteSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _check(
    args: argparse.Namespace,
    spec: OracleSpec,
    target: PreTrainedModel,
    cases: list[Case],
    engine: dict[str, object] | None,
) -> int:
    """Run the cases, write the report and print the summary."""
    if args.only:
        wanted = set(args.only)
        cases = [c for c in cases if c.name in wanted or c.control]
    # vLLM and SGLang draw the first token without drafts, so they get one more.
    new_tokens = args.new_tokens
    if new_tokens is None:
        new_tokens = 3 if engine is None else 4
    prompt = torch.tensor(DEFAULT_PROMPT, dtype=torch.long)
    saved = 0

    def save(report: dict[str, Any]) -> None:
        nonlocal saved
        saved = len(report["cases"])
        if engine is not None:
            report["engine"] = engine
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")

    try:
        report = run_suite(
            args.suite,
            cases,
            target,
            prompt,
            new_tokens=new_tokens,
            n=args.samples,
            seed=args.seed,
            alpha=args.alpha,
            spec=asdict(spec),
            progress=lambda line: print(line, file=sys.stderr, flush=True),
            checkpoint=None if engine is None else save,
        )
    except Exception:  # an engine may raise anything; keep what finished
        if engine is None:
            raise
        traceback.print_exc()
        where = f", saved in {args.out} without a verdict" if args.out and saved else ""
        print(f"error: the engine stopped after {saved} finished cases{where}", file=sys.stderr)
        return 3
    report["source"] = _source()
    save(report)
    if args.out:
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    for record in report["cases"]:
        verdict = record.get("verdict", record["status"])
        if record.get("must_fail") and verdict == "fail":
            verdict = "fail (expected)"
        p = record.get("gof", {}).get("p_value")
        p_text = f"p={p:.3g}" if p is not None else ""
        if p is not None:
            delta = record.get("delta")
            p_text += (
                f"  delta={delta:.3g}"
                if delta
                else "  one bin: only an impossible sample can fail it"
            )
        rounds = record.get("rounds")
        if rounds:
            rounds_p = f" p={rounds['p_value']:.3g}" if "p_value" in rounds else ""
            p_text += f"  rounds: {rounds.get('verdict', rounds['status'])}{rounds_p}"
        print(f"{verdict:>15}  {record['name']:<32} {p_text}", file=sys.stderr)
    for reason in report.get("invalid_reasons", []):
        print(f"invalid: {reason}", file=sys.stderr)
    for name in report.get("must_fail_not_run", []):
        print(f"must-fail control not run: {name}", file=sys.stderr)
    for name in report["rounds"]["failures"]:
        print(
            f"rounds differ from standard verification of the declared drafts: {name}",
            file=sys.stderr,
        )
    print(f"suite verdict: {report['verdict']}", file=sys.stderr)
    print(f"rounds verdict: {report['rounds']['verdict']}", file=sys.stderr)
    return 0 if report["verdict"] == "pass" and report["rounds"]["verdict"] != "fail" else 1


def _export(args: argparse.Namespace) -> int:
    path = save_oracle_pair(_spec(args), args.directory)
    print(f"wrote {path}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m flashspec.conformance``."""
    parser = argparse.ArgumentParser(prog="python -m flashspec.conformance")
    sub = parser.add_subparsers(dest="command", required=True)

    def oracle_args(p: argparse.ArgumentParser, live: bool) -> None:
        p.add_argument(
            "--oracle-seed", type=int, default=None, help="default 0" + "; sglang 3" * live
        )
        p.add_argument(
            "--draft-noise",
            type=float,
            default=None,
            help="default 0.5" + "; 0.1 for vllm and sglang" * live,
        )
        p.add_argument("--logit-scale", type=float, default=OracleSpec.logit_scale)
        p.add_argument("--eos", type=int, default=None, help="token id that ends generation")

    run = sub.add_parser("run", help="run a suite and write a JSON report")
    run.add_argument("--suite", choices=sorted([*SUITES, *LIVE_SUITES]), required=True)
    run.add_argument("--samples", type=int, default=20000, help="continuations per case")
    run.add_argument(
        "--new-tokens", type=int, default=None, help="default 3; 4 for vllm and sglang"
    )
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--alpha", type=float, default=0.01, help="family-wise alpha")
    run.add_argument("--threads", type=int, default=1)
    run.add_argument("--only", nargs="*", help="case names to run (controls always run)")
    run.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="argument for every vLLM LLM(...) or SGLang Engine(...), value as JSON; repeatable",
    )
    run.add_argument("--out", type=Path, default=None)
    oracle_args(run, live=True)
    run.set_defaults(func=_run)

    export = sub.add_parser("export-oracle", help="save an oracle pair for other engines")
    export.add_argument("directory", type=Path)
    oracle_args(export, live=False)
    export.set_defaults(func=_export)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

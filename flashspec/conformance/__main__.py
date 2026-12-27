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
from dataclasses import asdict
from pathlib import Path

import torch

from flashspec.conformance.check import run_suite
from flashspec.conformance.oracle import OracleSpec, build_oracle_pair, save_oracle_pair
from flashspec.conformance.suites import DEFAULT_PROMPT, SUITES, build_suite


def _spec(args: argparse.Namespace) -> OracleSpec:
    return OracleSpec(
        seed=args.oracle_seed,
        draft_noise=args.draft_noise,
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


def _run(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    spec = _spec(args)
    target, draft = build_oracle_pair(spec)
    cases = build_suite(args.suite, target, draft)
    if args.only:
        wanted = set(args.only)
        cases = [c for c in cases if c.name in wanted or c.control]
    prompt = torch.tensor(DEFAULT_PROMPT, dtype=torch.long)
    report = run_suite(
        args.suite,
        cases,
        target,
        prompt,
        new_tokens=args.new_tokens,
        n=args.samples,
        seed=args.seed,
        alpha=args.alpha,
        spec=asdict(spec),
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    report["source"] = _source()
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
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

    def oracle_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--oracle-seed", type=int, default=0)
        p.add_argument("--draft-noise", type=float, default=OracleSpec.draft_noise)
        p.add_argument("--logit-scale", type=float, default=OracleSpec.logit_scale)
        p.add_argument("--eos", type=int, default=None, help="token id that ends generation")

    run = sub.add_parser("run", help="run a suite and write a JSON report")
    run.add_argument("--suite", choices=sorted(SUITES), required=True)
    run.add_argument("--samples", type=int, default=20000, help="continuations per case")
    run.add_argument("--new-tokens", type=int, default=3)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--alpha", type=float, default=0.01, help="family-wise alpha")
    run.add_argument("--threads", type=int, default=1)
    run.add_argument("--only", nargs="*", help="case names to run (controls always run)")
    run.add_argument("--out", type=Path, default=None)
    oracle_args(run)
    run.set_defaults(func=_run)

    export = sub.add_parser("export-oracle", help="save an oracle pair for other engines")
    export.add_argument("directory", type=Path)
    oracle_args(export)
    export.set_defaults(func=_export)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

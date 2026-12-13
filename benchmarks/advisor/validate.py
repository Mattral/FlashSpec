"""Check the advisor's predictions against measured assisted generation (CPU).

Usage::

    python benchmarks/advisor/validate.py benchmarks/advisor/validation_cpu_1.yaml

The YAML is the pre-registration: pairs, prompts, the policy grid, the
measurement protocol and the pass rules, committed before the run. For
each pair this script

1. runs :func:`flashspec.advisor.advise` on the prompts (the prediction);
2. measures plain and assisted generation for every policy in the grid,
   interleaved per prompt, ``repeats`` times, and takes the median per
   prompt; the measured speedup of a policy is total plain time over total
   assisted time;
3. evaluates the rules and writes one JSON with everything, pass or fail.

Nothing here tunes the advisor: its parameters are fixed in the code being
validated, and the calibration it runs uses a fixed random prompt.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from flashspec.advisor import Policy, advise, assisted_generate  # noqa: E402
from flashspec.advisor.costs import synchronize  # noqa: E402
from flashspec.advisor.sampling import Sampling  # noqa: E402
from flashspec.advisor.trace import (  # noqa: E402
    neutral_generation_configs,
    plain_generation_config,
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _policies(grid: list[dict[str, Any]]) -> list[Policy]:
    return [
        Policy(int(cell["g"]), cell.get("schedule", "constant"), cell.get("conf")) for cell in grid
    ]


def _prompts(config: dict[str, Any], tokenizer: Any, chat: bool) -> list[torch.Tensor]:  # noqa: ANN401
    out = []
    for block in config["prompts"]:
        path = ROOT / "benchmarks" / "prompt_sets" / f"{block['set']}.json"
        data = json.loads(path.read_text())
        for index in block["indices"]:
            text = data["prompts"][index]["text"]
            if chat:
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], add_generation_prompt=True
                )
                ids = ids["input_ids"] if hasattr(ids, "keys") else ids
            else:
                ids = tokenizer(text)["input_ids"]
            out.append(torch.tensor(ids, dtype=torch.long))
    return out


def _time(fn: Any, device: torch.device) -> float:  # noqa: ANN401
    synchronize(device)
    start = time.perf_counter()
    fn()
    synchronize(device)
    return time.perf_counter() - start


def _measure(
    target: Any,  # noqa: ANN401
    draft: Any,  # noqa: ANN401
    prompts: list[torch.Tensor],
    policies: list[Policy],
    max_new: int,
    eos: Any,  # noqa: ANN401
    repeats: int,
    sampling: Sampling | None = None,
    seeds: int = 1,
) -> dict[str, Any]:
    """Seconds per prompt for plain and each policy, interleaved.

    Greedy: the median of ``repeats`` timings per prompt. Sampling: each
    prompt runs with ``seeds`` seeds (each seed gives a different output),
    the median of ``repeats`` timings per seed, and the mean over seeds is
    the prompt's expected time.
    """
    with neutral_generation_configs(target, draft):
        return _measure_isolated(
            target, draft, prompts, policies, max_new, eos, repeats, sampling, seeds
        )


def _measure_isolated(
    target: Any,  # noqa: ANN401
    draft: Any,  # noqa: ANN401
    prompts: list[torch.Tensor],
    policies: list[Policy],
    max_new: int,
    eos: Any,  # noqa: ANN401
    repeats: int,
    sampling: Sampling | None = None,
    seeds: int = 1,
) -> dict[str, Any]:
    names = ["plain"] + [p.label() for p in policies]
    per_prompt: dict[str, list[float]] = {n: [] for n in names}
    config = plain_generation_config(eos, max_new)
    if sampling is not None:
        for key, value in sampling.generate_kwargs().items():
            setattr(config, key, value)
    device = next(target.parameters()).device

    def seeded(fn: Any, seed: int) -> Any:  # noqa: ANN401
        def run() -> None:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                fn()

        return run

    for prompt in prompts:
        ids = prompt.view(1, -1)
        per_seed: dict[str, list[float]] = {n: [] for n in names}
        for seed in range(seeds if sampling is not None else 1):
            runs = {
                "plain": seeded(
                    lambda ids=ids: target.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config
                    ),
                    seed,
                ),
                **{
                    p.label(): seeded(
                        lambda p=p, prompt=prompt: assisted_generate(
                            target, draft, prompt, max_new, p, eos, sampling
                        ),
                        seed,
                    )
                    for p in policies
                },
            }
            if seed == 0:  # warm up once per prompt, not per seed
                for fn in runs.values():
                    fn()
            samples: dict[str, list[float]] = {n: [] for n in names}
            for rep in range(repeats):
                order = names[rep % len(names) :] + names[: rep % len(names)]
                for name in order:
                    samples[name].append(_time(runs[name], device))
            for name in names:
                per_seed[name].append(statistics.median(samples[name]))
        for name in names:
            per_prompt[name].append(statistics.fmean(per_seed[name]))
    plain_total = sum(per_prompt["plain"])
    return {
        "seconds_per_prompt": per_prompt,
        "plain_seconds": plain_total,
        "assisted_seconds": {p.label(): sum(per_prompt[p.label()]) for p in policies},
        "speedup": {p.label(): plain_total / sum(per_prompt[p.label()]) for p in policies},
    }


def _evaluate(
    rules: dict[str, Any],
    predicted: dict[str, float],
    measured: dict[str, float],
    recommended: str | None,
    predicted_seconds: dict[str, float] | None = None,
    measured_seconds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Apply the pre-registered rules to one pair.

    ``R1_accuracy.basis`` picks what the error is computed on: ``speedup``
    (predicted / measured speedup - 1; each speedup has its own plain
    baseline, timed separately) or ``assisted_seconds`` (predicted /
    measured assisted time - 1, independent of the plain baselines).
    """
    r1_rule = rules["R1_accuracy"]
    speedup_errors = {k: predicted[k] / measured[k] - 1 for k in measured}
    time_errors = (
        {k: predicted_seconds[k] / measured_seconds[k] - 1 for k in measured_seconds}
        if predicted_seconds is not None and measured_seconds is not None
        else None
    )
    basis = r1_rule.get("basis", "speedup")
    if basis == "speedup":
        errors = speedup_errors
    elif basis == "assisted_seconds" and time_errors is not None:
        errors = time_errors
    else:
        raise ValueError(f"R1 basis {basis!r} needs predicted and measured seconds")
    abs_errors = sorted(abs(e) for e in errors.values())
    median_ok = statistics.median(abs_errors) <= float(r1_rule["median_abs_relative_error"])
    max_ok = abs_errors[-1] <= float(r1_rule["max_abs_relative_error"])
    r1 = median_ok and max_ok
    best_name = max(measured, key=lambda k: measured[k])
    best = measured[best_name]
    within = float(rules["R2_decision"]["recommended_within"])
    floor = float(rules["R2_decision"]["dont_speculate_ok_if_no_cell_above"])
    if recommended is None:
        r2 = best <= floor
        r3 = True
        detail = f"advisor said do not speculate; best measured {best_name} at {best:.3f}x"
    else:
        r2 = measured[recommended] >= within * best
        r3 = measured[recommended] >= float(rules["R3_no_slowdown"]["min_measured_speedup"])
        detail = (
            f"recommended {recommended} measured {measured[recommended]:.3f}x; "
            f"best measured {best_name} {best:.3f}x"
        )
    return {
        "basis": basis,
        "relative_error": errors,
        "speedup_error": speedup_errors,
        "assisted_seconds_error": time_errors,
        "median_abs_error": statistics.median(abs_errors),
        "max_abs_error": abs_errors[-1],
        "R1_pass": r1,
        "R2_pass": r2,
        "R3_pass": r3,
        "R2_detail": detail,
        "pass": r1 and r2 and r3,
    }


def pair_dtype(config: dict[str, Any], pair: dict[str, Any]) -> str:
    """Return the pair's ``dtype`` if it sets one, else the config's (default ``float32``)."""
    return str(pair.get("dtype", config.get("dtype", "float32")))


def partial_path(out: Path) -> Path:
    """Where the report is saved after each pair, so an interrupted run keeps its finished pairs."""
    return out.with_name(out.stem + ".partial.json")


def write_report(path: Path, report: dict[str, Any]) -> None:
    """Write the report atomically: a reader never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, path)


def main() -> int:
    """Run the validation described by a pre-registered YAML."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--only", default=None, help="run one pair by name (for a smoke run)")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(int(config["threads"]))
    policies = _policies(config["grid"])
    report: dict[str, Any] = {
        "schema": 1,
        "config": str(args.config),
        "plan": config,
        "date": dt.date.today().isoformat(),
        "source": {
            "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
        },
        "platform": {
            "cpu": _cpu_model(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "threads": torch.get_num_threads(),
            "sklearn": importlib.util.find_spec("sklearn") is not None,
        },
        "pairs": [],
    }
    for pair in config["pairs"]:
        if args.only and pair["name"] != args.only:
            continue
        print(f"== {pair['name']}", file=sys.stderr, flush=True)
        dtype = getattr(torch, pair_dtype(config, pair))
        tokenizer = AutoTokenizer.from_pretrained(pair["target"])
        target = AutoModelForCausalLM.from_pretrained(pair["target"], dtype=dtype)
        draft = AutoModelForCausalLM.from_pretrained(pair["draft"], dtype=dtype)
        target.train(False)
        draft.train(False)
        prompts = _prompts(config, tokenizer, bool(pair.get("chat", False)))
        eos = target.generation_config.eos_token_id
        max_new = int(config["max_new_tokens"])
        sampling = Sampling(**config["sampling"]) if config.get("sampling") else None
        advisor_options = config.get("advisor", {})
        start = time.perf_counter()
        advice = advise(
            target,
            draft,
            prompts,
            max_new,
            eos,
            policies=policies,
            margin=float(config.get("margin", 1.05)),
            sampling=sampling,
            paths=int(advisor_options.get("paths", 2)),
            draws=int(advisor_options.get("draws", 8)),
        )
        advise_seconds = time.perf_counter() - start
        measured = _measure(
            target,
            draft,
            prompts,
            policies,
            max_new,
            eos,
            int(config["measurement"]["repeats"]),
            sampling,
            int(config["measurement"].get("seeds", 1)),
        )
        predicted = {p.policy: p.speedup for p in advice.predictions}
        verdict = _evaluate(
            config["rules"],
            predicted,
            measured["speedup"],
            advice.recommended,
            {p.policy: p.predicted_seconds for p in advice.predictions},
            measured["assisted_seconds"],
        )
        report["pairs"].append(
            {
                "name": pair["name"],
                "dtype": pair_dtype(config, pair),
                "target": pair["target"],
                "draft": pair["draft"],
                "advice": asdict(advice),
                "advise_seconds": advise_seconds,
                "measured": measured,
                "predicted_speedup": predicted,
                "evaluation": verdict,
            }
        )
        for name in predicted:
            print(
                f"  {name:<16} predicted {predicted[name]:.3f}x  measured "
                f"{measured['speedup'][name]:.3f}x  error {verdict['relative_error'][name]:+.1%}",
                file=sys.stderr,
            )
        print(
            f"  recommended {advice.recommended}; {verdict['R2_detail']}; pass={verdict['pass']}",
            file=sys.stderr,
            flush=True,
        )
        del target, draft
        if args.out:
            write_report(partial_path(args.out), {**report, "complete": False})
    report["complete"] = True
    report["pass"] = bool(report["pairs"]) and all(p["evaluation"]["pass"] for p in report["pairs"])
    if args.out:
        write_report(args.out, report)
        partial_path(args.out).unlink(missing_ok=True)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

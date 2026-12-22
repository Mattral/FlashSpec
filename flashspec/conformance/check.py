"""Run conformance cases and collect a JSON-ready report.

A case draws ``n`` continuations from one sampler under one setting and
compares them with the exact distribution. A suite runs many cases from
one seed; its verdicts use Holm-Bonferroni at a family-wise alpha, the tests
and the plain-sampling controls each in their own family. Must-fail controls are judged
at the strictest threshold any test faces (alpha over the number of tests).
If a plain-sampling control fails, the reference itself is in doubt; if a
must-fail control (an engine setting known to change the distribution)
passes, the test lacks the power it claims. Either way the suite reports
``"invalid"``.

A sampler may offer ``sample_many(prompt_ids, new_tokens, settings, n, seed)``
returning ``n`` continuations from one call; ``run_case`` uses it when present,
so engines that batch requests (vLLM) do not pay one call per sample.
"""

from __future__ import annotations

import datetime as dt
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from transformers import PreTrainedModel

from flashspec.conformance.engines import Sampler, UnsupportedSettingError
from flashspec.conformance.reference import Continuation, SamplingSettings, exact_continuations
from flashspec.conformance.stats import chi_square_gof, detectable_tv, holm, make_binning

__all__ = ["Case", "run_case", "run_suite"]


@dataclass(frozen=True)
class Case:
    """One configuration to test.

    Attributes
    ----------
    name : str
        Stable identifier, e.g. ``"assisted-static-T0.7"``.
    sampler : Callable[[], Sampler]
        Builds the sampler (lazily, so a suite can list cases cheaply).
    settings : SamplingSettings
        Sampling settings for both the reference and the sampler.
    control : bool
        True for plain-sampling controls that validate the reference.
    must_fail : bool
        True for positive controls: engine settings known to change the
        distribution. A must-fail case that passes makes the suite invalid.
    options : dict
        Engine options, recorded in the report.
    """

    name: str
    sampler: Callable[[], Sampler]
    settings: SamplingSettings
    control: bool = False
    options: tuple[tuple[str, str], ...] = ()
    must_fail: bool = False

    def __post_init__(self) -> None:
        if self.control and self.must_fail:
            raise ValueError(f"case {self.name!r} cannot be both a control and must_fail")


def run_case(
    case: Case,
    target: PreTrainedModel,
    prompt_ids: torch.Tensor,
    new_tokens: int,
    n: int,
    seed: int,
    progress: Callable[[str], None] | None = None,
    exact: Mapping[Continuation, float] | None = None,
) -> dict[str, Any]:
    """Run one case and return its result record.

    ``exact`` is the reference distribution for ``case.settings``; it is
    computed here when not given.
    """
    if exact is None:
        eos = target.generation_config.eos_token_id
        exact = exact_continuations(target, prompt_ids, new_tokens, case.settings, eos)
    binning = make_binning(exact, n)
    record: dict[str, Any] = {
        "name": case.name,
        "control": case.control,
        "must_fail": case.must_fail,
        "settings": asdict(case.settings),
        "settings_label": case.settings.label(),
        "options": dict(case.options),
        "n_planned": n,
        "bins": len(binning.probs),
        "pooled_prob": binning.probs[-1] if binning.has_other else 0.0,
        "support": len(exact),
    }
    try:
        sampler = case.sampler()
        torch.manual_seed(seed)
        start = time.perf_counter()
        sample_many = getattr(sampler, "sample_many", None)
        if sample_many is not None:
            if progress:
                progress(f"{case.name}: drawing {n} in one batch")
            batch = sample_many(prompt_ids, new_tokens, case.settings, n, seed)
            samples = [tuple(s) for s in batch]  # lists from other samplers must be hashable
            if len(samples) != n:
                raise RuntimeError(f"{case.name}: sample_many returned {len(samples)} of {n}")
        else:
            samples = []
            for i in range(n):
                samples.append(sampler(prompt_ids, new_tokens, case.settings))
                if progress and (i + 1) % max(1, n // 10) == 0:
                    progress(f"{case.name}: {i + 1}/{n}")
        elapsed = time.perf_counter() - start
    except UnsupportedSettingError as exc:
        record.update(status="unsupported", reason=str(exc))
        return record
    gof = chi_square_gof(samples, exact, binning)
    record.update(
        status="ran",
        batched=sample_many is not None,
        seconds=round(elapsed, 3),
        ms_per_sample=round(1000 * elapsed / n, 3),
        gof=asdict(gof),
        passed_alone=gof.passed_alone,
    )
    return record


def _versions() -> dict[str, str]:
    import transformers

    import flashspec

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "flashspec": getattr(flashspec, "__version__", "unknown"),
    }


def run_suite(
    name: str,
    cases: Sequence[Case],
    target: PreTrainedModel,
    prompt_ids: torch.Tensor,
    new_tokens: int,
    n: int,
    seed: int,
    alpha: float = 0.01,
    spec: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run every case and apply Holm-Bonferroni to each family.

    ``checkpoint``, if given, receives the partial report (cases so far, no
    verdicts) after every case, so a long run can be saved as it goes.

    Returns
    -------
    dict
        The report: the pre-registered plan (alpha, n, seed, prompt, cases),
        versions, one record per case and the suite verdict.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    report: dict[str, Any] = {
        "schema": 3,  # 2: must-fail controls, per-bin counts; 3: delta, untested
        "suite": name,
        "date": dt.date.today().isoformat(),
        "plan": {
            "alpha_familywise": alpha,
            "correction": "holm",
            "test": "one-sample Pearson chi-square, bins fixed from the exact pmf",
            "n_per_case": n,
            "seed": seed,
            "new_tokens": new_tokens,
            "prompt_ids": prompt_ids.reshape(-1).tolist(),
            "cases": [c.name for c in cases],
        },
        "oracle": spec or {},
        "versions": _versions(),
        "cases": [],
    }
    eos = target.generation_config.eos_token_id
    references: dict[SamplingSettings, Mapping[Continuation, float]] = {}
    for index, case in enumerate(cases):
        if progress:
            progress(f"[{index + 1}/{len(cases)}] {case.name} ({case.settings.label()})")
        if case.settings not in references:  # depends on the settings only, not the engine
            references[case.settings] = exact_continuations(
                target, prompt_ids, new_tokens, case.settings, eos
            )
        report["cases"].append(
            run_case(
                case,
                target,
                prompt_ids,
                new_tokens,
                n,
                seed + index,
                progress,
                exact=references[case.settings],
            )
        )
        if checkpoint is not None:
            checkpoint(report)

    def family(r: dict[str, Any]) -> str:
        return "control" if r["control"] else ("must_fail" if r["must_fail"] else "test")

    def p_value(r: dict[str, Any]) -> float:
        return 0.0 if r["gof"]["impossible_samples"] else float(r["gof"]["p_value"])

    ran = [r for r in report["cases"] if r["status"] == "ran"]
    for name in ("control", "test"):
        members = [r for r in ran if family(r) == name]
        for record, reject in zip(members, holm([p_value(r) for r in members], alpha), strict=True):
            record["verdict"] = "fail" if reject else "pass"
    # A must-fail control shows the tests' power only if it is rejected at the
    # strictest threshold any test faces: alpha divided by the number of tests.
    tests_ran = sum(family(r) == "test" for r in ran)
    must_fail_alpha = alpha / max(1, tests_ran)
    for record in (r for r in ran if family(r) == "must_fail"):
        record["verdict"] = "fail" if p_value(record) <= must_fail_alpha else "pass"
    invalid = [
        f"plain-sampling control failed: {r['name']}"
        for r in ran
        if family(r) == "control" and r["verdict"] == "fail"
    ]
    invalid += [
        f"must-fail control passed: {r['name']}"
        for r in ran
        if family(r) == "must_fail" and r["verdict"] == "pass"
    ]
    # The strictest Holm threshold of each family sets what its cases can detect.
    controls_ran = sum(family(r) == "control" for r in ran)
    strictest = {
        "control": alpha / max(1, controls_ran),
        "test": must_fail_alpha,
        "must_fail": must_fail_alpha,
    }
    for record in ran:
        record["delta"] = detectable_tv(record["gof"]["df"], n, strictest[family(record)])
    if tests_ran == 0:
        invalid.append("no test case ran")
    declared = [r for r in report["cases"] if r["must_fail"]]
    if declared and not any(family(r) == "must_fail" for r in ran):
        invalid.append("must-fail controls were declared but none ran")
    failures = [r["name"] for r in ran if family(r) == "test" and r["verdict"] == "fail"]
    # One bin over several possible continuations: the chi-square test cannot reject,
    # so a case without impossible samples was not tested. With a single possible
    # continuation the impossible-sample rule is a complete check.
    for record in ran:
        one_bin = record["gof"]["df"] <= 0 and record["support"] > 1
        if one_bin and family(record) != "must_fail" and record["verdict"] == "pass":
            record["verdict"] = "untested"
    untested = [r["name"] for r in ran if family(r) == "test" and r["verdict"] == "untested"]
    if untested and not failures:  # a failure stands on its own evidence
        invalid.append(
            f"{len(untested)} of {tests_ran} test cases cannot reject at n={n} "
            f"(one bin; use more samples): {', '.join(untested)}"
        )
    report["verdict"] = "invalid" if invalid else ("fail" if failures else "pass")
    report["invalid_reasons"] = invalid
    report["must_fail_alpha"] = must_fail_alpha
    report["must_fail_not_run"] = [
        r["name"] for r in report["cases"] if r["must_fail"] and r["status"] != "ran"
    ]
    report["failures"] = failures
    report["untested"] = untested
    return report

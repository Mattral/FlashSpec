"""Run conformance cases and collect a JSON-ready report.

A case draws ``n`` continuations from one sampler under one setting and
compares them with the exact distribution. A suite runs many cases from
one seed; its verdicts use Holm-Bonferroni at a family-wise alpha, with
plain-sampling controls kept in their own family. If a control fails, the
reference itself is in doubt and the suite reports ``"invalid"``.
"""

from __future__ import annotations

import datetime as dt
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from transformers import PreTrainedModel

from flashspec.conformance.engines import Sampler, UnsupportedSettingError
from flashspec.conformance.reference import SamplingSettings, exact_continuations
from flashspec.conformance.stats import chi_square_gof, holm, make_binning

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
    options : dict
        Engine options, recorded in the report.
    """

    name: str
    sampler: Callable[[], Sampler]
    settings: SamplingSettings
    control: bool = False
    options: tuple[tuple[str, str], ...] = ()


def run_case(
    case: Case,
    target: PreTrainedModel,
    prompt_ids: torch.Tensor,
    new_tokens: int,
    n: int,
    seed: int,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run one case and return its result record."""
    eos = target.generation_config.eos_token_id
    exact = exact_continuations(target, prompt_ids, new_tokens, case.settings, eos)
    binning = make_binning(exact, n)
    record: dict[str, Any] = {
        "name": case.name,
        "control": case.control,
        "settings": asdict(case.settings),
        "settings_label": case.settings.label(),
        "options": dict(case.options),
        "n_planned": n,
        "bins": len(binning.probs),
        "support": len(exact),
    }
    try:
        sampler = case.sampler()
        torch.manual_seed(seed)
        samples = []
        start = time.perf_counter()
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
) -> dict[str, Any]:
    """Run every case and apply Holm-Bonferroni to each family.

    Returns
    -------
    dict
        The report: the pre-registered plan (alpha, n, seed, prompt, cases),
        versions, one record per case and the suite verdict.
    """
    report: dict[str, Any] = {
        "schema": 1,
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
    for index, case in enumerate(cases):
        if progress:
            progress(f"[{index + 1}/{len(cases)}] {case.name} ({case.settings.label()})")
        report["cases"].append(
            run_case(case, target, prompt_ids, new_tokens, n, seed + index, progress)
        )

    for control in (True, False):
        ran = [r for r in report["cases"] if r["status"] == "ran" and r["control"] is control]
        rejected = holm(
            [0.0 if r["gof"]["impossible_samples"] else r["gof"]["p_value"] for r in ran], alpha
        )
        for record, reject in zip(ran, rejected, strict=True):
            record["verdict"] = "fail" if reject else "pass"
    controls_ok = all(
        r.get("verdict") == "pass" for r in report["cases"] if r["control"] and r["status"] == "ran"
    )
    failures = [
        r["name"] for r in report["cases"] if r.get("verdict") == "fail" and not r["control"]
    ]
    report["verdict"] = "invalid" if not controls_ok else ("fail" if failures else "pass")
    report["failures"] = failures
    return report

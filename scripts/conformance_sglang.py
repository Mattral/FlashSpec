"""Run a pre-registered SGLang conformance check (conformance_sglang_1b.yaml and 1c in configs).

Needs SGLang (the version the config names) and a CUDA GPU:

    python scripts/conformance_sglang.py --config CONFIG --out OUT

The report (OUT/report.json) is written after every case. ``--n``, ``--settings`` and
``--methods`` shrink the run for smoke tests; any of them marks the report
``frozen: false``, and only a frozen report answers the question.

The verdict follows the config's decision rule (``decide`` and ``known_issue``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flashspec.conformance import (  # noqa: E402
    Case,
    OracleSpec,
    SamplingSettings,
    build_oracle_pair,
    chi_square_gof,
    exact_continuations,
    make_binning,
    run_suite,
    sglang_engine,
)
from flashspec.conformance.suites import DEFAULT_PROMPT  # noqa: E402
from scripts import conformance_vllm as shared  # noqa: E402  (imports no vLLM)


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Recording:
    """Pass calls through to an engine and add up its per-request speculation counters."""

    FIELDS = {
        "spec_num_proposed_drafts": "draft_tokens",
        "spec_num_correct_drafts": "accepted_tokens",
        "spec_verify_ct": "verify_steps",
    }

    def __init__(self, engine: Any) -> None:  # noqa: ANN401
        self.engine = engine
        self.server_args = engine.server_args  # the adapter reads the speculation method
        self.totals: Counter[str] = Counter()

    def flush_cache(self) -> Any:  # noqa: ANN401
        """Flush the engine's caches."""
        result = self.engine.flush_cache()
        self.totals["flushes"] += bool(result.success)
        return result

    def generate(self, **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        """Generate and count."""
        outputs: list[dict[str, Any]] = self.engine.generate(**kwargs)
        self.totals["requests"] += len(outputs)
        for out in outputs:
            for field, name in self.FIELDS.items():
                self.totals[name] += int(out["meta_info"].get(field, 0))
        return outputs


class Engines:
    """Keep one SGLang engine alive at a time and rebuild only when the key changes.

    ``on_build(pair, method, engine)`` runs once per new engine (the greedy check).
    """

    def __init__(
        self,
        config: dict[str, Any],
        dirs: dict[str, Path],
        seeds: dict[tuple[str, str], int],
        on_build: Any,  # noqa: ANN401
    ) -> None:
        self.config, self.dirs, self.seeds, self.on_build = config, dirs, seeds, on_build
        self.key: tuple[str, str] | None = None
        self.engine: Recording | None = None

    def get(self, pair: str, method: str) -> Recording:
        """Return the engine for this pair and method, building it if needed."""
        import sglang

        key = (pair, method)
        if key != self.key or self.engine is None:
            self.close()
            kwargs = {**self.config["engine"]["kwargs"], **self.config["methods"][method]["kwargs"]}
            if kwargs.get("speculative_algorithm") == "STANDALONE":
                kwargs["speculative_draft_model_path"] = str(self.dirs[pair] / "draft")
            _log(f"engine: building {pair}/{method}")
            self.engine = Recording(
                sglang.Engine(
                    model_path=str(self.dirs[pair] / "target"),
                    random_seed=self.seeds[key],
                    **kwargs,
                )
            )
            self.key = key
            _log(f"engine: ready {pair}/{method}")
            self.on_build(pair, method, self.engine)
        return self.engine

    def close(self) -> None:
        """Shut the live engine down."""
        if self.engine is not None:
            self.engine.engine.shutdown()
        self.engine = None
        self.key = None


class Observed:
    """Wrap a sampler; store its counters and, per position, the counts of each token."""

    def __init__(self, sampler: Any, engine: Recording, sink: dict[str, Any], name: str) -> None:  # noqa: ANN401
        self.sampler, self.engine, self.sink, self.name = sampler, engine, sink, name

    def sample_many(self, *args: Any, **kwargs: Any) -> list[tuple[int, ...]]:  # noqa: ANN401
        """Draw the case and store what the engine reported about it."""
        before = Counter(self.engine.totals)
        samples: list[tuple[int, ...]] = self.sampler.sample_many(*args, **kwargs)
        after = self.engine.totals
        record: dict[str, Any] = {k: after[k] - before[k] for k in after}
        width = max(len(s) for s in samples)
        record["token_counts"] = [
            {str(t): c for t, c in sorted(Counter(s[i] for s in samples if len(s) > i).items())}
            for i in range(width)
        ]
        self.sink[self.name] = record
        return samples

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[int, ...]:  # noqa: ANN401
        """Draw one sample (unused by run_suite when sample_many exists)."""
        return tuple(self.sampler(*args, **kwargs))


def marginal(exact: dict[tuple[int, ...], float], position: int, token: int) -> float:
    """Return the exact probability of ``token`` at ``position`` (counted from 1)."""
    return sum(p for ids, p in exact.items() if ids[position - 1] == token)


def excess_z(count: int, n: int, p: float) -> float:
    """Return how many standard errors ``count`` out of ``n`` lies above probability ``p``."""
    if not 0 < p < 1:
        return 0.0 if count == n * p else float("inf")
    return float((count - n * p) / (n * p * (1 - p)) ** 0.5)


def padded_pairs(
    pairs: dict[tuple[int, ...], float], trees: dict[Any, dict[str, Any]]
) -> dict[tuple[int, ...], float]:
    """Predict the first two tokens under the padding mechanism of the known issue.

    ``pairs`` is the exact distribution of (token 1, token 2). ``trees`` gives, for each
    first token, the root's real child (or None) and the number of token-0 pads.
    """
    first: dict[int, float] = {}
    for (a, _), p in pairs.items():
        first[a] = first.get(a, 0.0) + p
    out: dict[tuple[int, ...], float] = {}
    for a, mass in first.items():
        target = {ids[1]: p / mass for ids, p in pairs.items() if ids[0] == a}
        tree = trees.get(a, trees["default"])
        drawn = {}
        if tree["child"] is not None:
            drawn[tree["child"]] = target.get(tree["child"], 0.0)
        drawn[0] = min(tree["pads"] * target.get(0, 0.0), 1.0 - sum(drawn.values()))
        left = max(0.0, 1.0 - sum(drawn.values()))
        rest = {t: p for t, p in target.items() if t not in drawn}
        scale = left / sum(rest.values()) if rest else 0.0
        for t, p in [*drawn.items(), *((t, p * scale) for t, p in rest.items())]:
            if p > 0:
                out[(a, t)] = mass * p
    return out


def probe_result(
    samples: list[tuple[int, ...]],
    pairs: dict[tuple[int, ...], float],
    predicted: dict[tuple[int, ...], float],
) -> dict[str, Any]:
    """Compare probe samples with the reference and with the padding prediction."""
    n = len(samples)
    return {
        "n": n,
        "p_reference": chi_square_gof(samples, pairs, make_binning(pairs, n)).p_value,
        "p_predicted": chi_square_gof(samples, predicted, make_binning(predicted, n)).p_value,
        "pair_counts": {f"{a},{b}": c for (a, b), c in sorted(Counter(samples).items())},
    }


def known_issue(
    rule: dict[str, Any],
    suite: dict[str, Any],
    z_scores: dict[str, float],
    probes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Apply the config's ``known_issue`` rule.

    ``z_scores`` maps case names to :func:`excess_z`, ``probes`` maps methods to
    :func:`probe_result`.
    """
    outcome = "unclear"
    subject, comparison = probes.get(rule["method"]), probes.get(rule["comparison_method"])
    if subject and comparison and comparison["p_reference"] >= rule["p_min"]:
        fits_reference = subject["p_reference"] >= rule["p_min"]
        fits_prediction = subject["p_predicted"] >= rule["p_min"]
        if fits_prediction and not fits_reference:
            outcome = "reproduced"
        elif fits_reference and not fits_prediction:
            outcome = "not_reproduced"
    attributed = [
        name
        for name in suite.get("failures", [])
        if outcome == "reproduced"
        and name.split("/")[1] == rule["method"]
        and z_scores.get(name, 0.0) >= rule["min_z"]
    ]
    return {"issue": rule["issue"], "outcome": outcome, "attributed": attributed}


def final_decision(decision: dict[str, Any], issue: dict[str, Any]) -> dict[str, Any]:
    """Split the findings into attributed and new ones and set the verdict."""
    new = [name for name in decision["findings"] if name not in issue["attributed"]]
    out = {**decision, "known_issue": issue, "new_findings": new}
    if decision["verdict"] == "FINDING" and not new:  # attribution needs a reproduction
        out["verdict"] = "KNOWN_BUG_REPRODUCTION"
    return out


def build_plan(
    config: dict[str, Any], methods: list[str], settings: list[str]
) -> list[dict[str, Any]]:
    """List the cases in order (method, pair, store, seed mode, setting)."""
    plan = []
    for method in methods:
        spec = config["methods"][method]
        speculative = "speculative_algorithm" in spec["kwargs"]
        for pair in spec["pairs"]:
            for store in spec["stores"]:
                for mode in spec["seed_modes"]:
                    for setting in settings:
                        if (
                            spec["family"] == "must_fail"
                            and setting in config["must_fail_excludes"]
                        ):
                            continue
                        if speculative and setting in config["speculation_excludes"]:
                            continue
                        plan.append(
                            {
                                "name": f"{pair}/{method}/{store}/{mode}/{setting}",
                                "pair": pair,
                                "method": method,
                                "cold": store == "cold",
                                "seeded": mode == "seeded",
                                "setting": setting,
                                "family": spec["family"],
                                "speculative": speculative,
                            }
                        )
    return plan


def main() -> None:
    """Run the check and write OUT/report.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, help="override n_per_case (smoke only)")
    parser.add_argument("--settings", help="comma-separated subset (smoke only)")
    parser.add_argument("--methods", help="comma-separated subset (smoke only)")
    args = parser.parse_args()

    import sglang

    config = yaml.safe_load(args.config.read_text())
    if sglang.__version__ != config["engine"]["sglang"]:
        raise SystemExit(
            f"SGLang {sglang.__version__} installed, config names {config['engine']['sglang']}"
        )
    patch = os.environ.get("SGLANG_PATCH")
    if patch != config["engine"].get("patch"):
        raise SystemExit(f"SGLang patch {patch!r}, config names {config['engine'].get('patch')!r}")
    for key, value in config["engine"]["env"].items():
        if os.environ.get(key) != value:
            raise SystemExit(f"the config requires {key}={value}")
    frozen = not (args.n or args.settings or args.methods)
    n = args.n or config["statistics"]["n_per_case"]

    def pick(arg: str | None, items: list[str]) -> list[str]:
        chosen = items if arg is None else arg.split(",")
        if unknown := set(chosen) - set(items):
            raise SystemExit(f"unknown names: {sorted(unknown)}")
        return [x for x in items if x in chosen]

    settings = pick(args.settings, list(config["settings"]))
    methods = pick(args.methods, list(config["methods"]))
    plan = build_plan(config, methods, settings)
    if frozen:
        counts = dict(Counter(c["family"] for c in plan))
        if counts != config["expected_cases"]:
            raise SystemExit(f"cases {counts} differ from the config {config['expected_cases']}")

    prompt = list(DEFAULT_PROMPT)
    new_tokens = config["new_tokens"]
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "report.json"

    oracle = config["oracle"]
    dtype = config["engine"]["kwargs"]["dtype"]
    dirs: dict[str, Path] = {}
    targets: dict[str, Any] = {}
    for pair, pinned in oracle["pairs"].items():
        target, draft = build_oracle_pair(
            OracleSpec(
                hidden_size=oracle["hidden_size"],
                intermediate_size=oracle["intermediate_size"],
                seed=oracle["seed"],
                draft_noise=pinned["draft_noise"],
            )
        )
        got = {
            "target": shared.weights_sha256(target),
            "draft": shared.weights_sha256(draft),
        }
        if got != pinned["sha256"]:
            raise SystemExit(
                f"oracle {pair} weights differ from the config: {got} "
                f"(CPU dispatch {torch.backends.cpu.get_cpu_capability()}; the hashes need AVX2)"
            )
        # Round to the engine's dtype first and load the reference from the saved files, so it
        # uses the weights SGLang serves. Casting the model in memory instead would also round
        # its rotary frequencies, which are not weights and which SGLang computes itself.
        target, draft = (m.to(getattr(torch, dtype)) for m in (target, draft))
        dirs[pair] = args.out / "oracles" / pair
        target.save_pretrained(dirs[pair] / "target")
        draft.save_pretrained(dirs[pair] / "draft")
        targets[pair] = AutoModelForCausalLM.from_pretrained(
            dirs[pair] / "target", dtype=torch.float32
        ).eval()
    hashes = {p["sha256"]["target"] for p in oracle["pairs"].values()}
    if len(hashes) != 1:
        raise SystemExit("the pairs must share one target: the suite has one reference")
    target = targets[next(iter(targets))]
    expected, gaps = shared.greedy_path(target, prompt, new_tokens)

    rule = config["known_issue"]
    pairs = exact_continuations(target, torch.tensor(prompt), 2, SamplingSettings(), None)
    predicted = padded_pairs(pairs, rule["trees"])
    probes: dict[str, dict[str, Any]] = {}
    greedy: list[dict[str, Any]] = []

    def on_build(pair: str, method: str, engine: Recording) -> None:
        run_greedy(pair, method, engine)
        if method in (rule["method"], rule["comparison_method"]):
            size = min(n, rule["n"])
            solo = sglang_engine(engine, seeded=False, flush_every=1)
            samples = solo.sample_many(  # type: ignore[attr-defined]
                torch.tensor(prompt), 2, SamplingSettings(), size, 0
            )
            probes[method] = probe_result(samples, pairs, predicted)
            shown = {k: v for k, v in probes[method].items() if k != "pair_counts"}
            _log(f"probe {method}: {shown}")

    def run_greedy(pair: str, method: str, engine: Recording) -> None:
        family = config["methods"][method]["family"]
        if family == "must_fail":
            return
        out = engine.generate(
            input_ids=[prompt],
            sampling_params=[
                {"temperature": 0.0, "max_new_tokens": new_tokens, "ignore_eos": True}
            ],
        )
        record = shared.compare_greedy(
            list(out[0]["output_ids"]), expected, gaps, config["greedy_check"]["near_tie_gap"]
        )
        record.update(name=f"{pair}/{method}/greedy", family=family)
        greedy.append(record)
        _log(f"greedy {record['name']}: {record['status']}")

    seed = config["statistics"]["seed"]
    # One engine seed per (pair, method), fixed by the config order, not by the subset run.
    engine_seeds = {
        key: 1000 * seed + index
        for index, key in enumerate(
            (pair, method) for method, spec in config["methods"].items() for pair in spec["pairs"]
        )
    }
    engines = Engines(config, dirs, engine_seeds, on_build)
    counters: dict[str, Any] = {}

    def sampler(case: dict[str, Any]) -> Observed:
        engine = engines.get(case["pair"], case["method"])
        inner = sglang_engine(
            engine,
            seeded=case["seeded"],
            flush_every=config["cold_group"] if case["cold"] else None,
        )
        return Observed(inner, engine, counters, case["name"])

    cases = [
        Case(
            c["name"],
            lambda c=c: sampler(c),  # type: ignore[misc]
            SamplingSettings(**config["settings"][c["setting"]]),
            control=c["family"] == "control",
            must_fail=c["family"] == "must_fail",
        )
        for c in plan
    ]
    meta: dict[str, Any] = {
        "config": str(args.config),
        "config_text": args.config.read_text(),
        "frozen": frozen,
        "n": n,
        "flashspec_commit": os.environ.get("FLASHSPEC_COMMIT"),
        "sglang": sglang.__version__,
        "sglang_patch": patch,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "flashinfer": shared._version("flashinfer-python"),
        "transformers": __import__("transformers").__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "engine_seeds": {f"{p}/{m}": v for (p, m), v in engine_seeds.items()},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    marginals = {
        name: marginal(
            exact_continuations(
                target,
                torch.tensor(prompt),
                new_tokens,
                SamplingSettings(**config["settings"][name]),
                None,
            ),
            position=2,
            token=0,
        )
        for name in settings
    }

    def save(suite: dict[str, Any], finished: bool) -> None:
        body = {
            "meta": meta,
            "greedy": greedy,
            "probes": probes,
            "counters": counters,
            "suite": suite,
        }
        if finished:
            z_scores = {}
            for c in plan:
                counts = counters.get(c["name"], {}).get("token_counts")
                if counts:
                    count = counts[1].get("0", 0)  # token 0 at position 2
                    z_scores[c["name"]] = excess_z(count, n, marginals[c["setting"]])
            speculative = {c["name"] for c in plan if c["speculative"]}
            decision = shared.decide(suite, greedy, counters, speculative, frozen=frozen)
            body["marginals"] = marginals
            body["z_scores"] = z_scores
            body["decision"] = final_decision(decision, known_issue(rule, suite, z_scores, probes))
            _log(f"decision: {json.dumps(body['decision'])}")
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=1, default=str))
        os.replace(tmp, report_path)

    try:
        suite = run_suite(
            config["name"],
            cases,
            target,
            torch.tensor(prompt, dtype=torch.long),
            new_tokens=new_tokens,
            n=n,
            seed=seed,
            alpha=config["statistics"]["alpha_familywise"],
            spec={"oracle": oracle, "engine": config["engine"]},
            progress=_log,
            checkpoint=lambda partial: save(partial, finished=False),
        )
    finally:
        engines.close()
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    planned_greedy = {
        f"{c['pair']}/{c['method']}/greedy" for c in plan if c["family"] != "must_fail"
    }
    missing = planned_greedy - {g["name"] for g in greedy}
    if missing:
        raise SystemExit(f"greedy checks missing: {sorted(missing)}")
    save(suite, finished=True)


if __name__ == "__main__":
    main()

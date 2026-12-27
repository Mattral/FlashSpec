"""Run a pre-registered vLLM conformance check (benchmarks/configs/conformance_vllm_*.yaml).

Needs vLLM (the version the config names) and, for the frozen run, a GPU:

    python scripts/conformance_vllm.py --config benchmarks/configs/conformance_vllm_1.yaml --out OUT

The report (OUT/report.json) is written after every case. ``--n``, ``--seed``, ``--pairs``,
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
import collections
import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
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
from flashspec.conformance.engines import _request_seeds  # noqa: E402
from flashspec.conformance.suites import DEFAULT_PROMPT  # noqa: E402
from scripts.vllm_mistakes import EXTENSION  # noqa: E402
from scripts.vllm_patch import require_patched  # noqa: E402


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Engines:
    """Keep one vLLM engine alive at a time (memory) and rebuild only when the key changes.

    ``on_build(pair_dir, method, llm)`` runs once per new engine (the greedy check).
    Each (pair, method) gets its own engine seed from ``seeds``: vLLM draws the
    seeds of unseeded requests from numpy, reseeded with the engine seed after
    start-up, so a shared engine seed would give every engine the same draws.
    """

    def __init__(
        self,
        config: dict[str, Any],
        seeds: dict[tuple[str, str], int],
        on_build: Any = None,  # noqa: ANN401
    ) -> None:
        self.config = config
        self.seeds = seeds
        self.on_build = on_build
        self.key: tuple[str, str] | None = None
        self.llm: Any = None

    def get(self, pair_dir: Path, method: str) -> Any:  # noqa: ANN401
        """Return the engine for this pair and method, building it if needed."""
        from vllm import LLM

        key = (pair_dir.name, method)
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
                "disable_log_stats": False,  # keeps the speculative-decoding counters
                "seed": self.seeds[key],
            }
            if eng.get("cudagraph_metrics"):
                kwargs["cudagraph_metrics"] = True
            kwargs.update(self.config["methods"][method].get("engine_kwargs", {}))
            spec = self.config["methods"][method]["spec"]
            if spec is not None:
                kwargs["speculative_config"] = speculative_config(spec, eng, pair_dir)
            mistake = self.config["methods"][method].get("mistake")
            if mistake is not None:
                if self.config["methods"][method]["family"] != "must_fail":
                    raise ValueError(f"{method}: only a must-fail control may have a mistake")
                kwargs["worker_extension_cls"] = EXTENSION
            _log(f"engine: building {method} for {pair_dir.name}")
            self.llm = LLM(**kwargs)
            if mistake is not None:
                self.llm.collective_rpc("draft_at_wrong_temperature", args=(mistake,))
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


def speculative_config(
    spec: dict[str, Any], engine: dict[str, Any], pair_dir: Path
) -> dict[str, Any]:
    """Build vLLM's ``speculative_config``; only method "draft_model" gets the oracle's draft."""
    config = {
        "method": "draft_model",
        "num_speculative_tokens": engine["num_speculative_tokens"],
        **spec,
    }
    if config["method"] == "draft_model":
        config["model"] = str(pair_dir / "draft")
    return config


def plan_methods(
    config: dict[str, Any], pairs: list[str], methods: list[str], settings: list[str]
) -> list[tuple[str, str, str, str]]:
    """List the (pair, method, seed mode, setting) of every case, in run order.

    A method may name its own ``pairs`` and ``settings``; otherwise it runs with all of
    them. ``must_fail_excludes`` lists settings that must-fail methods skip.
    """
    excludes = set(config.get("must_fail_excludes", []))
    plan = []
    for pair in pairs:
        for method in methods:
            spec = config["methods"][method]
            if pair not in spec.get("pairs", pairs):
                continue
            for mode in spec["seed_modes"]:
                for name in settings:
                    if name not in spec.get("settings", settings):
                        continue
                    if spec["family"] == "must_fail" and name in excludes:
                        continue
                    plan.append((pair, method, mode, name))
    return plan


class Dropping:
    """Must-fail control: ask the engine for the settings without the named ones."""

    def __init__(self, sampler: Any, names: list[str]) -> None:  # noqa: ANN401
        self.sampler, self.names = sampler, names

    def sample_many(
        self,
        prompt_ids: torch.Tensor,
        new_tokens: int,
        settings: SamplingSettings,
        n: int,
        seed: int,
    ) -> list[tuple[int, ...]]:
        """Draw the batch with ``names`` switched off."""
        if not any(getattr(settings, name) for name in self.names):
            raise ValueError(f"none of {self.names} is on, so nothing would be dropped")
        off = replace(settings, **dict.fromkeys(self.names))
        return list(self.sampler.sample_many(prompt_ids, new_tokens, off, n, seed))


class Mixed:
    """Send a request with other settings after each drawn one and drop its output.

    vLLM keeps settings such as the draft temperature per request slot. When every request of
    a case has the same settings, reading another request's slot changes nothing.
    ``companions`` are the vLLM ``SamplingParams`` arguments of the added requests, in turn.
    """

    def __init__(self, sampler: Any, companions: list[dict[str, Any]]) -> None:  # noqa: ANN401
        self.sampler, self.companions = sampler, companions

    def sample_many(
        self,
        prompt_ids: torch.Tensor,
        new_tokens: int,
        settings: SamplingSettings,
        n: int,
        seed: int,
    ) -> list[tuple[int, ...]]:
        """Draw ``n`` samples with ``settings``; the companions use the next ``n`` seeds."""
        from vllm import SamplingParams

        seeds = _request_seeds(seed, 2 * n, True)
        params = []
        for i in range(n):
            params.append(self.sampler._params(settings, new_tokens, seeds[i]))
            other = self.companions[i % len(self.companions)]
            params.append(
                SamplingParams(
                    n=1, max_tokens=new_tokens, seed=seeds[n + i], detokenize=False, **other
                )
            )
        return list(self.sampler._draw(prompt_ids, params)[::2])


class GraphBatches:
    """Count the target model's batches by the CUDA graph mode vLLM ran them in.

    vLLM reports the mode of every batch (FULL, PIECEWISE or NONE) in its scheduler stats when
    ``cudagraph_metrics`` is on. Steps that run no tokens, such as the one after the last request
    of a call, have no mode; they are counted as ``no_batch``. The draft model's own forward
    passes are not in these stats.
    """

    def __init__(self) -> None:
        self.modes: collections.Counter[str] = collections.Counter()

    def attach(self, llm: Any) -> None:  # noqa: ANN401
        """Read the stats of every engine step before vLLM's own loggers do."""
        manager = llm.llm_engine.logger_manager
        original = manager.record

        def record(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            stats = kwargs["scheduler_stats"]
            if stats is not None:
                graph = stats.cudagraph_stats
                mode = "no_batch" if graph is None else graph.runtime_mode.rsplit(".", 1)[-1]
                self.modes[mode] += 1
            return original(*args, **kwargs)

        manager.record = record


def graph_reasons(name: str, batches: dict[str, int], floor: dict[str, float] | None) -> list[str]:
    """Say why a case's batches break its rule: least shares per mode, or None for no graphs.

    ``any`` is the share of batches run with a graph of either kind.
    """
    batches = {k: v for k, v in batches.items() if k != "no_batch"}
    total = sum(batches.values())
    on_graph = batches.get("FULL", 0) + batches.get("PIECEWISE", 0)
    if total == 0:
        return [f"graph use not recorded: {name}"]
    if floor is None:
        ran_eager = batches.get("NONE", 0) == total
        return [] if ran_eager else [f"batches with graphs in an engine without: {name} {batches}"]
    shares = {k: (on_graph if k == "any" else batches.get(k, 0)) / total for k in floor}
    if all(shares[k] >= least for k, least in floor.items()):
        return []
    return [f"too few batches with graphs: {name} {batches}, needs shares {floor}"]


def engine_info(
    llm: Any,  # noqa: ANN401
    enforce_eager: bool,
    spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read the CUDA graph mode vLLM resolved for a built engine.

    When ``spec`` sets ``draft_temperature_scale``, also read the scale in the engine's config.
    That only shows that vLLM took the argument; ``expected_accept`` shows that it was used.
    """
    config = getattr(getattr(llm, "llm_engine", None), "vllm_config", None)
    compilation = getattr(config, "compilation_config", None)
    mode = getattr(compilation, "cudagraph_mode", None)
    info = {
        "enforce_eager": enforce_eager,
        "cudagraph_mode": getattr(mode, "name", mode),
        "cudagraph_capture_sizes": getattr(compilation, "cudagraph_capture_sizes", None),
    }
    if spec is not None and "draft_temperature_scale" in spec:
        held = getattr(config, "speculative_config", None)
        info["draft_temperature_scale"] = {
            "config": spec["draft_temperature_scale"],
            "engine": getattr(held, "draft_temperature_scale", None),
        }
    return info


def weights_sha256(model: torch.nn.Module) -> str:
    """Hash every parameter and buffer (name, dtype, shape, bytes) in name order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        digest.update(t.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def spec_counters(llm: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return vLLM's cumulative speculative-decoding counters (empty without speculation)."""
    out: dict[str, Any] = {}
    for metric in llm.get_metrics():
        if not metric.name.startswith("vllm:spec_decode_num_"):
            continue
        name = metric.name.removeprefix("vllm:spec_decode_num_")
        vector = getattr(metric, "values", None)
        if vector is not None:  # per-position vector
            out[name] = [int(v) for v in vector]
        elif name.endswith("_per_pos"):  # one counter per position label
            position = int(metric.labels.get("position", 0))
            out.setdefault(name, {})[position] = int(metric.value)
        else:
            out[name] = out.get(name, 0) + int(metric.value)
    for name, value in out.items():
        if isinstance(value, dict):
            out[name] = [value[i] for i in sorted(value)]
    return out


def _delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in after.items():
        old = before.get(name, [0] * len(value) if isinstance(value, list) else 0)
        out[name] = (
            [a - b for a, b in zip(value, old, strict=True)]
            if isinstance(value, list)
            else value - old
        )
    return out


class FusedRows:
    """Count the rows FlashInfer's fused top-k/top-p sampler draws.

    The wrapper replaces ``flashinfer_sample`` in vLLM's GPU sampler module, so it
    only sees draws made in this process: the engine must run in-process
    (``VLLM_ENABLE_V1_MULTIPROCESSING=0``).
    """

    def __init__(self) -> None:
        self.rows = 0

    def install(self) -> None:
        """Wrap vLLM's fused sampler; call before any engine is built."""
        from vllm.v1.worker.gpu.sample import sampler as module

        original = module.flashinfer_sample

        def counted(logits: torch.Tensor, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            self.rows += int(logits.shape[0])
            return original(logits, *args, **kwargs)

        module.flashinfer_sample = counted


class Counted:
    """Wrap a vLLM sampler and record the speculative-decoding counters of each batch."""

    def __init__(
        self,
        sampler: Any,  # noqa: ANN401
        llm: Any,  # noqa: ANN401
        sink: dict[str, Any],
        name: str,
        fused: FusedRows | None = None,
        graphs: GraphBatches | None = None,
    ) -> None:
        self.sampler, self.llm, self.sink, self.name, self.fused = sampler, llm, sink, name, fused
        self.graphs = graphs

    def sample_many(self, *args: Any, **kwargs: Any) -> list[tuple[int, ...]]:  # noqa: ANN401
        """Draw the batch and store the counter increase under the case name."""
        before = spec_counters(self.llm)
        rows = self.fused.rows if self.fused else 0
        modes = self.graphs.modes.copy() if self.graphs else None
        samples = self.sampler.sample_many(*args, **kwargs)
        self.sink[self.name] = _delta(spec_counters(self.llm), before)
        if self.fused:
            self.sink[self.name]["fused_rows"] = self.fused.rows - rows
            self.sink[self.name]["tokens"] = sum(len(sample) for sample in samples)
        if self.graphs:
            self.sink[self.name]["batches_by_graph_mode"] = dict(self.graphs.modes - modes)
        return list(samples)

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[int, ...]:  # noqa: ANN401
        """Draw one sample (unused by run_suite when sample_many exists)."""
        return tuple(self.sampler(*args, **kwargs))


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


def compare_greedy(
    got: list[int], expected: list[int], gaps: list[float], near_tie: float
) -> dict[str, Any]:
    """Compare a temperature-0 output with the reference argmax path."""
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
    return compare_greedy(got, expected, gaps, near_tie)


def must_draw_fused(config: dict[str, Any], method: str, mode: str) -> bool:
    """Whether a case must draw every token with FlashInfer's fused sampler.

    True for unseeded plain test cases when the config requires the fused sampler.
    """
    spec = config["methods"][method]
    return bool(
        config["engine"].get("require_flashinfer_sampler")
        and spec["spec"] is None
        and spec["family"] == "test"
        and mode == "unseeded"
    )


def _version(distribution: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def band_reasons(
    config: dict[str, Any], suite: dict[str, Any], counters: dict[str, Any], n: int
) -> list[str]:
    """Say which cases miss their predicted draft counts or predicted deviation.

    ``expected_accept`` gives the accepted drafts per sample at each position, ``expected_tv``
    the binned total variation of a must-fail control. The tolerances hold at ``n_per_case``;
    a smaller trial gets wider ones.
    """
    wider = max(1.0, (config["statistics"]["n_per_case"] / n) ** 0.5)
    reasons = []
    for case in suite["cases"]:
        _, method, _, setting = case["name"].split("/")
        accept = config.get("expected_accept", {}).get(method, {}).get(setting)
        if accept is not None:
            tolerance = config["accept_tolerance"] * wider
            counts = counters.get(case["name"], {}).get("accepted_tokens_per_pos", [])
            got = [round(c / n, 4) for c in counts]
            if len(got) != len(accept) or any(
                abs(a - b) > tolerance for a, b in zip(got, accept, strict=True)
            ):
                reasons.append(f"accepted drafts not as predicted: {case['name']} {got}, {accept}")
        tv = config.get("expected_tv", {}).get(method, {}).get(setting)
        if tv is not None:
            seen = (case.get("gof") or case).get("tv_binned")
            if seen is None or abs(seen - tv) > config["tv_tolerance"] * wider:
                reasons.append(f"deviation not as predicted: {case['name']} {seen}, {tv}")
    return reasons


def decide(
    suite: dict[str, Any],
    greedy: list[dict[str, Any]],
    counters: dict[str, Any],
    speculative: set[str],
    frozen: bool,
    fused_all: set[str] | None = None,
    accept_floor: dict[str, list[float]] | None = None,
    engines: dict[str, dict[str, Any]] | None = None,
    graph_floor: dict[str, dict[str, float] | None] | None = None,
    bands: list[str] | None = None,
) -> dict[str, Any]:
    """Apply the config's decision rule; return verdict and reasons.

    ``counters`` maps case names to their speculative-decoding counter increase;
    ``speculative`` names the cases whose engine was configured to speculate.
    ``fused_all`` names the cases that must draw every token with FlashInfer's
    fused sampler (one row per token drawn). ``accept_floor`` maps case
    names to the least number of drafts that must have been accepted at each draft position.
    ``engines`` maps engines to their :func:`engine_info`; one that was built to use CUDA
    graphs (``enforce_eager`` false) must report a graph mode. ``graph_floor`` maps case
    names to the rule :func:`graph_reasons` checks. ``bands`` are the :func:`band_reasons`.
    """
    reasons = list(suite.get("invalid_reasons", [])) + list(bands or [])
    planned = suite["plan"]["cases"]
    done = {c["name"]: c for c in suite["cases"]}
    for name in planned:
        case = done.get(name)
        if case is None or case["status"] != "ran":
            status = "missing" if case is None else case["status"]
            reasons.append(f"the run did not finish every case: {name} {status}")
    for name in sorted(speculative):
        if counters.get(name, {}).get("draft_tokens", 0) <= 0:
            reasons.append(f"speculation inactive: {name} proposed no draft tokens")
    for name in sorted(fused_all or set()):
        got, tokens = (counters.get(name, {}).get(k, 0) for k in ("fused_rows", "tokens"))
        if got == 0 or got != tokens:
            reasons.append(f"fused sampler not used throughout: {name} {got} rows, {tokens} tokens")
    for name, floor in sorted((accept_floor or {}).items()):
        accepted = counters.get(name, {}).get("accepted_tokens_per_pos", [])
        if len(accepted) != len(floor) or any(a < b for a, b in zip(accepted, floor, strict=True)):
            reasons.append(f"too few accepted drafts: {name} {accepted}, needs {floor}")
    for name, info in sorted((engines or {}).items()):
        if not info["enforce_eager"] and info["cudagraph_mode"] in (None, "NONE"):
            reasons.append(f"no CUDA graphs: {name}")
        scale = info.get("draft_temperature_scale")
        if scale is not None and scale["engine"] != scale["config"]:
            reasons.append(f"draft temperature scale not used: {name} {scale}")
    for name, shares in sorted((graph_floor or {}).items()):
        batches = counters.get(name, {}).get("batches_by_graph_mode", {})
        reasons += graph_reasons(name, batches, shares)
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
        "cases_planned": len(planned),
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
    parser.add_argument("--seed", type=int, help="override the seed (smoke only)")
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
    patch = config["engine"].get("patch")
    patched_file = require_patched(Path(vllm.__file__).parent, patch) if patch else None
    flashinfer_sampler = None
    if config["engine"].get("require_flashinfer_sampler"):
        # vLLM raises at engine start when this is "1" and the fused sampler cannot run;
        # checking here as well stops the run before any oracle or engine is built.
        needed = {"VLLM_USE_FLASHINFER_SAMPLER": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
        for key, value in needed.items():
            if os.environ.get(key) != value:
                raise SystemExit(f"the config requires {key}={value}")
        from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sampler_supported

        # With the variable set to 1, an unusable fused sampler raises here on CUDA; on
        # other platforms it returns False.
        flashinfer_sampler = flashinfer_sampler_supported()
        if not flashinfer_sampler:
            raise SystemExit("FlashInfer's top-k/top-p sampler is not available here")
    fused = FusedRows() if config["engine"].get("require_flashinfer_sampler") else None
    if fused:
        fused.install()
    overrides = (args.n, args.seed, args.pairs, args.settings, args.methods)
    frozen = all(x is None for x in overrides)
    n = args.n or config["statistics"]["n_per_case"]
    pick = lambda arg, items: [x for x in items if arg is None or x in arg.split(",")]  # noqa: E731
    pairs = pick(args.pairs, list(config["oracle"]["pairs"]))
    settings = pick(args.settings, list(config["settings"]))
    methods = pick(args.methods, list(config["methods"]))
    new_tokens = config["new_tokens"]
    alpha = config["statistics"]["alpha_familywise"]
    seed = config["statistics"]["seed"] if args.seed is None else args.seed
    prompt = list(DEFAULT_PROMPT) if config["prompt"] == "default" else list(config["prompt"])
    plan = plan_methods(config, pairs, methods, settings)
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
        pinned = oracle["pairs"][pair]["sha256"]
        got = {"target": weights_sha256(target), "draft": weights_sha256(draft)}
        if got != pinned:  # a different torch init or CPU dispatch level changes the oracle
            raise SystemExit(
                f"oracle {pair} weights differ from the config: {got} "
                f"(CPU dispatch {torch.backends.cpu.get_cpu_capability()}; the hashes need AVX2)"
            )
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

    built_engines: dict[str, dict[str, Any]] = {}
    graphs = GraphBatches() if config["engine"].get("cudagraph_metrics") else None

    def eager(method: str) -> bool:
        overrides = config["methods"][method].get("engine_kwargs", {})
        return bool(overrides.get("enforce_eager", config["engine"]["enforce_eager"]))

    def run_greedy(pair_dir: Path, method: str, llm: Any) -> None:  # noqa: ANN401
        built_engines[f"{pair_dir.name}/{method}"] = engine_info(
            llm, eager(method), config["methods"][method]["spec"]
        )
        if graphs:
            graphs.attach(llm)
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

    # One engine seed per (pair, method), fixed by the config order, not by the subset run.
    engine_seeds = {
        key: 1000 * seed + index
        for index, key in enumerate(
            (p, m) for p in config["oracle"]["pairs"] for m in config["methods"]
        )
    }
    engines = Engines(config, engine_seeds, on_build=run_greedy)
    counters: dict[str, Any] = {}
    speculative: set[str] = set()
    fused_all: set[str] = set()  # unseeded plain tests: every token on the fused path
    accept_floor: dict[str, list[float]] = {}  # least accepted drafts per position
    graph_floor: dict[str, dict[str, float] | None] = {}  # least graph use, None: no graphs

    def sampler(pair_dir: Path, method: str, seeded: bool, case_name: str) -> Counted:
        llm = engines.get(pair_dir, method)
        wave = config["methods"][method].get("wave", config.get("wave"))
        inner: Any = vllm_engine(llm, seeded=seeded, requests_per_call=wave)
        if config["methods"][method].get("engine_drops"):
            inner = Dropping(inner, config["methods"][method]["engine_drops"])
        if config["methods"][method].get("companions"):
            inner = Mixed(inner, config["methods"][method]["companions"])
        return Counted(inner, llm, counters, case_name, fused, graphs)

    cases: list[Case] = []
    for pair, method, mode, name in plan:
        _, pair_dir = built[pair]
        family = config["methods"][method]["family"]
        case_name = f"{pair}/{method}/{mode}/{name}"
        if config["methods"][method]["spec"] is not None:
            speculative.add(case_name)
            if "min_accept_share" in config and family == "test":
                accept_floor[case_name] = [n * x for x in config["min_accept_share"][pair]]
        if graphs:
            shares = config["methods"][method].get("min_graph_share", config["min_graph_share"])
            graph_floor[case_name] = None if eager(method) else shares
        if must_draw_fused(config, method, mode):
            fused_all.add(case_name)
        cases.append(
            Case(
                case_name,
                (
                    lambda d=pair_dir, m=method, s=(mode == "seeded"), c=case_name: sampler(
                        d, m, s, c
                    )
                ),
                SamplingSettings(**(config["settings"][name] or {})),
                control=family == "control",
                must_fail=family == "must_fail",
            )
        )

    if frozen:  # the counts the config states, not the list this script built
        built_counts = {
            family: sum(
                (c.control and family == "control")
                or (c.must_fail and family == "must_fail")
                or (not c.control and not c.must_fail and family == "test")
                for c in cases
            )
            for family in ("control", "test", "must_fail")
        }
        if built_counts != config["expected_cases"]:
            raise SystemExit(
                f"cases {built_counts} differ from the config {config['expected_cases']}"
            )

    meta = {
        "config": str(args.config),
        "config_text": args.config.read_text(),
        "frozen": frozen,
        "n": n,
        "vllm": vllm.__version__,
        "vllm_patched_file_sha256": patched_file,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "flashinfer_sampler": flashinfer_sampler,
        "flashinfer": _version("flashinfer-python"),
        "flashinfer_kernels": {
            d: _version(d) for d in ("flashinfer-cubin", "flashinfer-jit-cache")
        },
        "transformers": __import__("transformers").__version__,
        "engine_seeds": {f"{p}/{m}": v for (p, m), v in engine_seeds.items()},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    def verdict(suite: dict[str, Any]) -> dict[str, Any]:
        return decide(
            suite,
            greedy,
            counters,
            speculative,
            frozen,
            fused_all,
            accept_floor,
            built_engines,
            graph_floor,
            band_reasons(config, suite, counters, n),
        )

    def save(suite: dict[str, Any], finished: bool) -> None:
        body = {
            "meta": meta,
            "engines": built_engines,
            "greedy": greedy,
            "spec_counters": counters,
            "suite": suite,
        }
        if finished:
            body["decision"] = verdict(suite)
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
        for p, m, _, _ in plan
        if config["methods"][m]["family"] in ("control", "test")
    }
    missing = expected_greedy - {g["name"] for g in greedy}
    if missing:  # every such engine ran sampling cases, so its greedy check must exist
        raise SystemExit(f"greedy checks missing: {sorted(missing)}")
    save(suite, finished=True)
    _log(f"decision: {json.dumps(verdict(suite))}")


if __name__ == "__main__":
    main()

"""Find out whether stale draft tokens in padded rows crash vLLM (vllm_stale_padding_1.yaml).

    python scripts/vllm_stale_padding.py --config CONFIG --out OUT        # every arm, then judge
    python scripts/vllm_stale_padding.py --config CONFIG --arm spy        # one arm, in this process

Every arm runs in a process of its own with a time limit, because a crash ends the process and a
dead engine can leave the caller waiting.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

BOUNDS = "index out of bounds"


def install_spy(clear_padding: bool) -> None:
    """Print the padded rows of every draft decode; with ``clear_padding`` zero them first."""
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator

    original = StandaloneARSpeculator._prepare_decode_inputs

    def prepare(
        self: Any,  # noqa: ANN401
        input_batch: Any,  # noqa: ANN401
        num_rejected: Any,  # noqa: ANN401
        num_reqs: int,
        skip_attn: bool,
        batch_desc: Any,  # noqa: ANN401
    ) -> None:
        padded = batch_desc.num_reqs or num_reqs
        if clear_padding:
            self.draft_tokens[num_reqs:padded].zero_()
        rows = self.draft_tokens[num_reqs:padded, 0].tolist()
        print("ROWS " + json.dumps({"requests": num_reqs, "padded": padded, "rows": rows}))
        sys.stdout.flush()
        original(self, input_batch, num_rejected, num_reqs, skip_attn, batch_desc)

    StandaloneARSpeculator._prepare_decode_inputs = prepare


def run_arm(config: dict[str, Any], arm: dict[str, Any], model: str) -> None:
    """Build one engine and make the arm's two calls."""
    if arm.get("in_process"):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if arm.get("spy"):
        install_spy(bool(arm.get("clear_padding")))
    from vllm import LLM, SamplingParams

    k = config["num_speculative_tokens"]
    llm = LLM(
        model=model,
        max_model_len=256,
        gpu_memory_utilization=0.25,
        enforce_eager=bool(arm.get("enforce_eager")),
        speculative_config={"method": "draft_model", "model": model, "num_speculative_tokens": k},
    )
    prompt = {"prompt_token_ids": [100, 200, 300, 400]}
    for name, new_tokens in (("first", 1), ("second", 8)):
        if arm[name] == 0:
            continue
        print(f"CALL {name}", flush=True)
        params = SamplingParams(temperature=0.0, max_tokens=new_tokens, ignore_eos=True)
        outputs = llm.generate([prompt] * arm[name], params, use_tqdm=False)
        lengths = [len(o.outputs[0].token_ids) for o in outputs]
        if lengths != [new_tokens] * arm[name]:
            raise RuntimeError(f"unexpected output lengths: {lengths}")
        print(f"DONE {name}", flush=True)


def outcome(log: str, returncode: int | None) -> dict[str, Any]:
    """Read an arm's end from its log. ``returncode`` is None when the time limit ended it."""
    lines = log.splitlines()
    # Draft decodes before the first call belong to vLLM's warm-up.
    calls = [i for i, x in enumerate(lines) if x.startswith("CALL ")]
    used = lines[calls[0] :] if calls else []
    rows = [json.loads(x.split("ROWS ", 1)[1]) for x in used if "ROWS {" in x]
    finished = any(x.endswith("DONE second") for x in lines)
    if BOUNDS in log and not finished:
        end = "crash"
    elif BOUNDS not in log and finished and returncode == 0:
        end = "ok"
    else:
        end = "other"
    return {
        "end": end,
        "returncode": returncode,
        "drafts": len(rows),
        "padded_drafts": sum(r["padded"] > r["requests"] for r in rows),
        "stale_drafts": sum(-1 in r["rows"] for r in rows),
        "last_draft": rows[-1] if rows else None,
    }


def judge(arms: dict[str, dict[str, Any]], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply the config's decision rule."""
    reasons = []
    for name, arm in arms.items():
        got = results[name]
        if got["end"] != arm["predict"]:
            reasons.append(f"{name}: predicted {arm['predict']}, got {got['end']}")
        if not arm.get("spy"):
            continue
        if got["drafts"] == 0:
            reasons.append(f"{name}: no draft decode was logged")
        stale = got["stale_drafts"] > 0
        if stale != (arm["predict"] == "crash"):
            reasons.append(f"{name}: {got['stale_drafts']} padded drafts held -1")
    # Without padding in these two arms, they would say nothing about padded rows.
    for name in ("cleared", "alone"):
        if name in results and results[name]["padded_drafts"] == 0:
            reasons.append(f"{name}: no draft decode was padded")
    return {"verdict": "NOT_CONFIRMED" if reasons else "CONFIRMED", "reasons": reasons}


def spawn(name: str, args: argparse.Namespace, timeout: float, out: Path) -> dict[str, Any]:
    """Run one arm in its own process group and stop the group at the time limit."""
    command = [sys.executable, "-u", __file__, "--config", args.config, "--arm", name]
    if args.model:
        command += ["--model", args.model]
    log_path = out / f"{name}.log"
    env = {**os.environ, "VLLM_CACHE_ROOT": str(out / f"cache-{name}")}
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            returncode: int | None = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            returncode = None
        try:  # also ends engine processes that outlived the arm
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    return outcome(log_path.read_text(errors="replace"), returncode)


def main() -> None:
    """Run one arm, or all of them and write OUT/result.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--model", help="another model than the config's (local trials)")
    parser.add_argument("--parallel", type=int, default=3)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.arm:
        run_arm(config, config["arms"][args.arm], args.model or config["model"])
        return
    args.out.mkdir(parents=True, exist_ok=True)
    arms = config["arms"]
    with ThreadPoolExecutor(args.parallel) as pool:
        ends = pool.map(lambda n: spawn(n, args, config["arm_timeout_s"], args.out), arms)
        results = dict(zip(arms, ends, strict=True))
    report = {"config": config["name"], "model": args.model or config["model"], "arms": results}
    report.update(judge(arms, results))
    (args.out / "result.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

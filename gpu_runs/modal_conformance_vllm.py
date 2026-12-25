"""Modal app for the vLLM conformance check (benchmarks/configs/conformance_vllm_1.yaml).

    # Start (detached, so the run survives the local machine going to sleep):
    modal run --detach gpu_runs/modal_conformance_vllm.py --label a10g-main
    # Collect: copy the report from the volume, then delete the volume.
    modal run gpu_runs/modal_conformance_vllm.py --action collect --label a10g-main --stamp <stamp>

Labels (``RUNS``) fix the GPU and any smoke-test subset; only labels without a subset
produce a frozen report. The working tree's ``flashspec/``, ``scripts/`` and the config
must be committed and clean: the commit is recorded with the run.

Results land in ``benchmarks/results/conformance_vllm/<label>/<stamp>/``; the run record
(app ID, function call ID, commit) in ``gpu_runs/runs/``.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "benchmarks/configs/conformance_vllm_1.yaml"
# Labels that read another pre-registered config (default: CONFIG).
CONFIGS: dict[str, str] = {
    "a10g-1a": "benchmarks/configs/conformance_vllm_1a.yaml",
    "a10g-1b-smoke": "benchmarks/configs/conformance_vllm_1b.yaml",
    "a10g-1b": "benchmarks/configs/conformance_vllm_1b.yaml",
    "a10g-2-smoke": "benchmarks/configs/conformance_vllm_2.yaml",
    "a10g-2-smoke-2": "benchmarks/configs/conformance_vllm_2.yaml",
    "a10g-2": "benchmarks/configs/conformance_vllm_2.yaml",
    "a10g-3-smoke": "benchmarks/configs/conformance_vllm_3.yaml",
    "a10g-3": "benchmarks/configs/conformance_vllm_3.yaml",
}
# Labels that run with FlashInfer's kernels and its fused sampler required.
FLASHINFER = {"a10g-1b-smoke", "a10g-1b"}
VOLUME_NAME = "flashspec-conformance-vllm"
VOLUME_PATH = Path("/results")

# label -> (Modal GPU, timeout seconds, extra driver arguments)
RUNS: dict[str, tuple[str, int, list[str]]] = {
    "a10g-smoke": (
        "A10G",
        1800,
        [
            "--pairs",
            "wide",
            "--settings",
            "T1,topk4",
            "--methods",
            "plain,greedy-standard,prob-block,fly",
        ],
    ),
    # After the review changes: probabilistic drafts (acceptance counters on GPU) and
    # unseeded plain top-k on the accept-heavy pair.
    "a10g-smoke-2": (
        "A10G",
        1800,
        [
            "--pairs",
            "close",
            "--settings",
            "T1,topk4",
            "--methods",
            "plain,prob-standard,prob-block,synthetic",
        ],
    ),
    # Every case at n=2000: all settings through every engine before the main run.
    "a10g-pilot-full": ("A10G", 1800, ["--n", "2000"]),
    # 108 cases at about 23 s each plus 14 engine builds: about 50 min on the A10G smoke.
    "a10g-main": ("A10G", 2 * 3600, []),
    # Follow-up (conformance_vllm_1a): 6 cases at n=200000, about 10 minutes.
    "a10g-1a": ("A10G", 3600, []),
    "a100-main": ("A100-40GB", 2 * 3600, []),
    # conformance_vllm_1b (FlashInfer): one engine of each kind at n=2000 first, then all 40 cases.
    "a10g-1b-smoke": (
        "A10G",
        1800,
        [
            "--n",
            "2000",
            "--pairs",
            "close",
            "--settings",
            "topk4",
            "--methods",
            "plain-seeded,plain,prob-standard,fly",
        ],
    ),
    "a10g-1b": ("A10G", 2 * 3600, []),
    # conformance_vllm_2 (n-gram, suffix, output penalties, CUDA graphs): the whole plan at
    # n=1000 first, then the scored run of 55 cases.
    "a10g-2-smoke": ("A10G", 1800, ["--n", "1000"]),
    # After the review: the added methods and the graph check, with seeds of their own.
    "a10g-2-smoke-2": (
        "A10G",
        1800,
        [
            "--n",
            "1000",
            "--seed",
            "2900",
            "--pairs",
            "close",
            "--methods",
            "plain,ngram-block,suffix-local,ngram-fly",
        ],
    ),
    "a10g-2": ("A10G", 3600, []),
    # conformance_vllm_3 (batches on CUDA graphs): the whole plan with other seeds, then 27 cases.
    "a10g-3-smoke": ("A10G", 1800, ["--n", "1000", "--seed", "3400"]),
    "a10g-3": ("A10G", 3600, []),
}

base = modal.Image.debian_slim(python_version="3.12").pip_install(
    "vllm==0.35.0", "transformers==5.25.1", "pyyaml"
)


def _with_code(img: modal.Image) -> modal.Image:
    """Add the kit, the driver and the configs (local files go last)."""
    return (
        img.add_local_dir(str(ROOT / "flashspec"), "/root/repo/flashspec")
        .add_local_file(
            str(ROOT / "scripts" / "conformance_vllm.py"), "/root/repo/scripts/conformance_vllm.py"
        )
        .add_local_file(str(ROOT / "scripts" / "vllm_patch.py"), "/root/repo/scripts/vllm_patch.py")
        .add_local_dir(str(ROOT / "benchmarks" / "configs"), "/root/repo/benchmarks/configs")
    )


image = _with_code(base)
# The same image plus FlashInfer's prebuilt kernels, which vLLM needs for its fused
# top-k/top-p sampler. "vllm download-kernels" runs FlashInfer's installer but needs a
# GPU to start; the installer itself takes the architecture instead (sm 86: A10G).
# The version is the flashinfer-python that vllm 0.35.0 pins (its default).
# (The official vLLM image uses Python 3.14, which Modal could not start.)
flashinfer_image = _with_code(
    base.env({"FLASHINFER_DISABLE_VERSION_CHECK": "1"}).run_commands(
        "python -m flashinfer download-kernels --sm 86 --flashinfer-version 0.7.6.post1"
    )
)
app = modal.App("flashspec-conformance-vllm", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    cpu=4.0, memory=16384, retries=0, volumes={str(VOLUME_PATH): volume}, timeout=4 * 3600
)
def check(label: str, stamp: str, extra: list[str], config: str = CONFIG) -> dict[str, Any]:
    """Run the driver in the pip-installed image (FlashInfer kernels absent)."""
    return _run(label, stamp, extra, config, {})


@app.function(
    image=flashinfer_image,
    cpu=4.0,
    memory=16384,
    retries=0,
    volumes={str(VOLUME_PATH): volume},
    timeout=4 * 3600,
)
def check_flashinfer(label: str, stamp: str, extra: list[str], config: str) -> dict[str, Any]:
    """Run the driver with FlashInfer's kernels and its fused sampler required.

    The engine runs in-process so the driver can count the rows the fused sampler draws.
    """
    return _run(
        label,
        stamp,
        extra,
        config,
        {"VLLM_USE_FLASHINFER_SAMPLER": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
    )


#: vLLM's main process logs this when its engine process ends on its own. The driver can
#: then wait for an answer that never comes: the trial a10g-3-smoke held its GPU for minutes.
ENGINE_DIED = "engine core exited unexpectedly"


def wait_or_stop(
    proc: subprocess.Popen[Any],
    log_path: Path,
    on_tick: Callable[[], None],
    poll: float = 5.0,
    tick: float = 300.0,
    grace: float = 30.0,
) -> bool:
    """Wait for the driver; stop its process group when its engine died. Return whether it was.

    ``grace`` seconds are left for the driver to write its report and end by itself. ``on_tick``
    runs every ``tick`` seconds.
    """
    next_tick, seen, tail = time.monotonic() + tick, 0, ""
    deadline: float | None = None
    while True:
        try:
            proc.wait(timeout=poll)
            return False
        except subprocess.TimeoutExpired:
            pass
        with open(log_path, errors="replace") as log:
            log.seek(seen)
            text = tail + log.read()
            seen = log.tell()
        tail = text[-len(ENGINE_DIED) :]  # the message may be split between two reads
        now = time.monotonic()
        if deadline is None and ENGINE_DIED in text:
            deadline = now + grace
        if deadline is not None and now >= deadline:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return True
        if now >= next_tick:
            on_tick()
            next_tick = now + tick


def _run(
    label: str, stamp: str, extra: list[str], config: str, env_extra: dict[str, str]
) -> dict[str, Any]:
    """Run the driver, keep its report and log on the volume, return a summary."""
    import sys

    out = VOLUME_PATH / label / stamp
    out.mkdir(parents=True, exist_ok=True)
    env_record = {
        "nvidia_smi": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip(),
    }
    (out / "env.json").write_text(json.dumps(env_record, indent=1))
    # The driver works on local disk: vLLM keeps the oracle weights open for the whole run,
    # and a volume commit reloads the volume, which fails while files on it are open. Only
    # closed copies of the report and the log go to the volume.
    work = Path("/tmp/conformance")
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "run.log"

    def publish() -> None:
        for name, src in (("report.json", work / "report.json"), ("run.log", log_path)):
            if src.exists():
                shutil.copyfile(src, out / name)
        try:
            volume.commit()
        except Exception as exc:  # a failed commit must never end the run
            print(f"volume commit failed: {exc!r}", flush=True)

    # Does nothing for a config without engine.patch.
    patch_command = [sys.executable, "scripts/vllm_patch.py", "--config", config]
    subprocess.run(patch_command, cwd="/root/repo", check=True)

    start = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "scripts/conformance_vllm.py",
                "--config",
                config,
                "--out",
                str(work),
                *extra,
            ],
            cwd="/root/repo",
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # so that wait_or_stop can end vLLM's processes too
            env={
                **os.environ,
                # The driver touches CUDA before vLLM starts its engine core; forked workers
                # then fail with "CUDA error: initialization error", so vLLM must spawn them.
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                # torch's float32 normal sampling differs between CPU dispatch levels, so the
                # pinned oracle hashes hold under AVX2 dispatch (the level they were made at).
                "ATEN_CPU_CAPABILITY": "avx2",
                **env_extra,
            },
        )
        # Publishing every 5 minutes keeps the partial report if the container is killed.
        stopped = wait_or_stop(proc, log_path, publish)
    log_lines = log_path.read_text(errors="replace").splitlines()
    summary = {
        # Which top-k/top-p sampler vLLM chose (the FlashInfer path is a stated blind spot).
        "flashinfer_lines": sorted({x.split("] ", 1)[-1] for x in log_lines if "FlashInfer" in x})[
            :10
        ],
        "graph_captures": sum("Graph capturing finished" in x for x in log_lines),
        "returncode": proc.returncode,
        "stopped_after_engine_died": stopped,
        "container_seconds": round(time.time() - start, 1),
        "env": env_record,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    publish()
    return summary


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _collect(label: str, stamp: str) -> Path:
    dest = ROOT / "benchmarks" / "results" / "conformance_vllm" / label / stamp
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("report.json", "run.log", "env.json", "summary.json"):
        try:
            data = b"".join(volume.read_file(f"{label}/{stamp}/{name}"))
        except FileNotFoundError:
            print(f"missing on the volume: {name}")
            continue
        (dest / name).write_bytes(data)
    return dest


@app.local_entrypoint()
def main(label: str, action: str = "run", stamp: str = "") -> None:
    """Start a labelled run (``--action run``) or copy a finished run's files (``collect``)."""
    if action == "collect":
        print(f"collected into {_collect(label, stamp)}")
        print(f"delete the volume once every run is collected: modal volume delete {VOLUME_NAME}")
        return
    gpu, timeout, extra = RUNS[label]
    config = CONFIGS.get(label, CONFIG)
    dirty = _git(
        "status",
        "--porcelain",
        "--",
        "flashspec",
        "scripts",
        "gpu_runs/modal_conformance_vllm.py",
        config,
    )
    if dirty:
        raise SystemExit(f"commit these first, the run records the commit:\n{dirty}")
    commit = _git("rev-parse", "HEAD")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    record: dict[str, Any] = {
        "label": label,
        "stamp_utc": stamp,
        "app_id": app.app_id,
        "gpu_requested": gpu,
        "commit": commit,
        "config": config,
        "extra_args": extra,
        "status": "started",
    }
    path = ROOT / "gpu_runs" / "runs" / f"{stamp}_conformance-vllm-{label}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    try:
        function = check_flashinfer if label in FLASHINFER else check
        call = function.with_options(gpu=gpu, timeout=timeout).spawn(label, stamp, extra, config)
        record["function_call_id"] = call.object_id
        path.write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps(record))
        print(f"If this terminal dies: modal volume ls {VOLUME_NAME} {label}/{stamp}")
        summary = call.get()
    except BaseException as exc:
        record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        path.write_text(json.dumps(record, indent=1) + "\n")
        raise
    record.update(status="finished", **summary)
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"finished: {json.dumps(summary)}; collected into {_collect(label, stamp)}")

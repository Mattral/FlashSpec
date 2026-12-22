"""Modal app for the SGLang conformance check (benchmarks/configs/conformance_sglang_1.yaml).

    # Start (detached, so the run survives the local machine going to sleep):
    modal run --detach gpu_runs/modal_conformance_sglang.py --label a10g-main
    # Collect: copy the report from the volume, then delete the volume.
    modal run gpu_runs/modal_conformance_sglang.py --action collect --label LABEL --stamp STAMP

Labels (``RUNS``) fix the GPU and any smoke-test subset; only labels without a subset
produce a frozen report. The code and the config must be committed and clean: the commit
is recorded with the run and in the report.

Results land in ``benchmarks/results/conformance_sglang/<label>/<stamp>/``; the run record
(app ID, function call ID, commit) in ``gpu_runs/runs/``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "benchmarks/configs/conformance_sglang_1.yaml"
VOLUME_NAME = "flashspec-conformance-sglang"
VOLUME_PATH = Path("/results")
CODE = ("flashspec", "scripts/conformance_sglang.py", "scripts/conformance_vllm.py")

# label -> (Modal GPU, timeout seconds, extra driver arguments)
RUNS: dict[str, tuple[str, int, list[str]]] = {
    # Does every engine build and every counter work? One setting, few samples.
    "a10g-smoke": ("A10G", 1800, ["--n", "1000", "--settings", "T1,topk6"]),
    # Timing at the full sample count for the slowest kind of case.
    "a10g-timing": ("A10G", 1200, ["--settings", "T1", "--methods", "plain,ngram-default"]),
    "a10g-main": ("A10G", 3 * 3600, []),
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")  # SGLang compiles its n-gram store and kernels at start-up
    # The index holds the PyTorch build that SGLang 1.0.1 says it is tested with.
    .pip_install(
        "sglang==1.0.1", "pyyaml", extra_index_url="https://download.pytorch.org/whl/cu134"
    )
    .add_local_dir(str(ROOT / "flashspec"), "/root/repo/flashspec", ignore=["**/__pycache__"])
    .add_local_file(str(ROOT / "scripts" / "__init__.py"), "/root/repo/scripts/__init__.py")
    .add_local_file(
        str(ROOT / "scripts" / "conformance_vllm.py"), "/root/repo/scripts/conformance_vllm.py"
    )
    .add_local_file(
        str(ROOT / "scripts" / "conformance_sglang.py"), "/root/repo/scripts/conformance_sglang.py"
    )
    .add_local_dir(str(ROOT / "benchmarks" / "configs"), "/root/repo/benchmarks/configs")
)
app = modal.App("flashspec-conformance-sglang", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    cpu=4.0, memory=32768, retries=0, volumes={str(VOLUME_PATH): volume}, timeout=3 * 3600
)
def check(label: str, stamp: str, extra: list[str], commit: str) -> dict[str, Any]:
    """Run the driver, keep its report and log on the volume, return a summary."""
    import os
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
    work = Path("/tmp/conformance")  # local disk; only closed copies go to the volume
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

    start = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "scripts/conformance_sglang.py",
                "--config",
                CONFIG,
                "--out",
                str(work),
                *extra,
            ],
            cwd="/root/repo",
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "ATEN_CPU_CAPABILITY": "avx2",  # the pinned oracle hashes hold under AVX2
                "FLASHSPEC_COMMIT": commit,
                "SGLANG_ENABLE_COLOCATED_BATCH_GEN": "1",  # required by the config
            },
        )
        while True:  # publish every 5 minutes so a killed container keeps its partial report
            try:
                proc.wait(timeout=300)
                break
            except subprocess.TimeoutExpired:
                log.flush()
                publish()
    summary = {
        "returncode": proc.returncode,
        "container_seconds": round(time.time() - start, 1),
        "env": env_record,
        "log_tail": log_path.read_text(errors="replace").splitlines()[-15:],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    publish()
    return summary


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _collect(label: str, stamp: str) -> Path:
    dest = ROOT / "benchmarks" / "results" / "conformance_sglang" / label / stamp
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
    dirty = _git(
        "status", "--porcelain", "--", *CODE, "gpu_runs/modal_conformance_sglang.py", CONFIG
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
        "config": CONFIG,
        "extra_args": extra,
        "status": "started",
    }
    path = ROOT / "gpu_runs" / "runs" / f"{stamp}_conformance-sglang-{label}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    try:
        call = check.with_options(gpu=gpu, timeout=timeout).spawn(label, stamp, extra, commit)
        record["function_call_id"] = call.object_id
        path.write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps(record))
        print(f"If this terminal dies: modal volume ls {VOLUME_NAME} {label}/{stamp}")
        summary = call.get()
    except BaseException as exc:
        record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        path.write_text(json.dumps(record, indent=1) + "\n")
        raise
    status = "finished" if summary["returncode"] == 0 else "driver failed"
    record.update(status=status, **{k: v for k, v in summary.items() if k != "log_tail"})
    path.write_text(json.dumps(record, indent=1) + "\n")
    print("\n".join(summary["log_tail"]))
    print(f"finished: return code {summary['returncode']}; collected into {_collect(label, stamp)}")

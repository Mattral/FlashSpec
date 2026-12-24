"""Modal app for the engine's GPU check (benchmarks/configs/engine_gpu_check_1.yaml).

    modal run gpu_runs/modal_engine_check.py

One container, no volume: the result comes back as the return value and is written to
``benchmarks/results/engine_gpu_check/<stamp>/``, the run record to ``gpu_runs/runs/``.
Without ``--detach`` the app stops when this side stops. The code and the config must be
committed and clean, because the commit is recorded with the run.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "benchmarks/configs/engine_gpu_check_1.yaml"
SOURCES = ("flashspec", "scripts/engine_gpu_check.py", "tests/unit", CONFIG, "gpu_runs")
MODELS = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct")
GPU, TIMEOUT = "A10G", 1500


def _download_models() -> None:
    """Cache the model pair in the image (CPU build step, not GPU time)."""
    from huggingface_hub import snapshot_download

    for model in MODELS:
        snapshot_download(model)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.26.0", "pydantic>=2.0.0", "numpy>=1.26.0", "pyyaml", "pytest")
    .env({"HF_HOME": "/models/hf"})
    .run_function(_download_models)
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(ROOT / "flashspec"), "/root/repo/flashspec")
    .add_local_dir(str(ROOT / "tests" / "unit"), "/root/repo/tests/unit")
    .add_local_file(
        str(ROOT / "scripts" / "engine_gpu_check.py"), "/root/repo/scripts/engine_gpu_check.py"
    )
    .add_local_file(str(ROOT / CONFIG), f"/root/repo/{CONFIG}")
)
app = modal.App("flashspec-engine-check", image=image)


@app.function(gpu=GPU, cpu=2.0, memory=24576, timeout=TIMEOUT, retries=0)
def check() -> dict[str, Any]:
    """Run the check and return its result and log."""
    import sys

    start = time.time()
    out = Path("/tmp/result.json")
    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            "scripts/engine_gpu_check.py",
            "--config",
            CONFIG,
            "--out",
            str(out),
        ],
        cwd="/root/repo",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=TIMEOUT - 120,
    )
    return {
        "returncode": proc.returncode,
        "container_seconds": round(time.time() - start, 1),
        "result": out.read_text() if out.exists() else None,
        "log": proc.stdout,
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


@app.local_entrypoint()
def main() -> None:
    """Run once and keep the result, the log and a run record."""
    dirty = _git("status", "--porcelain", "--", *SOURCES)
    if dirty:
        raise SystemExit(f"Commit these first:\n{dirty}")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    record: dict[str, Any] = {
        "kind": "engine-gpu-check",
        "config": CONFIG,
        "commit": _git("rev-parse", "HEAD"),
        "gpu_requested": GPU,
        "stamp": stamp,
        "app_id": app.app_id,
        "status": "started",
    }
    path = ROOT / "gpu_runs" / "runs" / f"{stamp}_engine-gpu-check.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    try:
        answer = check.remote()
    except BaseException as exc:
        record.update(status="error", error=repr(exc)[:500])
        path.write_text(json.dumps(record, indent=1) + "\n")
        raise
    folder = ROOT / "benchmarks" / "results" / "engine_gpu_check" / stamp
    folder.mkdir(parents=True)
    (folder / "run.log").write_text(answer["log"])
    if answer["result"] is not None:
        (folder / "result.json").write_text(answer["result"])
    record.update(
        status="ok" if answer["returncode"] == 0 else "failed",
        returncode=answer["returncode"],
        container_seconds=answer["container_seconds"],
        results=str(folder.relative_to(ROOT)),
    )
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    print(answer["log"][-3000:])

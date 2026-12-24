"""Modal app: find out whether stale draft tokens in padded rows crash vLLM.

The predictions are in benchmarks/configs/vllm_stale_padding_1.yaml.

    modal run gpu_runs/modal_vllm_padding.py

One A10G container, no volume: the result and the logs come back with the call. Every arm has a
time limit of its own (scripts/vllm_stale_padding.py), so a dead engine cannot hold the GPU.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "benchmarks/configs/vllm_stale_padding_1.yaml"
SCRIPT = "scripts/vllm_stale_padding.py"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GPU, TIMEOUT = "A10G", 900


def _download_model() -> None:
    """Cache the model in the image (CPU build step, not GPU time)."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.35.0", "transformers==5.25.1", "pyyaml")
    .env({"HF_HOME": "/models/hf"})
    .run_function(_download_model)
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "VLLM_NO_USAGE_STATS": "1"})
    .add_local_file(str(ROOT / SCRIPT), f"/root/repo/{SCRIPT}")
    .add_local_file(str(ROOT / CONFIG), f"/root/repo/{CONFIG}")
)
app = modal.App("flashspec-vllm-padding", image=image)


@app.function(gpu=GPU, cpu=6.0, memory=24576, timeout=TIMEOUT, retries=0)
def check() -> dict[str, Any]:
    """Run every arm and return the result and the logs."""
    import sys

    start = time.time()
    out = Path("/tmp/out")
    proc = subprocess.run(
        [sys.executable, "-u", SCRIPT, "--config", CONFIG, "--out", str(out)],
        cwd="/root/repo",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=TIMEOUT - 60,
    )
    return {
        "returncode": proc.returncode,
        "container_seconds": round(time.time() - start, 1),
        "stdout": proc.stdout,
        "files": {p.name: p.read_text(errors="replace") for p in out.iterdir() if p.is_file()},
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


@app.local_entrypoint()
def main() -> None:
    """Run once and keep the result, the logs and a run record."""
    dirty = _git("status", "--porcelain", "--", SCRIPT, CONFIG, "gpu_runs/modal_vllm_padding.py")
    if dirty:
        raise SystemExit(f"Commit these first:\n{dirty}")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    record: dict[str, Any] = {
        "kind": "vllm-stale-padding",
        "config": CONFIG,
        "commit": _git("rev-parse", "HEAD"),
        "gpu_requested": GPU,
        "stamp": stamp,
        "app_id": app.app_id,
        "status": "started",
    }
    path = ROOT / "gpu_runs" / "runs" / f"{stamp}_vllm-stale-padding.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    try:
        answer = check.remote()
    except BaseException as exc:
        record.update(status="error", error=repr(exc)[:500])
        path.write_text(json.dumps(record, indent=1) + "\n")
        raise
    folder = ROOT / "benchmarks" / "results" / "vllm_stale_padding" / stamp
    folder.mkdir(parents=True)
    for name, text in answer["files"].items():
        (folder / name).write_text(text)
    record.update(
        status="ok" if answer["returncode"] == 0 else "failed",
        returncode=answer["returncode"],
        container_seconds=answer["container_seconds"],
        results=str(folder.relative_to(ROOT)),
    )
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    print(answer["stdout"][-5000:])

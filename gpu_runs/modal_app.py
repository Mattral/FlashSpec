r"""Run a pre-registered FlashSpec GPU measurement on Modal and bring the bundle back.

From the repository root, with a Modal token configured::

    # T4 smoke: CUDA visible, driver version, both models load in fp16.
    modal run gpu_runs/modal_app.py --action smoke --commit <merge commit>

    # One pre-registered run (labels: gpu_runs/runner.py RUNS).
    modal run gpu_runs/modal_app.py --action measure --commit <merge commit> --label t4-control-1

Each ``modal run`` is one ephemeral app, so one Modal app ID per run (the
ledger's key). The local side refuses to start unless the commit is on
``origin/main``, its engine, harness and prompt sets are byte-identical to
the 0.3.2 release commit (``runner.BASE_COMMIT``), and the local
``gpu_runs/`` matches that commit, so the code that runs in the container
is the code at the pinned commit. The container checks the guard again on
its own clone.

The bundle lands in ``benchmarks/results/incoming/`` and a run record (app
ID, function call ID, GPU, times, exit code, zip sha256) in
``gpu_runs/runs/``. A run that fails or never starts still gets a record.
``scripts/ingest_modal_bundle.py`` validates and unpacks the bundle.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

REPO_URL = "https://github.com/Mattral/FlashSpec"
ROOT = Path(__file__).resolve().parent.parent
MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct")
SMOKE_LABEL = "t4-smoke"


def _download_models() -> None:
    """Cache the model pair in the image (CPU build step, not GPU time)."""
    from huggingface_hub import snapshot_download

    for model in MODELS:
        snapshot_download(model)


# Python, torch, Triton (via torch) and transformers at the versions the
# 0.3.0 Colab T4 bundles record (benchmarks/results/gpu/3c43e08/manifest.json),
# so the T4 control differs from Colab in the platform, not the software.
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "util-linux")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.20.2", "pydantic>=2.0.0", "numpy>=1.26.0", "pyyaml")
    .env({"HF_HOME": "/models/hf"})
    .run_function(_download_models)
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(Path(__file__).with_name("runner.py"), "/root/flashspec_runner.py")
)

app = modal.App("flashspec-gpu", image=image)


@app.function(gpu="T4", cpu=2.0, memory=16384, timeout=1200, retries=0)
def smoke(commit: str) -> dict[str, Any]:
    """Check CUDA, the driver and both model loads on a T4. No benchmark."""
    started = time.monotonic()
    import flashspec_runner as runner  # type: ignore[import-not-found]

    repo = Path("/work/FlashSpec")
    full = runner.checkout(REPO_URL, commit, repo)
    runner.install(repo)
    version = subprocess.run(
        [sys.executable, "-c", "import flashspec; print(flashspec.__version__)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {
        "commit": full,
        "flashspec_version": version,
        "environment": runner.host_environment(SMOKE_LABEL, MODELS),
        "smoke": runner.smoke_check(MODELS),
        "container_seconds": time.monotonic() - started,
    }


@app.function(gpu="T4", cpu=2.0, memory=16384, timeout=5400, retries=0)
def measure(commit: str, config: str, label: str) -> dict[str, Any]:
    """Run one config at ``commit`` and return the bundle zip."""
    started = time.monotonic()
    import flashspec_runner as runner  # type: ignore[import-not-found]

    repo = Path("/work/FlashSpec")
    full = runner.checkout(REPO_URL, commit, repo)
    runner.install(repo)
    zip_path, code = runner.build(repo, config, label, Path("/work/out"), MODELS)
    return {
        "commit": full,
        "exit_code": code,
        "zip_name": zip_path.name,
        "zip_bytes": zip_path.read_bytes() if zip_path.is_file() else b"",
        "container_seconds": time.monotonic() - started,
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _preflight(commit: str, config: str | None) -> str:
    """Refuse to spend anything unless the commit and local code are the pinned ones."""
    sys.path.insert(0, str(ROOT))
    from gpu_runs import runner

    _git("fetch", "-q", "origin", "main")
    full = _git("rev-parse", f"{commit}^{{commit}}")
    on_main = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", full, "origin/main"], check=False
    )
    if on_main.returncode != 0:
        raise SystemExit(f"{full} is not on origin/main")
    changed = runner.changed_guarded_files(ROOT, full)
    if changed:
        raise SystemExit(f"guarded files differ from {runner.BASE_COMMIT}: {changed}")
    local = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--quiet", full, "--", "gpu_runs"], check=False
    )
    if local.returncode != 0:
        raise SystemExit(f"local gpu_runs/ differs from {full}; check out that commit first")
    if config is not None:
        exists = subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-e", f"{full}:{config}"], check=False
        )
        if exists.returncode != 0:
            raise SystemExit(f"{config} is not in {full}")
    return full


def _record(label: str, payload: dict[str, Any]) -> Path:
    folder = ROOT / "gpu_runs" / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = folder / f"{stamp}_{label}.json"
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Run record: {path}")
    return path


@app.local_entrypoint()
def main(action: str, commit: str, label: str = "") -> None:
    """Run the T4 smoke (``--action smoke``) or one labelled run (``--action measure``)."""
    sys.path.insert(0, str(ROOT))
    from gpu_runs import runner

    if action == "smoke":
        label, config, gpu, timeout = SMOKE_LABEL, None, "T4", 1200
        call = smoke
    elif action == "measure":
        if label not in runner.RUNS:
            raise SystemExit(f"--label must be one of {sorted(runner.RUNS)}")
        config, gpu, timeout = runner.RUNS[label]
        call = measure
    else:
        raise SystemExit("--action must be smoke or measure")
    full = _preflight(commit, config)
    record: dict[str, Any] = {
        "label": label,
        "action": action,
        "app_id": app.app_id,
        "gpu_requested": gpu,
        "config": config,
        "commit": full,
        "started_utc": datetime.now(UTC).isoformat(),
    }
    started = time.monotonic()
    try:
        options = call.with_options(gpu=gpu, timeout=timeout)
        handle = options.spawn(full) if action == "smoke" else options.spawn(full, config, label)
        record["function_call_id"] = handle.object_id
        print(f"App {app.app_id}, function call {handle.object_id}, GPU {gpu}, label {label}")
        result = handle.get()
    except BaseException as exc:
        record.update(
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            finished_utc=datetime.now(UTC).isoformat(),
            local_wall_seconds=time.monotonic() - started,
        )
        _record(label, record)
        raise
    record.update(
        finished_utc=datetime.now(UTC).isoformat(),
        local_wall_seconds=time.monotonic() - started,
        container_seconds=result.get("container_seconds"),
    )
    if action == "smoke":
        record.update(status="ok", result=result)
        print(json.dumps(result, indent=2, default=str))
    else:
        data: bytes = result.pop("zip_bytes")
        incoming = ROOT / "benchmarks" / "results" / "incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        zip_path = incoming / result["zip_name"]
        if data:
            zip_path.write_bytes(data)
        record.update(
            status="ok" if result["exit_code"] == 0 and data else "error",
            exit_code=result["exit_code"],
            zip=str(zip_path.relative_to(ROOT)) if data else None,
            zip_sha256=hashlib.sha256(data).hexdigest() if data else None,
        )
        print(f"Bundle: {zip_path if data else 'none returned'} (exit code {result['exit_code']})")
    _record(label, record)

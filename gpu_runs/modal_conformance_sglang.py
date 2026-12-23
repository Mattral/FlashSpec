"""Modal app for the SGLang conformance checks (benchmarks/configs/conformance_sglang_1b.yaml, 1c).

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
CONFIGS = "benchmarks/configs"
VOLUME_NAME = "flashspec-conformance-sglang"
VOLUME_PATH = Path("/results")
CODE = ("flashspec", "scripts/conformance_sglang.py", "scripts/conformance_vllm.py")

# label -> (config, Modal GPU, timeout seconds, extra driver arguments)
RUNS: dict[str, tuple[str, str, int, list[str]]] = {
    # Does every planned case run and every counter work? The full plan, few samples.
    "a10g-smoke": ("conformance_sglang_1b", "A10G", 1800, ["--n", "300"]),
    "a10g-main": ("conformance_sglang_1b", "A10G", 3 * 3600, []),
    # The follow-up on SGLang with the draft padding fixed.
    "a10g-1c-smoke": ("conformance_sglang_1c", "A10G", 1200, ["--n", "300"]),
    "a10g-1c": ("conformance_sglang_1c", "A10G", 3600, []),
}

# The result.cpp hunk of sgl-project/sglang#43742: pads get no parent in the draft tree. SGLang
# compiles this file at start-up. The build fails unless the file is the released one before the
# change and exactly the changed one after it.
PATCHED_CONFIG = "conformance_sglang_1c"
PATCH = "sgl-project/sglang#43742 result.cpp"
PATCH_FILE = "/sgl-workspace/sglang/python/sglang/kernels/jit/csrc/ngram_corpus/result.cpp"
PATCH_SHA256 = (  # before, after
    "880ec83219022f080285d4bf432c3ed6ecf7dfc8ae7af559ce10fd5eac01dd39",
    "234565a0c220362ad58a311e5469f65a66e983a91d8e32f0a7e3a0ddc1878a4c",
)
PATCH_COMMANDS = [
    f"echo '{PATCH_SHA256[0]}  {PATCH_FILE}' | sha256sum --check",
    f"sed -i 's/prevs.emplace_back(0);/prevs.emplace_back(-1);/' {PATCH_FILE}",
    f"echo '{PATCH_SHA256[1]}  {PATCH_FILE}' | sha256sum --check",
]

base = (
    # The official v1.0.1 image (amd64). SGLang compiles kernels at start-up, which needs a full
    # CUDA toolkit; its install guide says the pip packages do not replace one.
    modal.Image.from_registry(
        "lmsysorg/sglang@sha256:23692ebf12789ecc8e6378349fae61e87dbf23478900699e74b899ec4eb113cc"
    )
)


def _with_code(image: modal.Image) -> modal.Image:
    return (
        image.add_local_dir(
            str(ROOT / "flashspec"), "/root/repo/flashspec", ignore=["**/__pycache__"]
        )
        .add_local_file(str(ROOT / "scripts" / "__init__.py"), "/root/repo/scripts/__init__.py")
        .add_local_file(
            str(ROOT / "scripts" / "conformance_vllm.py"), "/root/repo/scripts/conformance_vllm.py"
        )
        .add_local_file(
            str(ROOT / "scripts" / "conformance_sglang.py"),
            "/root/repo/scripts/conformance_sglang.py",
        )
        .add_local_dir(str(ROOT / "benchmarks" / "configs"), "/root/repo/benchmarks/configs")
    )


image = _with_code(base)
patched_image = _with_code(base.run_commands(*PATCH_COMMANDS).env({"SGLANG_PATCH": PATCH}))
app = modal.App("flashspec-conformance-sglang")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _check(label: str, stamp: str, config: str, extra: list[str], commit: str) -> dict[str, Any]:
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
                config,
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


FUNCTION: dict[str, Any] = {
    "cpu": 4.0,
    "memory": 32768,
    "retries": 0,
    "volumes": {str(VOLUME_PATH): volume},
    "timeout": 3 * 3600,
}


@app.function(image=image, **FUNCTION)
def check(label: str, stamp: str, config: str, extra: list[str], commit: str) -> dict[str, Any]:
    """Run the driver on SGLang as released."""
    return _check(label, stamp, config, extra, commit)


@app.function(image=patched_image, **FUNCTION)
def check_patched(
    label: str, stamp: str, config: str, extra: list[str], commit: str
) -> dict[str, Any]:
    """Run the driver on SGLang with ``PATCH`` applied."""
    return _check(label, stamp, config, extra, commit)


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
    name, gpu, timeout, extra = RUNS[label]
    config = f"{CONFIGS}/{name}.yaml"
    function = check_patched if name == PATCHED_CONFIG else check
    dirty = _git(
        "status", "--porcelain", "--", *CODE, "gpu_runs/modal_conformance_sglang.py", config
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
    path = ROOT / "gpu_runs" / "runs" / f"{stamp}_conformance-sglang-{label}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    try:
        call = function.with_options(gpu=gpu, timeout=timeout).spawn(
            label, stamp, config, extra, commit
        )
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

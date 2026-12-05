r"""Check out a pinned FlashSpec commit, record the machine, and build a GPU bundle.

``gpu_runs/modal_app.py`` calls these functions inside a Modal container.
They are plain Python, so they also run on any machine with a checkout::

    python gpu_runs/runner.py --repo . --config benchmarks/configs/tiny_cpu.yaml \
        --label local-cpu --out /tmp/fs_out

Nothing here writes or edits a number. The bundle is the zip
``benchmarks/gpu_bundle.py`` writes, plus one attachment,
``diagnostics/modal_env.json``: the run label, the host CPU model, the
driver and GPU as ``nvidia-smi`` reports them, package versions, the model
snapshot revisions and the Modal task identifiers.
"""

from __future__ import annotations

import argparse
import functools
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = [
    "BASE_COMMIT",
    "GUARDED_PATHS",
    "LABEL_PATTERN",
    "MODAL_FIELDS",
    "MODELS",
    "RUNS",
    "build",
    "changed_guarded_files",
    "checkout",
    "host_environment",
    "install",
    "smoke_check",
]

#: The 0.3.2 release commit. A measured commit must descend from it and
#: leave every guarded path byte-identical to it.
BASE_COMMIT = "2fc7f84"

#: Engine, harness, prompt sets and package metadata. Configs, results and
#: the benchmarks README may differ from the base commit; nothing else may.
GUARDED_PATHS = (
    "flashspec",
    "benchmarks",
    "pyproject.toml",
    ":(exclude)benchmarks/configs",
    ":(exclude)benchmarks/results",
    ":(exclude)benchmarks/README.md",
)

#: Run labels name the unpacked folder, so they stay short and path-safe.
LABEL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")

#: The pre-registered runs: label -> (config, Modal GPU string, timeout in s).
#: ``A100-40GB`` and ``H100!`` stop Modal from substituting an 80 GB A100 or an
#: H200. The two T4 controls run the same config; ``t4-control-1`` is the
#: baseline row of the cross-GPU comparison (scripts/gpu_compare_report.py).
RUNS: dict[str, tuple[str, str, int]] = {
    "t4-control-1": ("benchmarks/configs/qwen_modal_t4_control.yaml", "T4", 5400),
    "t4-control-2": ("benchmarks/configs/qwen_modal_t4_control.yaml", "T4", 5400),
    "a100": ("benchmarks/configs/qwen_modal_a100.yaml", "A100-40GB", 3600),
    "h100": ("benchmarks/configs/qwen_modal_h100.yaml", "H100!", 3600),
}

#: The only environment variables copied into ``modal_env.json``.
MODAL_FIELDS = (
    "MODAL_CLOUD_PROVIDER",
    "MODAL_ENVIRONMENT",
    "MODAL_IMAGE_ID",
    "MODAL_REGION",
    "MODAL_TASK_ID",
)

#: The pair every pre-registered config measures; the image caches these.
MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def changed_guarded_files(repo: Path, commit: str, base: str = BASE_COMMIT) -> list[str]:
    """Guarded files that differ between ``base`` and ``commit``.

    Parameters
    ----------
    repo : Path
        A git checkout that holds both commits.
    commit : str
        The commit to be measured.
    base : str
        The release commit the engine must match.

    Returns
    -------
    list of str
        Paths that differ; empty when the guard holds.

    Raises
    ------
    ValueError
        If ``commit`` does not descend from ``base``.
    """
    ancestor = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", base, commit], check=False
    )
    if ancestor.returncode != 0:
        raise ValueError(f"{commit} does not descend from the release commit {base}")
    names = _git(repo, "diff", "--name-only", base, commit, "--", *GUARDED_PATHS)
    return [line for line in names.splitlines() if line]


def checkout(
    url: str, commit: str, destination: Path, branch: str = "main", base: str = BASE_COMMIT
) -> str:
    """Clone ``url``, check out ``commit`` detached, and enforce the guard.

    Parameters
    ----------
    url : str
        Repository URL.
    commit : str
        Commit to measure (short or full hash).
    destination : Path
        Clone folder. Must not exist yet.
    branch : str
        The commit must be on ``origin/<branch>``.
    base : str
        The release commit the guard compares against.

    Returns
    -------
    str
        The full hash that was checked out.

    Raises
    ------
    ValueError
        If the commit is not on the branch, or a guarded file differs from
        :data:`BASE_COMMIT`.
    """
    subprocess.run(["git", "clone", "-q", url, str(destination)], check=True)
    _git(destination, "checkout", "-q", "--detach", commit)
    full = _git(destination, "rev-parse", "HEAD")
    on_branch = subprocess.run(
        ["git", "-C", str(destination), "merge-base", "--is-ancestor", full, f"origin/{branch}"],
        check=False,
    )
    if on_branch.returncode != 0:
        raise ValueError(f"{full} is not on origin/{branch}")
    changed = changed_guarded_files(destination, full, base)
    if changed:
        raise ValueError(f"guarded files differ from {base}: {changed}")
    return full


def install(repo: Path) -> None:
    """Install the checkout in editable mode without touching the pinned dependencies.

    The image already holds torch, Triton, transformers and the rest at
    fixed versions; ``--no-deps`` keeps pip from moving them.
    """
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo)], check=True
    )


def _command(args: list[str]) -> str | None:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


#: Fields kept from the first processor block of ``/proc/cpuinfo``. Family,
#: model and stepping identify the microarchitecture even when a sandbox
#: (Modal runs gVisor) reports the model name as ``unknown``.
_CPUINFO_FIELDS = (
    "vendor_id",
    "cpu family",
    "model",
    "model name",
    "stepping",
    "microcode",
    "cpu MHz",
    "cache size",
)


def _lscpu_model() -> str | None:
    text = _command(["lscpu"])
    if text:
        for line in text.splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "Model name":
                return value.strip()
    return None


def _proc_cpuinfo(path: Path = Path("/proc/cpuinfo")) -> dict[str, Any]:
    """Return the first processor block's identifying fields (empty if unreadable)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    fields: dict[str, Any] = {}
    for line in text.splitlines():
        if not line.strip():
            if fields:
                break
            continue
        key, separator, value = line.partition(":")
        key = key.strip()
        if not separator or key in fields:
            continue
        if key in _CPUINFO_FIELDS:
            fields[key] = value.strip()
        elif key == "flags":
            flags = value.split()
            fields["flags_count"] = len(flags)
            fields["avx512f"] = "avx512f" in flags
            fields["amx_tile"] = "amx_tile" in flags
    return fields


def _known(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower() not in {"", "unknown", "-"}


def _cpu_identity(cpuinfo: Path = Path("/proc/cpuinfo")) -> dict[str, Any]:
    """Name the host CPU: ``lscpu`` first, then ``/proc/cpuinfo``; keep both raw.

    Returns
    -------
    dict
        ``cpu_model`` (the first known name, else ``None``),
        ``cpu_model_source`` (``"lscpu"``, ``"/proc/cpuinfo"`` or ``None``) and
        ``cpu_info`` (the ``lscpu`` model name and the ``/proc/cpuinfo`` fields
        as read, ``unknown`` included).
    """
    lscpu = _lscpu_model()
    proc = _proc_cpuinfo(cpuinfo)
    model, source = None, None
    if _known(lscpu):
        model, source = lscpu, "lscpu"
    elif _known(proc.get("model name")):
        model, source = proc["model name"], "/proc/cpuinfo"
    return {
        "cpu_model": model,
        "cpu_model_source": source,
        "cpu_info": {"lscpu_model_name": lscpu, **proc},
    }


def _nvidia_smi() -> list[dict[str, str]]:
    fields = ("name", "driver_version", "memory.total", "power.limit", "clocks.max.sm")
    text = _command(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    )
    if not text:
        return []
    return [
        dict(zip(fields, (part.strip() for part in line.split(",")), strict=False))
        for line in text.splitlines()
    ]


def _gcc() -> str | None:
    text = _command(["gcc", "--version"])
    return text.splitlines()[0] if text else None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _snapshots(models: tuple[str, ...]) -> dict[str, str | None]:
    """Return the cached snapshot revision of each model (``None`` if not cached)."""
    revisions: dict[str, str | None] = {}
    for model in models:
        try:
            from huggingface_hub import snapshot_download

            path = snapshot_download(model, local_files_only=True)
        except Exception:  # noqa: BLE001 - recorded as unknown, never fatal
            revisions[model] = None
        else:
            revisions[model] = Path(path).name
    return revisions


def _safe_cpu_identity() -> dict[str, Any]:
    """Run :func:`_cpu_identity`; on any error record nulls and the error, never raise."""
    try:
        return {**_cpu_identity(), "cpu_probe_error": None}
    except Exception as exc:  # noqa: BLE001 - a probe failure must not stop a paid run
        return {
            "cpu_model": None,
            "cpu_model_source": None,
            "cpu_info": None,
            "cpu_probe_error": f"{type(exc).__name__}: {exc}",
        }


def host_environment(label: str, models: tuple[str, ...] = ()) -> dict[str, Any]:
    """Describe the machine and container for ``diagnostics/modal_env.json``.

    Parameters
    ----------
    label : str
        The run label (for example ``t4-control-1``).
    models : tuple of str
        Hub ids whose cached snapshot revision is recorded.

    Returns
    -------
    dict
        Label, CPU identity (:func:`_cpu_identity`), gcc version,
        ``nvidia-smi`` rows, versions, snapshots and the allowlisted
        ``MODAL_*`` variables that identify the task. Only
        :data:`MODAL_FIELDS` are read: a container can also hold tokens,
        and this file is committed.
    """
    cuda: dict[str, Any] = {}
    try:
        import torch

        cuda = {
            "available": torch.cuda.is_available(),
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": list(torch.cuda.get_device_capability(0))
            if torch.cuda.is_available()
            else None,
        }
    except ImportError:
        cuda = {"available": False}
    return {
        "label": label,
        **_safe_cpu_identity(),
        "cpu_count": os.cpu_count(),
        "gcc": _gcc(),
        "platform": platform.platform(),
        "nvidia_smi": _nvidia_smi(),
        "cuda": cuda,
        "versions": {
            name: _version(name)
            for name in ("torch", "triton", "transformers", "flashspec", "numpy", "pydantic")
        },
        "python": platform.python_version(),
        "model_snapshots": _snapshots(models),
        "modal": {key: os.environ[key] for key in MODAL_FIELDS if key in os.environ},
    }


#: A one-kernel Triton module, written to a file at run time so the runner
#: itself never imports Triton (it is Linux-only and optional).
_TRITON_PROBE = """
import triton
import triton.language as tl


@triton.jit
def add_one(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + 1, mask=mask)
"""


def _run_check(report: dict[str, Any], name: str, check: Callable[[], dict[str, Any]]) -> None:
    """Run one smoke check; record ``ok``, the seconds and any error, never raise."""
    started = time.perf_counter()
    try:
        result = check()
    except Exception as exc:  # noqa: BLE001 - every failure is recorded, the next check runs
        report["checks"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        report["checks"][name] = {"ok": bool(result.pop("ok", True)), **result}
    report["checks"][name]["seconds"] = time.perf_counter() - started


def _harness_import(repo: Path) -> dict[str, Any]:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    module = importlib.import_module("benchmarks.harness")
    origin = Path(str(module.__file__)).resolve()
    return {"ok": origin.is_relative_to(repo.resolve()), "file": str(origin)}


def _torch_compile(device: str) -> dict[str, Any]:
    import torch

    def body(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2 + 1

    # The engine's compiled path uses mode "reduce-overhead" (CUDA graphs).
    compiled = torch.compile(body, mode="reduce-overhead")
    x = torch.randn(1024, device=device)
    for _ in range(3):  # graphs are recorded after the warm-up calls
        out = compiled(x)
    torch.cuda.synchronize()
    return {"ok": bool(torch.allclose(out, body(x))), "calls": 3}


def _triton_launch(device: str) -> dict[str, Any]:
    import importlib.util
    import tempfile

    import torch

    folder = Path(tempfile.mkdtemp(prefix="fs_triton_probe_"))
    source = folder / "fs_triton_probe.py"
    source.write_text(_TRITON_PROBE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("fs_triton_probe", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {source}")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    n = 1000
    x = torch.arange(n, dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    probe.add_one[(4,)](x, out, n, BLOCK=256)
    torch.cuda.synchronize()
    return {"ok": bool(torch.equal(out, x + 1)), "triton": _version("triton")}


def smoke_check(
    models: tuple[str, ...], repo: Path | None = None, device: str = "cuda:0"
) -> dict[str, Any]:
    """Check that the measurement path can start on this machine. Nothing here is a benchmark.

    Checks, each recorded with ``ok``, seconds and any error (a failure does
    not stop the next check):

    - ``harness_import``: ``import benchmarks.harness`` from ``repo``;
    - ``torch_compile``: a tiny function under ``torch.compile`` with mode
      ``"reduce-overhead"`` (Inductor, Triton codegen, the host C compiler and
      CUDA graphs) matches eager;
    - ``triton_launch``: one hand-written Triton kernel launch gives x + 1;
    - ``model:<id>``: each model loads in fp16, one forward, finite logits,
      parameter count and peak memory.

    The GPU checks run only when CUDA is available.

    Parameters
    ----------
    models : tuple of str
        Hub ids to load.
    repo : Path or None
        The checkout to import the harness from (skipped when ``None``).
    device : str
        Torch device.

    Returns
    -------
    dict
        ``cuda_available``, ``checks`` and ``ok`` (every check passed and
        CUDA is available).
    """
    import torch

    report: dict[str, Any] = {"cuda_available": torch.cuda.is_available(), "checks": {}}
    if repo is not None:
        _run_check(report, "harness_import", lambda: _harness_import(repo))
    if torch.cuda.is_available():
        _run_check(report, "torch_compile", lambda: _torch_compile(device))
        _run_check(report, "triton_launch", lambda: _triton_launch(device))
        for model_id in models:
            _run_check(
                report, f"model:{model_id}", functools.partial(_load_model, model_id, device)
            )
    report["ok"] = report["cuda_available"] and all(
        check["ok"] for check in report["checks"].values()
    )
    return report


def _load_model(model_id: str, device: str) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # The same keyword the harness uses (benchmarks/harness.py), so the load path matches.
    loaded: Any = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)
    model = loaded.to(device)
    ids = tokenizer("def add(a, b):", return_tensors="pt").input_ids.to(device)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        logits = model(ids).logits
    result = {
        "ok": bool(torch.isfinite(logits).all()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "dtype": str(next(model.parameters()).dtype),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    }
    del model, loaded, logits
    torch.cuda.empty_cache()
    return result


def build(
    repo: Path, config: str, label: str, out: Path, models: tuple[str, ...] = ()
) -> tuple[Path, int]:
    """Run ``benchmarks/gpu_bundle.py`` on one config in ``repo``.

    Parameters
    ----------
    repo : Path
        The checkout (its HEAD is the measured commit).
    config : str
        Config path relative to ``repo``.
    label : str
        Run label, stored in ``diagnostics/modal_env.json`` and the zip name.
    out : Path
        Work folder for results, the environment record and the zip.
    models : tuple of str
        Hub ids whose snapshot revisions are recorded.

    Returns
    -------
    tuple of (Path, int)
        The zip path and ``gpu_bundle.py``'s exit code (0 when every config
        finished, 2 otherwise; the zip is written either way).

    Raises
    ------
    ValueError
        If ``label`` is not path-safe.
    """
    if not LABEL_PATTERN.match(label):
        raise ValueError(f"label {label!r} must match {LABEL_PATTERN.pattern}")
    out.mkdir(parents=True, exist_ok=True)
    commit = _git(repo, "rev-parse", "--short", "HEAD")
    environment = out / "modal_env.json"
    environment.write_text(
        json.dumps(host_environment(label, models), indent=2) + "\n", encoding="utf-8"
    )
    zip_path = out / f"flashspec_gpu_bundle_{commit}_{label}.zip"
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/gpu_bundle.py",
            "--config",
            config,
            "--output-dir",
            str(out / "work"),
            "--zip",
            str(zip_path),
            "--attach",
            str(environment),
        ],
        cwd=repo,
        check=False,
    )
    return zip_path, result.returncode


def main(argv: list[str] | None = None) -> int:
    """Build a bundle from an existing checkout (no clone, no guard)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--config", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    zip_path, code = build(args.repo.resolve(), args.config, args.label, args.out.resolve())
    print(f"Bundle: {zip_path} (gpu_bundle.py exit code {code})")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

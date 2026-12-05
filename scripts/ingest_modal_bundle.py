"""Validate a Modal GPU bundle and unpack it under ``benchmarks/results/gpu_modal/``.

Usage::

    python scripts/ingest_modal_bundle.py benchmarks/results/incoming/<bundle>.zip
    python scripts/ingest_modal_bundle.py --dry-run benchmarks/results/incoming/<bundle>.zip

A bundle from ``gpu_runs/modal_app.py`` is accepted only when it passes every
check of ``scripts/ingest_gpu_bundle.py`` (:func:`validate_bundle`) and:

- it carries ``diagnostics/modal_env.json`` whose label is one of the
  pre-registered runs (``gpu_runs/runner.py`` ``RUNS``);
- the manifest ran exactly that run's config, and the config's sha256 equals
  the file at the manifest commit;
- the manifest commit's engine, harness and prompt sets are byte-identical
  to the 0.3.2 release commit (the guard in ``gpu_runs/runner.py``);
- every result names the GPU the environment record saw.

It is unpacked to ``benchmarks/results/gpu_modal/<label>/<commit>/``, never
over an existing folder. Several GPUs share one commit, so the label keeps
them apart; ``benchmarks/results/gpu/`` and the README's generated T4 tables
are not touched. ``scripts/gpu_compare_report.py`` reads the unpacked runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from gpu_runs.runner import BASE_COMMIT, RUNS, changed_guarded_files  # noqa: E402
from scripts.ingest_gpu_bundle import BundleError, validate_bundle  # noqa: E402

DESTINATION = Path("benchmarks/results/gpu_modal")
ENVIRONMENT = "diagnostics/modal_env.json"

__all__ = ["DESTINATION", "ingest_modal", "main", "validate_modal_bundle"]


def _config_at(commit: str, path: str, repo: Path) -> bytes | None:
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True, check=False
    )
    return result.stdout if result.returncode == 0 else None


def validate_modal_bundle(
    zip_path: Path, *, repo: Path = Path("."), base: str = BASE_COMMIT
) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
    """Check one Modal bundle.

    Parameters
    ----------
    zip_path : Path
        The bundle zip.
    repo : Path
        The repository that holds the manifest commit.
    base : str
        The release commit the guard compares against.

    Returns
    -------
    tuple
        The run label, the manifest and the result documents.

    Raises
    ------
    BundleError
        Listing every problem, when the bundle is not accepted.
    """
    manifest, documents = validate_bundle(zip_path)
    errors: list[str] = []
    with zipfile.ZipFile(zip_path) as archive:
        if ENVIRONMENT not in archive.namelist():
            raise BundleError(f"{zip_path.name}: no {ENVIRONMENT}; not a Modal bundle")
        environment = json.loads(archive.read(ENVIRONMENT))
    label = str(environment.get("label"))
    if label not in RUNS:
        raise BundleError(f"{zip_path.name}: label {label!r} is not in RUNS {sorted(RUNS)}")
    config, _gpu, _timeout = RUNS[label]
    commit = str(manifest["git_commit"])
    rows = manifest.get("configs") or []
    if [row.get("path") for row in rows] != [config]:
        errors.append(f"manifest configs {[row.get('path') for row in rows]} != [{config!r}]")
    else:
        stored = _config_at(commit, config, repo)
        if stored is None:
            errors.append(f"{config} is not in {commit}")
        elif hashlib.sha256(stored).hexdigest() != rows[0].get("sha256"):
            errors.append(f"{config} sha256 differs from the file at {commit}")
    try:
        changed = changed_guarded_files(repo, commit, base)
    except (ValueError, subprocess.CalledProcessError) as exc:
        errors.append(f"guard: {exc}")
    else:
        if changed:
            errors.append(f"guarded files differ from the release commit: {changed}")
    seen = (environment.get("cuda") or {}).get("device_name")
    gpus = sorted({str((doc.get("hardware") or {}).get("gpu")) for doc in documents.values()})
    if not seen or gpus != [seen]:
        errors.append(f"results name GPU {gpus}, the environment record saw {seen!r}")
    if errors:
        raise BundleError(f"{zip_path.name}: " + "; ".join(errors))
    return label, manifest, documents


def ingest_modal(
    zips: list[Path],
    *,
    destination: Path = DESTINATION,
    repo: Path = Path("."),
    base: str = BASE_COMMIT,
    dry_run: bool = False,
) -> list[Path]:
    """Validate every zip, then unpack them; nothing is written if any is rejected.

    Returns
    -------
    list of Path
        The folders written (or that would be, on a dry run).

    Raises
    ------
    BundleError
        If a bundle is rejected or its folder already exists.
    """
    targets: list[tuple[Path, Path]] = []
    for path in zips:
        label, manifest, _documents = validate_modal_bundle(path, repo=repo, base=base)
        target = destination / label / str(manifest["git_commit"])
        if target.exists():
            raise BundleError(f"{target} exists; an ingested run is never overwritten")
        targets.append((path, target))
    if len({target for _path, target in targets}) != len(targets):
        raise BundleError("two bundles map to the same label and commit")
    if dry_run:
        return [target for _path, target in targets]
    for path, target in targets:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                out = target / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(archive.read(name))
        print(f"Accepted {path.name} -> {target}")
    return [target for _path, target in targets]


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns 0 when every bundle was accepted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        targets = ingest_modal(args.bundles, dry_run=args.dry_run)
    except BundleError as exc:
        print(f"Rejected: {exc}")
        return 1
    if args.dry_run:
        for target in targets:
            print(f"Would write {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

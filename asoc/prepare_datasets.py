#!/usr/bin/env python3
"""Safely acquire and prepare the three frozen ASOC datasets.

The module is inert when imported. Network access is possible only when the
CLI is invoked with both --execute and --acknowledge-source-terms. All bundled
loader work happens in a temporary sibling directory. Only missing, validated
artifacts are then published; existing files are never deleted or overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path("asoc/real_data_campaign.json")

if __package__ in {None, ""}:
    repo_root_string = str(REPO_ROOT)
    if repo_root_string not in sys.path:
        sys.path.insert(0, repo_root_string)


class PreparationError(ValueError):
    """A safe, user-actionable dataset preparation failure."""


@dataclass(frozen=True)
class Checksum:
    algorithm: str
    digest: str
    note: str = ""
    enforce: bool = True


@dataclass(frozen=True)
class ExpectedFile:
    path: str
    checksum: Checksum | None = None


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    root: Path
    sources: tuple[str, ...]
    info_url: str
    raw_files: tuple[ExpectedFile, ...]
    processed_files: tuple[ExpectedFile, ...]
    licensing_caveat: str

    @property
    def files(self) -> tuple[ExpectedFile, ...]:
        return self.raw_files + self.processed_files


DATASET_SPECS: dict[str, DatasetSpec] = {
    "P12": DatasetSpec(
        name="P12",
        root=Path("storage/datasets/P12"),
        sources=(
            "https://archive.physionet.org/challenge/2012/set-a.tar.gz",
            "https://archive.physionet.org/challenge/2012/set-b.tar.gz",
            "https://archive.physionet.org/challenge/2012/set-c.tar.gz",
        ),
        info_url="https://archive.physionet.org/challenge/2012/",
        raw_files=(
            ExpectedFile(
                "raw/set-a.tar.gz",
                Checksum(
                    "sha256",
                    "8cb250f179cd0952b4b9ebcf8954b63d70383131670fac1cfee13deaa13ca920",
                ),
            ),
            ExpectedFile(
                "raw/set-b.tar.gz",
                Checksum(
                    "sha256",
                    "b1637a2a423a8e76f8f087896cfc5fdf28f88519e1f4e874fbda69b2a64dac30",
                ),
            ),
            ExpectedFile(
                "raw/set-c.tar.gz",
                Checksum(
                    "sha256",
                    "a4a56b95bcee4d50a3874fe298bf2998f2ed0dd98a676579573dc10419329ee1",
                ),
            ),
        ),
        processed_files=tuple(
            ExpectedFile(f"processed/Physionet2012-set-{split}-sparse.tar")
            for split in ("A", "B", "C")
        ),
        licensing_caveat=(
            "The bundled loader declares no SPDX license. Review the current "
            "PhysioNet Challenge 2012 access, data-use, attribution, and "
            "redistribution terms before downloading or sharing data."
        ),
    ),
    "HumanActivity": DatasetSpec(
        name="HumanActivity",
        root=Path("storage/datasets/HumanActivity"),
        sources=(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00196/"
            "ConfLongDemo_JSI.txt",
        ),
        info_url=(
            "https://archive.ics.uci.edu/dataset/196/"
            "localization+data+for+person+activity"
        ),
        raw_files=(
            ExpectedFile(
                "raw/ConfLongDemo_JSI.txt",
                Checksum("md5", "280a677ae0d673ec9a50ada480d8a529"),
            ),
        ),
        processed_files=(ExpectedFile("processed/data.pt"),),
        licensing_caveat=(
            "The bundled legacy downloader declares no SPDX license. Review "
            "the current UCI dataset license, citation, and redistribution "
            "terms; this tool does not grant data rights."
        ),
    ),
    "USHCN": DatasetSpec(
        name="USHCN",
        root=Path("storage/datasets/USHCN"),
        sources=(
            "https://raw.githubusercontent.com/edebrouwer/gru_ode_bayes/"
            "master/gru_ode_bayes/datasets/Climate/small_chunked_sporadic.csv",
        ),
        info_url="https://github.com/edebrouwer/gru_ode_bayes",
        raw_files=(
            ExpectedFile(
                "raw/small_chunked_sporadic.csv",
                Checksum(
                    "sha256",
                    "671eb8d121522e98891c84197742a6c9e9bb5015e42b328a93ebdf2cfd393ecf",
                ),
            ),
        ),
        processed_files=(
            ExpectedFile(
                "processed/USHCN_DeBrouwer2019.parquet",
                Checksum(
                    "sha256",
                    "bbd12ab38b4b7f9c69a07409c26967fe16af3b608daae9816312859199b5ce86",
                    "Bundled processed-frame reference; parquet bytes depend "
                    "on the locked preparation environment.",
                    enforce=False,
                ),
            ),
        ),
        licensing_caveat=(
            "The underlying observations are from USHCN, but this artifact is "
            "a third-party preprocessed subset and the bundled loader declares "
            "no SPDX license. Review both NOAA and upstream repository terms."
        ),
    ),
}


def _hash_file(path: Path, algorithm: str = "sha256") -> str:
    try:
        digest = hashlib.new(algorithm)
    except ValueError as error:
        raise PreparationError(f"unsupported checksum algorithm: {algorithm}") from error
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _expected_map(spec: DatasetSpec) -> dict[str, ExpectedFile]:
    expected: dict[str, ExpectedFile] = {}
    for item in spec.files:
        relative = Path(item.path)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise PreparationError(
                f"{spec.name} has an unsafe expected path: {item.path!r}"
            )
        portable = relative.as_posix()
        if portable in expected:
            raise PreparationError(
                f"{spec.name} declares the expected file twice: {portable}"
            )
        expected[portable] = item
    return expected


def _allowed_directories(spec: DatasetSpec) -> set[str]:
    allowed: set[str] = set()
    for item in spec.files:
        parent = Path(item.path).parent
        while parent != Path("."):
            allowed.add(parent.as_posix())
            parent = parent.parent
    return allowed


def inspect_tree(
    root: Path, spec: DatasetSpec, *, require_complete: bool = False
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Validate a target/staging tree and return SHA-256 snapshots and gaps."""
    expected = _expected_map(spec)
    allowed_directories = _allowed_directories(spec)
    snapshots: dict[str, str] = {}

    if root.is_symlink():
        raise PreparationError(f"dataset root must not be a symbolic link: {root}")
    if root.exists() and not root.is_dir():
        raise PreparationError(f"dataset root is not a directory: {root}")

    if root.exists():
        for entry in sorted(root.rglob("*")):
            relative = entry.relative_to(root).as_posix()
            if entry.is_symlink():
                raise PreparationError(
                    f"symbolic links are forbidden in dataset roots: {entry}"
                )
            if entry.is_dir():
                if relative not in allowed_directories:
                    raise PreparationError(
                        f"unexpected directory in {spec.name} root: {relative}"
                    )
                continue
            if not entry.is_file():
                raise PreparationError(
                    f"non-regular entry in {spec.name} root: {relative}"
                )
            if relative not in expected:
                raise PreparationError(
                    f"unexpected file in {spec.name} root: {relative}"
                )

    for relative, item in expected.items():
        path = root / relative
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_file():
            raise PreparationError(f"expected a regular file: {path}")
        if path.stat().st_size <= 0:
            raise PreparationError(f"expected a non-empty file: {path}")
        if item.checksum is not None and item.checksum.enforce:
            observed = _hash_file(path, item.checksum.algorithm)
            if observed != item.checksum.digest:
                raise PreparationError(
                    f"{spec.name} checksum mismatch for {relative}: "
                    f"expected {item.checksum.algorithm}:{item.checksum.digest}, "
                    f"observed {observed}; the file was left untouched"
                )
        snapshots[relative] = _hash_file(path)

    missing = tuple(sorted(set(expected) - set(snapshots)))
    if require_complete and missing:
        raise PreparationError(
            f"{spec.name} preparation did not produce: {', '.join(missing)}"
        )
    return snapshots, missing


def load_campaign_config(path: Path, *, repo_root: Path) -> dict[str, Any]:
    root = repo_root.resolve()
    config_path = path if path.is_absolute() else root / path
    if config_path.is_symlink() or not config_path.is_file():
        raise PreparationError(f"campaign config is missing or not regular: {config_path}")
    resolved = config_path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise PreparationError("campaign config must be inside the repository") from error
    try:
        config = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise PreparationError(f"invalid campaign JSON: {error}") from error
    if not isinstance(config, dict) or not isinstance(config.get("datasets"), dict):
        raise PreparationError("campaign config must contain a datasets object")
    return config


def resolve_dataset_root(
    config: Mapping[str, Any],
    dataset_name: str,
    *,
    repo_root: Path,
    spec: DatasetSpec | None = None,
) -> Path:
    spec = DATASET_SPECS[dataset_name] if spec is None else spec
    try:
        configured = config["datasets"][dataset_name]["dataset_root_path"]
    except (KeyError, TypeError) as error:
        raise PreparationError(
            f"campaign config lacks dataset_root_path for {dataset_name}"
        ) from error
    expected = spec.root.as_posix()
    if configured != expected:
        raise PreparationError(
            f"{dataset_name} must use the frozen root {expected!r}, "
            f"not {configured!r}"
        )

    root = repo_root.resolve()
    target = root.joinpath(*spec.root.parts)
    probe = root
    for part in spec.root.parts:
        probe /= part
        if probe.is_symlink():
            raise PreparationError(
                f"frozen dataset-root component must not be a symlink: {probe}"
            )
    try:
        target.resolve(strict=False).relative_to(root)
    except ValueError as error:
        raise PreparationError(
            f"{dataset_name} dataset root escapes the repository"
        ) from error
    return target


@contextmanager
def _tsdm_storage(dataset_class: type[Any], root: Path):
    old_raw = dataset_class.RAWDATA_DIR
    old_processed = dataset_class.DATASET_DIR
    dataset_class.RAWDATA_DIR = root / "raw"
    dataset_class.DATASET_DIR = root / "processed"
    try:
        yield
    finally:
        dataset_class.RAWDATA_DIR = old_raw
        dataset_class.DATASET_DIR = old_processed


def _prepare_p12(root: Path) -> None:
    from data.dependencies.tsdm.datasets import Physionet2012

    with _tsdm_storage(Physionet2012, root):
        (root / "raw").mkdir(parents=True, exist_ok=True)
        (root / "processed").mkdir(parents=True, exist_ok=True)
        # This bundled class has a custom constructor that always loads data.
        # Build the inert instance explicitly so download/clean remain staged
        # and preserve any valid partial artifacts copied into the staging tree.
        dataset = object.__new__(Physionet2012)
        dataset.unravel_triplets = False
        dataset.download(force=False, validate=False)
        dataset.clean(force=False, validate=False)


def _prepare_ushcn(root: Path) -> None:
    from data.dependencies.tsdm.datasets import USHCN_DeBrouwer2019

    with _tsdm_storage(USHCN_DeBrouwer2019, root):
        dataset = USHCN_DeBrouwer2019(initialize=False)
        dataset.download(force=False, validate=False)
        dataset.clean(force=False, validate=False)


def _download_new_file(url: str, destination: Path) -> None:
    """Download one staging file, refusing even a staging-level overwrite."""
    import requests

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise PreparationError(f"refusing to overwrite staging file: {destination}")
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    try:
        with destination.open("xb") as handle:
            for block in response.iter_content(chunk_size=1024 * 1024):
                if block:
                    handle.write(block)
    except Exception:
        destination.unlink(missing_ok=True)
        raise


class _LocalResponse:
    """Minimal requests-like response used to reprocess a staged raw file."""

    def __init__(self, path: Path):
        self.path = path

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 8192):
        with self.path.open("rb") as handle:
            for block in iter(lambda: handle.read(chunk_size), b""):
                yield block


def _prepare_human_activity(root: Path) -> None:
    module = importlib.import_module(
        "data.dependencies.HumanActivity.HumanActivity"
    )
    dataset_class = module.HumanActivity
    source = DATASET_SPECS["HumanActivity"].sources[0]
    raw_path = root / "raw/ConfLongDemo_JSI.txt"
    processed_path = root / "processed/data.pt"

    if processed_path.exists():
        if not raw_path.exists():
            _download_new_file(source, raw_path)
        return

    if not raw_path.exists():
        dataset_class(root=str(root), download=True)
        return

    # The bundled loader combines download and processing, and opens its raw
    # destination with "wb". Feed it a private copy so the staged raw input can
    # be processed offline. The real target tree is never touched.
    backup = root.parent / f".human-activity-source-{uuid.uuid4().hex}"
    shutil.copyfile(raw_path, backup)
    original_get = module.requests.get
    module.requests.get = lambda *args, **kwargs: _LocalResponse(backup)
    try:
        dataset_class(root=str(root), download=True)
    finally:
        module.requests.get = original_get
        backup.unlink(missing_ok=True)


PREPARERS: dict[str, Callable[[Path], None]] = {
    "P12": _prepare_p12,
    "HumanActivity": _prepare_human_activity,
    "USHCN": _prepare_ushcn,
}


def _copy_existing_to_staging(
    target: Path, staging: Path, existing: Iterable[str]
) -> None:
    for relative in existing:
        source = target / relative
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination, follow_symlinks=False)


def _publish_missing(staging: Path, target: Path, missing: Iterable[str]) -> None:
    """Publish files atomically one by one without replacement semantics."""
    for relative in missing:
        source = staging / relative
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            raise PreparationError(
                f"refusing to overwrite concurrently created file: {destination}"
            )
        temporary = destination.parent / (
            f".{destination.name}.prepare-{uuid.uuid4().hex}"
        )
        try:
            with source.open("rb") as input_handle, temporary.open("xb") as output_handle:
                shutil.copyfileobj(input_handle, output_handle, 1024 * 1024)
                output_handle.flush()
                os.fsync(output_handle.fileno())
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_dataset(name: str, target: Path, spec: DatasetSpec) -> str:
    """Prepare one dataset while preserving every pre-existing target file."""
    initial, missing = inspect_tree(target, spec)
    if not missing:
        return "already complete and checksum-verified"

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".prepare-{name}-", dir=target.parent)
    )
    try:
        _copy_existing_to_staging(target, staging, initial)
        PREPARERS[name](staging)
        inspect_tree(staging, spec, require_complete=True)

        current, current_missing = inspect_tree(target, spec)
        if current != initial or current_missing != missing:
            raise PreparationError(
                f"{name} target changed during preparation; no file was overwritten"
            )
        _publish_missing(staging, target, missing)
        inspect_tree(target, spec, require_complete=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return f"prepared {len(missing)} missing artifact(s)"


def _print_source(spec: DatasetSpec) -> None:
    print(f"\n{spec.name}")
    print(f"  frozen root: {spec.root.as_posix()}")
    print(f"  information: {spec.info_url}")
    for source in spec.sources:
        print(f"  source: {source}")
    for item in spec.files:
        if item.checksum is None:
            print(f"  checksum: {item.path}: none declared by bundled loader")
        else:
            qualifier = "" if item.checksum.enforce else "reference-only "
            print(
                f"  {qualifier}checksum: {item.path}: "
                f"{item.checksum.algorithm}:{item.checksum.digest}"
            )
            if item.checksum.note:
                print(f"    note: {item.checksum.note}")
    print(f"  terms caveat: {spec.licensing_caveat}")


def _print_manifest_next_steps(names: Iterable[str], *, executed: bool) -> None:
    joined = " ".join(names)
    prefix = "Next" if executed else "After successful --execute preparation"
    print(f"\n{prefix}, freeze and verify the exact bytes:")
    print(
        "  python asoc/dataset_manifest.py --write --datasets "
        f"{joined}"
    )
    print(
        "  python asoc/dataset_manifest.py --check --datasets "
        f"{joined}"
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Dataset subset (default: P12 HumanActivity USHCN)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect roots and print sources; never access the network or write",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Run the staged download/processing workflow",
    )
    parser.add_argument(
        "--acknowledge-source-terms",
        action="store_true",
        help=(
            "Confirm that you reviewed upstream access/license terms; "
            "this flag is not a license grant"
        ),
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None, *, repo_root: Path = REPO_ROOT) -> int:
    args = _parse_args(argv)
    names = args.datasets or list(DATASET_SPECS)
    if len(names) != len(set(names)):
        raise PreparationError("dataset names must not be repeated")
    unknown = sorted(set(names) - set(DATASET_SPECS))
    if unknown:
        raise PreparationError(f"unknown datasets: {', '.join(unknown)}")

    config = load_campaign_config(args.config, repo_root=repo_root)
    targets: dict[str, Path] = {}
    for name in names:
        spec = DATASET_SPECS[name]
        targets[name] = resolve_dataset_root(
            config, name, repo_root=repo_root, spec=spec
        )
        _print_source(spec)

    if args.execute and not args.acknowledge_source_terms:
        raise PreparationError(
            "--execute requires --acknowledge-source-terms after reviewing "
            "the caveats printed above"
        )

    for name in names:
        spec = DATASET_SPECS[name]
        target = targets[name]
        if args.dry_run:
            existing, missing = inspect_tree(target, spec)
            status = (
                "complete"
                if not missing
                else f"{len(existing)} present, {len(missing)} missing"
            )
            print(f"{name}: DRY RUN ({status}); no files or directories changed")
        else:
            status = prepare_dataset(name, target, spec)
            print(f"{name}: {status}")

    _print_manifest_next_steps(names, executed=args.execute)
    return 0


def main(argv: list[str] | None = None, *, repo_root: Path = REPO_ROOT) -> int:
    try:
        return run(argv, repo_root=repo_root)
    except (PreparationError, OSError) as error:
        print(f"error: {error}", file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Freeze and validate dataset provenance for the ASOC real-data campaign.

The manifest is intentionally deterministic: it contains no timestamp or host
path, and its JSON representation is canonical.  Generation never downloads
data.  It inventories files already present below ``raw/`` and ``processed/``
and derives the exact split identities used by the three bundled loaders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "asoc" / "real_data_campaign.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "storage" / "asoc_dataset_manifests"
SHA256_PATTERN_LENGTH = 64


def canonical_json_bytes(value: Any) -> bytes:
    """Return the one canonical on-disk JSON representation."""
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory_tree(path: Path) -> dict[str, Any]:
    """Hash every regular file in a dataset tree, including its relative path."""
    if not path.is_dir():
        raise ValueError(f"required dataset directory is missing: {path}")

    files: list[dict[str, Any]] = []
    for candidate in sorted(path.rglob("*"), key=lambda item: item.as_posix()):
        if candidate.is_symlink():
            raise ValueError(f"dataset tree contains a symbolic link: {candidate}")
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise ValueError(f"dataset tree contains a non-regular entry: {candidate}")
        relative = candidate.relative_to(path).as_posix()
        files.append(
            {
                "path": relative,
                "size_bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )

    if not files:
        raise ValueError(f"dataset directory contains no files: {path}")

    tree_digest = hashlib.sha256()
    for entry in files:
        tree_digest.update(entry["path"].encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(entry["sha256"].encode("ascii"))
        tree_digest.update(b"\n")
    return {
        "file_count": len(files),
        "total_bytes": sum(entry["size_bytes"] for entry in files),
        "tree_sha256": tree_digest.hexdigest(),
        "tree_hash_algorithm": "SHA-256 over sorted POSIX path, NUL, SHA-256(file), LF",
        "files": files,
    }


def _as_int_list(values: Iterable[Any]) -> list[int]:
    result = []
    for value in values:
        item = value.item() if hasattr(value, "item") else value
        result.append(int(item))
    return result


def _p12_split_identities(_: Path, __: dict[str, Any]) -> dict[str, list[Any]]:
    from sklearn.model_selection import train_test_split

    all_ids = list(range(11981))
    train_val, test = train_test_split(all_ids, test_size=0.1, shuffle=False)
    train, validation = train_test_split(train_val, test_size=0.1, shuffle=False)
    return {
        "train": _as_int_list(train),
        "validation": _as_int_list(validation),
        "test": _as_int_list(test),
    }


def _ushcn_split_identities(_: Path, __: dict[str, Any]) -> dict[str, list[Any]]:
    from sklearn.model_selection import train_test_split

    all_ids = list(range(1114))
    train_val, test = train_test_split(
        all_ids, test_size=0.1, random_state=1
    )
    train, validation = train_test_split(
        train_val, test_size=0.1, random_state=1
    )
    return {
        "train": _as_int_list(train),
        "validation": _as_int_list(validation),
        "test": _as_int_list(test),
    }


def _load_human_activity_records(path: Path) -> list[Any]:
    try:
        import torch
    except ImportError as error:
        raise ValueError(
            "PyTorch is required to derive HumanActivity split identities"
        ) from error

    try:
        records = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # compatibility with older pinned PyTorch releases
        records = torch.load(path, map_location="cpu")
    if not isinstance(records, list) or not records:
        raise ValueError(f"HumanActivity processed file is not a non-empty list: {path}")
    return records


def _human_activity_split_identities(
    dataset_root: Path, dataset_config: dict[str, Any]
) -> dict[str, list[Any]]:
    from sklearn.model_selection import train_test_split

    processed_name = dataset_config["provenance"].get(
        "processed_records_file", "data.pt"
    )
    records_path = dataset_root / "processed" / processed_name
    if not records_path.is_file():
        raise ValueError(
            f"HumanActivity processed records are missing: {records_path}"
        )
    records = _load_human_activity_records(records_path)
    seen, test = train_test_split(
        records, train_size=0.9, random_state=42, shuffle=False
    )
    train, validation = train_test_split(
        seen, train_size=0.9, random_state=42, shuffle=False
    )
    history = int(dataset_config["context_length"])

    def chunk_identities(split_records: Iterable[Any]) -> list[Any]:
        identities: list[Any] = []
        for record in split_records:
            if not isinstance(record, (tuple, list)) or len(record) < 2:
                raise ValueError("HumanActivity record has an unexpected structure")
            record_id, timestamps = record[0], record[1]
            maximum = timestamps.max()
            maximum_value = maximum.item() if hasattr(maximum, "item") else maximum
            for start in range(0, int(maximum_value) - history, 4000):
                identities.append([str(record_id), start])
        return identities

    return {
        "train": chunk_identities(train),
        "validation": chunk_identities(validation),
        "test": chunk_identities(test),
    }


SPLIT_BUILDERS = {
    "P12": _p12_split_identities,
    "HumanActivity": _human_activity_split_identities,
    "USHCN": _ushcn_split_identities,
}


def split_manifest(
    dataset_name: str,
    dataset_root: Path,
    dataset_config: dict[str, Any],
) -> dict[str, Any]:
    try:
        identities = SPLIT_BUILDERS[dataset_name](dataset_root, dataset_config)
    except KeyError as error:
        raise ValueError(f"no ASOC split builder is defined for {dataset_name}") from error

    expected_counts = dataset_config["provenance"].get("expected_split_counts")
    counts = {name: len(values) for name, values in identities.items()}
    if expected_counts != counts:
        raise ValueError(
            f"{dataset_name} split counts {counts!r} do not match the frozen "
            f"counts {expected_counts!r}"
        )

    serialized_identities = [
        [split_name, identities[split_name]]
        for split_name in ("train", "validation", "test")
    ]
    split_sha256 = hashlib.sha256(
        canonical_json_bytes(serialized_identities)
    ).hexdigest()
    splits = {
        name: {
            "count": len(values),
            "identities_sha256": hashlib.sha256(
                canonical_json_bytes(values)
            ).hexdigest(),
        }
        for name, values in identities.items()
    }
    return {
        "identity_definition": dataset_config["provenance"]["split_identity"],
        "split_sha256": split_sha256,
        "splits": splits,
    }


def _resolve_inside_repo(relative_path: str, repo_root: Path) -> Path:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"provenance source path must be repository-relative: {path}")
    candidate = repo_root / path
    resolved = candidate.resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError as error:
        raise ValueError(f"provenance source escapes the repository: {path}") from error
    return candidate


def preprocessing_source_manifest(
    provenance: dict[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Hash the declared source closure that defines preprocessing."""

    configured = provenance.get("preprocessing_source_files")
    if not isinstance(configured, list) or not configured:
        raise ValueError(
            "preprocessing_source_files must be a non-empty list"
        )
    if any(not isinstance(item, str) or not item for item in configured):
        raise ValueError(
            "preprocessing_source_files entries must be non-empty strings"
        )
    if len(configured) != len(set(configured)):
        raise ValueError("preprocessing_source_files contains duplicates")
    loader_module = provenance.get("loader_module")
    if loader_module not in configured:
        raise ValueError(
            "preprocessing_source_files must include loader_module"
        )

    files = []
    for relative in sorted(configured):
        path = _resolve_inside_repo(relative, repo_root)
        if not path.is_file() or path.is_symlink():
            raise ValueError(
                "preprocessing source is missing or not a regular file: "
                + relative
            )
        files.append({"path": relative, "sha256": sha256_file(path)})

    tree_digest = hashlib.sha256()
    for entry in files:
        tree_digest.update(entry["path"].encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(entry["sha256"].encode("ascii"))
        tree_digest.update(b"\n")
    return {
        "files": files,
        "tree_sha256": tree_digest.hexdigest(),
        "tree_hash_algorithm": (
            "SHA-256 over sorted POSIX path, NUL, SHA-256(file), LF"
        ),
    }


def build_dataset_manifest(
    config: dict[str, Any], dataset_name: str, *, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    """Build a manifest from existing files without downloading anything."""
    try:
        dataset_config = config["datasets"][dataset_name]
        provenance = dataset_config["provenance"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"dataset {dataset_name!r} lacks a provenance configuration"
        ) from error

    configured_root = Path(dataset_config["dataset_root_path"]).expanduser()
    dataset_root = (
        configured_root
        if configured_root.is_absolute()
        else repo_root / configured_root
    ).resolve()
    loader_relative = provenance["loader_module"]
    loader_path = _resolve_inside_repo(loader_relative, repo_root)
    if not loader_path.is_file() or loader_path.is_symlink():
        raise ValueError(f"dataset loader is missing or not a regular file: {loader_relative}")
    preprocessing_sources = preprocessing_source_manifest(
        provenance, repo_root=repo_root
    )

    split = split_manifest(dataset_name, dataset_root, dataset_config)
    try:
        import sklearn

        sklearn_version = str(sklearn.__version__)
    except ImportError as error:
        raise ValueError("scikit-learn is required to freeze dataset splits") from error

    return {
        "schema_version": 2,
        "dataset": dataset_name,
        "dataset_root_layout": {"raw": "raw", "processed": "processed"},
        "hash_algorithm": "sha256",
        "preprocessing_sources": preprocessing_sources,
        "raw": inventory_tree(dataset_root / "raw"),
        "processed": inventory_tree(dataset_root / "processed"),
        "loader": {
            "module": loader_relative,
            "sha256": sha256_file(loader_path),
            "scikit_learn_version": sklearn_version,
            "split_strategy": provenance["split_strategy"],
            "context_length": dataset_config["context_length"],
            "prediction_length": dataset_config["prediction_length"],
        },
        **split,
    }


def write_dataset_manifest(path: Path, manifest: dict[str, Any]) -> str:
    """Atomically write a canonical manifest and return its file digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(manifest)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def validate_dataset_manifest(
    path: Path,
    config: dict[str, Any],
    dataset_name: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Refuse a non-canonical or stale manifest and return stampable evidence."""
    if not path.is_file() or path.is_symlink():
        raise ValueError(
            f"dataset manifest is missing: {path}; generate it with "
            "python asoc/dataset_manifest.py --write"
        )
    try:
        manifest_bytes = path.read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid dataset manifest {path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"dataset manifest is not a JSON object: {path}")
    if canonical_json_bytes(manifest) != manifest_bytes:
        raise ValueError(f"dataset manifest is not canonical JSON: {path}")

    current = build_dataset_manifest(config, dataset_name, repo_root=repo_root)
    if manifest != current:
        changed = sorted(
            key
            for key in set(manifest) | set(current)
            if manifest.get(key) != current.get(key)
        )
        raise ValueError(
            f"dataset manifest is stale for {dataset_name}; changed sections: "
            + ", ".join(changed)
        )

    resolved_path = path.resolve()
    try:
        portable_path = resolved_path.relative_to(repo_root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError("dataset manifests must be stored inside the repository") from error
    return {
        "dataset_manifest_path": portable_path,
        "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "dataset_raw_tree_sha256": manifest["raw"]["tree_sha256"],
        "dataset_processed_tree_sha256": manifest["processed"]["tree_sha256"],
        "dataset_loader_sha256": manifest["loader"]["sha256"],
        "split_sha256": manifest["split_sha256"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+", help="Optional dataset subset")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Write frozen manifests")
    mode.add_argument("--check", action="store_true", help="Validate existing manifests")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    datasets = args.datasets or list(config["datasets"])
    unknown = sorted(set(datasets) - set(config["datasets"]))
    if unknown:
        raise ValueError(f"unknown datasets: {', '.join(unknown)}")
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else REPO_ROOT / args.output_dir
    )

    for dataset_name in datasets:
        output_path = output_dir / f"{dataset_name}.json"
        if args.write:
            manifest = build_dataset_manifest(config, dataset_name)
            digest = write_dataset_manifest(output_path, manifest)
            print(f"wrote {output_path.relative_to(REPO_ROOT)} {digest}")
        else:
            evidence = validate_dataset_manifest(
                output_path, config, dataset_name
            )
            print(
                f"verified {evidence['dataset_manifest_path']} "
                f"{evidence['dataset_manifest_sha256']}"
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as error:
        print(f"error: {error}", file=os.sys.stderr)
        raise SystemExit(2) from error

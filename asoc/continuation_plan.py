"""Verify the frozen, failure-specific ASOC continuation plan."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any


EXPECTED_DATASETS = ("P12", "HumanActivity", "USHCN")
EXPECTED_SEEDS = (2024, 2025, 2026, 2027, 2028)
RETAINED_MODELS = (
    "LastObservation",
    "GRU_D",
    "mTAN",
    "Warpformer",
    "HyperIMTS",
    "APN",
    "tPatchGNN",
)
SUPERSEDED_MODEL = "Latent_ODE"
EXPECTED_PRIOR_CELLS = 108
EXPECTED_RETAINED_CELLS = 93
EXPECTED_SUPERSEDED_CELLS = 15
EXPECTED_NEW_CELLS = 50
MAX_SNAPSHOT_MEMBERS = 10_000
MAX_SNAPSHOT_FILE_BYTES = 64 * 1024 * 1024
MAX_SNAPSHOT_TOTAL_BYTES = 256 * 1024 * 1024


class ContinuationPlanError(ValueError):
    """Raised when the continuation plan or its prior evidence is invalid."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContinuationPlanError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ContinuationPlanError(f"{label} must be a JSON object")
    return value


def resolve_repo_path(value: Any, *, repo_root: Path, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ContinuationPlanError(f"{label} must be a non-empty path")
    candidate = Path(value)
    root = repo_root.resolve()
    unresolved = candidate if candidate.is_absolute() else root / candidate
    lexical = Path(os.path.abspath(unresolved))
    try:
        relative = lexical.relative_to(root)
    except ValueError as error:
        raise ContinuationPlanError(f"{label} escapes the repository") from error

    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ContinuationPlanError(f"{label} is not a regular file")
    try:
        resolved = lexical.resolve(strict=True)
    except OSError as error:
        raise ContinuationPlanError(f"{label} is not a regular file") from error
    if not resolved.is_file():
        raise ContinuationPlanError(f"{label} is not a regular file")
    return resolved


def _sha_reference(
    reference: Any, *, repo_root: Path, label: str
) -> tuple[Path, str]:
    if not isinstance(reference, dict):
        raise ContinuationPlanError(f"{label} must be an object")
    path = resolve_repo_path(
        reference.get("path"), repo_root=repo_root, label=f"{label}.path"
    )
    expected = reference.get("sha256")
    observed = sha256_file(path)
    if expected != observed:
        raise ContinuationPlanError(f"{label} SHA-256 does not match")
    return path, observed


def source_snapshot_fingerprint(path: Path) -> dict[str, Any]:
    """Hash safe regular-file members with the public source-tree algorithm."""
    entries: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    total_bytes = 0
    try:
        with tarfile.open(path, mode="r:gz") as archive:
            for member_index, member in enumerate(archive, start=1):
                if member_index > MAX_SNAPSHOT_MEMBERS:
                    raise ContinuationPlanError(
                        "prior source snapshot has too many members"
                    )
                name = member.name
                member_path = PurePosixPath(name)
                if (
                    not name
                    or "\\" in name
                    or member_path.is_absolute()
                    or ".." in member_path.parts
                    or member_path.as_posix() != name
                ):
                    raise ContinuationPlanError(
                        "prior source snapshot contains an unsafe path"
                    )
                if name in seen:
                    raise ContinuationPlanError(
                        "prior source snapshot contains duplicate members"
                    )
                seen.add(name)
                if not member.isfile():
                    raise ContinuationPlanError(
                        "prior source snapshot must contain regular files only"
                    )
                if (
                    member.size < 0
                    or member.size > MAX_SNAPSHOT_FILE_BYTES
                    or total_bytes + member.size > MAX_SNAPSHOT_TOTAL_BYTES
                ):
                    raise ContinuationPlanError(
                        "prior source snapshot exceeds the audit size limit"
                    )
                total_bytes += member.size
                stream = archive.extractfile(member)
                if stream is None:
                    raise ContinuationPlanError(
                        "prior source snapshot member could not be read"
                    )
                content_digest = hashlib.sha256()
                observed_size = 0
                with stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        observed_size += len(chunk)
                        if observed_size > member.size:
                            raise ContinuationPlanError(
                                "prior source snapshot member size changed"
                            )
                        content_digest.update(chunk)
                if observed_size != member.size:
                    raise ContinuationPlanError(
                        "prior source snapshot member is truncated"
                    )
                entries.append((name, content_digest.digest()))
    except ContinuationPlanError:
        raise
    except (OSError, EOFError, tarfile.TarError) as error:
        raise ContinuationPlanError(
            f"prior source snapshot is not a valid tar.gz archive: {error}"
        ) from error

    digest = hashlib.sha256()
    for name, content_digest in sorted(entries):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content_digest)
        digest.update(b"\n")
    return {
        "sha256": digest.hexdigest(),
        "file_count": len(entries),
        "total_bytes": total_bytes,
    }


def _expected_identities() -> set[tuple[str, str, int]]:
    identities: set[tuple[str, str, int]] = set()
    for dataset in EXPECTED_DATASETS:
        identities.add((dataset, "LastObservation", EXPECTED_SEEDS[0]))
        for model in (*RETAINED_MODELS[1:], SUPERSEDED_MODEL):
            for seed in EXPECTED_SEEDS:
                identities.add((dataset, model, seed))
    return identities


def _cell_identity(cell: Any) -> tuple[str, str, int]:
    if not isinstance(cell, dict):
        raise ContinuationPlanError("prior launch record contains a malformed cell")
    dataset = cell.get("dataset")
    model = cell.get("model")
    seed = cell.get("seed")
    if (
        not isinstance(dataset, str)
        or not isinstance(model, str)
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ContinuationPlanError("prior launch record contains an invalid identity")
    return dataset, model, seed


def _completed_and_verified(cell: dict[str, Any]) -> bool:
    verification = cell.get("verification")
    return (
        cell.get("status") == "completed"
        and cell.get("exit_code") == 0
        and isinstance(verification, dict)
        and verification.get("status") == "passed"
    )


def verify_plan(
    plan_path: Path,
    *,
    repo_root: Path,
    requested_models: list[str] | None = None,
    requested_datasets: list[str] | None = None,
    requested_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Verify the plan, old source snapshot, and exact failed launch record."""
    plan_path = resolve_repo_path(
        str(plan_path),
        repo_root=repo_root,
        label="continuation plan",
    )
    plan = read_object(plan_path, "continuation plan")
    if plan.get("schema_version") != 1 or plan.get("status") != "frozen":
        raise ContinuationPlanError(
            "continuation plan must have schema_version 1 and status 'frozen'"
        )
    if tuple(plan.get("datasets", [])) != EXPECTED_DATASETS:
        raise ContinuationPlanError("continuation plan datasets changed")
    if tuple(plan.get("seeds", [])) != EXPECTED_SEEDS:
        raise ContinuationPlanError("continuation plan seeds changed")
    if tuple(plan.get("retained_models", [])) != RETAINED_MODELS:
        raise ContinuationPlanError("continuation plan retained models changed")
    if plan.get("superseded_model") != SUPERSEDED_MODEL:
        raise ContinuationPlanError("continuation plan superseded model changed")
    counts = plan.get("counts")
    expected_counts = {
        "prior_final_cells": EXPECTED_PRIOR_CELLS,
        "retained_final_cells": EXPECTED_RETAINED_CELLS,
        "superseded_final_cells": EXPECTED_SUPERSEDED_CELLS,
        "new_latent_ode_cells": 15,
        "new_dtami_c_cells": 15,
        "new_ushcn_beta_cells": 20,
        "new_cells": EXPECTED_NEW_CELLS,
        "effective_publication_cells": 143,
    }
    if counts != expected_counts:
        raise ContinuationPlanError("continuation plan counts changed")

    prior_path, prior_sha256 = _sha_reference(
        plan.get("prior_launch_record"),
        repo_root=repo_root,
        label="prior_launch_record",
    )
    snapshot_path, snapshot_sha256 = _sha_reference(
        plan.get("prior_source_snapshot"),
        repo_root=repo_root,
        label="prior_source_snapshot",
    )
    prior = read_object(prior_path, "prior launch record")
    prior_reference = plan["prior_launch_record"]
    if (
        prior.get("schema_version") != 2
        or prior.get("campaign_id") != prior_reference.get("campaign_id")
        or prior.get("run_kind") != "final"
        or prior.get("status") != "failed"
        or prior.get("source_tree_sha256")
        != prior_reference.get("source_tree_sha256")
    ):
        raise ContinuationPlanError("prior launch record header changed")
    snapshot_tree = source_snapshot_fingerprint(snapshot_path)
    prior_source_tree = prior.get("source_tree")
    if (
        snapshot_tree["sha256"] != prior.get("source_tree_sha256")
        or not isinstance(prior_source_tree, dict)
        or prior_source_tree.get("sha256") != prior.get("source_tree_sha256")
        or prior_source_tree.get("file_count") != snapshot_tree["file_count"]
    ):
        raise ContinuationPlanError(
            "prior source snapshot does not reproduce the recorded source tree"
        )
    cells = prior.get("cells")
    if not isinstance(cells, list) or len(cells) != EXPECTED_PRIOR_CELLS:
        raise ContinuationPlanError("prior launch record must contain 108 cells")
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for cell in cells:
        identity = _cell_identity(cell)
        if identity in indexed:
            raise ContinuationPlanError("prior launch record has duplicate identities")
        indexed[identity] = cell
    if set(indexed) != _expected_identities():
        raise ContinuationPlanError("prior launch identities changed")

    retained = [
        cell for identity, cell in indexed.items()
        if identity[1] in RETAINED_MODELS
    ]
    superseded = [
        cell for identity, cell in indexed.items()
        if identity[1] == SUPERSEDED_MODEL
    ]
    if len(retained) != EXPECTED_RETAINED_CELLS:
        raise ContinuationPlanError("retained cell count is not 93")
    if any(not _completed_and_verified(cell) for cell in retained):
        raise ContinuationPlanError("a retained cell is not completed and verified")

    completed_superseded = [
        identity
        for identity, cell in indexed.items()
        if identity[1] == SUPERSEDED_MODEL and _completed_and_verified(cell)
    ]
    failed_superseded = [
        (identity, cell)
        for identity, cell in indexed.items()
        if identity[1] == SUPERSEDED_MODEL and not _completed_and_verified(cell)
    ]
    expected_failure = ("P12", SUPERSEDED_MODEL, 2024)
    if (
        len(superseded) != 15
        or len(completed_superseded) != 14
        or len(failed_superseded) != 1
        or failed_superseded[0][0] != expected_failure
    ):
        raise ContinuationPlanError("superseded Latent-ODE evidence changed")
    failed_cell = failed_superseded[0][1]
    failed_verification = failed_cell.get("verification")
    if (
        failed_cell.get("status") != "failed"
        or failed_cell.get("exit_code") != 1
        or not isinstance(failed_verification, dict)
        or failed_verification.get("status") != "failed"
    ):
        raise ContinuationPlanError("superseded Latent-ODE failure evidence changed")

    allowed_models = list(plan.get("allowed_final_candidate_subset", []))
    if allowed_models != [SUPERSEDED_MODEL]:
        raise ContinuationPlanError("allowed final candidate subset changed")
    if requested_models is not None and requested_models != allowed_models:
        raise ContinuationPlanError("requested models do not match the continuation plan")
    if requested_datasets is not None and tuple(requested_datasets) != EXPECTED_DATASETS:
        raise ContinuationPlanError("requested datasets do not match the continuation plan")
    if requested_seeds is not None and tuple(requested_seeds) != EXPECTED_SEEDS:
        raise ContinuationPlanError("requested seeds do not match the continuation plan")

    return {
        "verified": True,
        "path": plan_path.relative_to(repo_root.resolve()).as_posix(),
        "sha256": sha256_file(plan_path),
        "prior_launch_record_path": prior_path.relative_to(
            repo_root.resolve()
        ).as_posix(),
        "prior_launch_record_sha256": prior_sha256,
        "prior_source_tree_sha256": prior.get("source_tree_sha256"),
        "prior_source_snapshot_path": snapshot_path.relative_to(
            repo_root.resolve()
        ).as_posix(),
        "prior_source_snapshot_sha256": snapshot_sha256,
        "prior_source_snapshot_tree_sha256": snapshot_tree["sha256"],
        "prior_source_snapshot_file_count": snapshot_tree["file_count"],
        "allowed_final_candidate_subset": allowed_models,
        "retained_cells": len(retained),
        "superseded_cells": len(superseded),
        "new_cells": EXPECTED_NEW_CELLS,
    }

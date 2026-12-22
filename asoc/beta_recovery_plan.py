"""Verify the frozen, failure-specific DTAMI-C beta recovery plan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from asoc.continuation_plan import (
        ContinuationPlanError,
        resolve_repo_path,
        sha256_file,
        source_snapshot_fingerprint,
        verify_plan as verify_continuation_plan,
    )
except ModuleNotFoundError:  # direct script execution
    from continuation_plan import (  # type: ignore[no-redef]
        ContinuationPlanError,
        resolve_repo_path,
        sha256_file,
        source_snapshot_fingerprint,
        verify_plan as verify_continuation_plan,
    )


RECOVERY_ID = "dtami-c-beta-stability-recovery-v1"
ORIGINAL_SOURCE_SHA256 = (
    "540e0dc528a78d2ad7304d24e5a70f73e1132c5dca3aa56e46b6edfdfe107f35"
)
PRE_FIX_SOURCE_SHA256 = (
    "9c41e210c117ad25ff0c4ad367ad6705cd9eca80fa13fd1d2117942d8cf5215e"
)
EXPECTED_DATASETS = ("P12", "HumanActivity", "USHCN")
EXPECTED_BETAS = (0.0, 0.1, 0.5, 1.0)
EXPECTED_SEEDS = (2024, 2025, 2026, 2027, 2028)
COMPLETED_BETA_ZERO_SEEDS = (2024, 2026, 2027, 2028)
FAILED_BETA_ZERO_SEED = 2025
EXPECTED_COUNTS = {
    "retained_comparator_cells": 93,
    "retained_latent_ode_cells": 15,
    "retained_dtami_c_main_cells": 15,
    "retained_main_cells": 123,
    "superseded_beta_zero_cells": 5,
    "new_ushcn_beta_cells": 20,
    "effective_publication_cells": 143,
}
EXPECTED_RETAINED = {
    "latent-post-fix": ("Latent_ODE", 15),
    "dtami-main": ("DTAMI_C", 15),
}


class BetaRecoveryPlanError(ValueError):
    """Raised when recovery evidence or its exact scope is invalid."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise BetaRecoveryPlanError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> Any:
    raise BetaRecoveryPlanError(f"non-finite JSON value is forbidden: {value}")


def read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except BetaRecoveryPlanError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BetaRecoveryPlanError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise BetaRecoveryPlanError(f"{label} must be a JSON object")
    return value


def _require_exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    observed = set(value)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise BetaRecoveryPlanError(
            f"{label} fields changed (missing={missing}, extra={extra})"
        )


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _resolve(value: Any, *, repo_root: Path, label: str) -> Path:
    try:
        return resolve_repo_path(value, repo_root=repo_root, label=label)
    except ContinuationPlanError as error:
        raise BetaRecoveryPlanError(str(error)) from error


def _sha_reference(
    reference: Any,
    *,
    repo_root: Path,
    label: str,
    expected_fields: set[str] | None = None,
) -> tuple[Path, str]:
    if not isinstance(reference, dict):
        raise BetaRecoveryPlanError(f"{label} must be an object")
    if expected_fields is not None:
        _require_exact_keys(reference, expected_fields, label)
    path = _resolve(reference.get("path"), repo_root=repo_root, label=f"{label}.path")
    expected = reference.get("sha256")
    if not _is_sha256(expected) or sha256_file(path) != expected:
        raise BetaRecoveryPlanError(f"{label} SHA-256 does not match")
    portable = path.relative_to(repo_root.resolve()).as_posix()
    if reference.get("path") != portable:
        raise BetaRecoveryPlanError(f"{label}.path is not canonical")
    return path, expected


def _cell_identity(cell: Any) -> tuple[str, str, int]:
    if not isinstance(cell, dict):
        raise BetaRecoveryPlanError("launch record contains a malformed cell")
    dataset = cell.get("dataset")
    model = cell.get("model")
    seed = cell.get("seed")
    if (
        not isinstance(dataset, str)
        or not isinstance(model, str)
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise BetaRecoveryPlanError("launch record contains an invalid cell identity")
    return dataset, model, seed


def _cell_completed(cell: dict[str, Any]) -> bool:
    verification = cell.get("verification")
    return (
        cell.get("status") == "completed"
        and cell.get("exit_code") == 0
        and isinstance(verification, dict)
        and verification.get("status") == "passed"
    )


def _expected_identities(model: str) -> set[tuple[str, str, int]]:
    return {
        (dataset, model, seed)
        for dataset in EXPECTED_DATASETS
        for seed in EXPECTED_SEEDS
    }


def _verify_source_manifest(
    path: Path,
    *,
    source_sha256: str,
    file_count: int,
) -> dict[str, dict[str, Any]]:
    manifest = read_object(path, "pre-fix source manifest")
    _require_exact_keys(
        manifest,
        {"schema_version", "source_tree_sha256", "file_count", "files"},
        "pre-fix source manifest",
    )
    files = manifest.get("files")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("source_tree_sha256") != source_sha256
        or manifest.get("file_count") != file_count
        or not isinstance(files, list)
        or len(files) != file_count
    ):
        raise BetaRecoveryPlanError("pre-fix source manifest header changed")

    indexed: dict[str, dict[str, Any]] = {}
    for entry in files:
        if not isinstance(entry, dict):
            raise BetaRecoveryPlanError("pre-fix source manifest entry is malformed")
        _require_exact_keys(entry, {"path", "sha256", "bytes"}, "source manifest entry")
        name = entry.get("path")
        size = entry.get("bytes")
        digest = entry.get("sha256")
        if not isinstance(name, str) or not name:
            raise BetaRecoveryPlanError("source manifest path is invalid")
        pure = PurePosixPath(name)
        if (
            pure.is_absolute()
            or ".." in pure.parts
            or pure.as_posix() != name
            or name in indexed
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or not _is_sha256(digest)
        ):
            raise BetaRecoveryPlanError("source manifest entry changed")
        indexed[name] = entry
    return indexed


def _verified_launch_reference(
    reference: dict[str, Any],
    *,
    repo_root: Path,
    continuation_gate: dict[str, Any],
) -> dict[str, Any]:
    _require_exact_keys(
        reference,
        {
            "cohort",
            "path",
            "sha256",
            "campaign_id",
            "run_kind",
            "source_tree_sha256",
            "model",
            "cells",
        },
        "retained launch reference",
    )
    cohort = reference.get("cohort")
    spec = EXPECTED_RETAINED.get(cohort)
    if spec is None:
        raise BetaRecoveryPlanError("retained launch cohort changed")
    expected_model, expected_cells = spec
    path, digest = _sha_reference(
        reference,
        repo_root=repo_root,
        label=f"{cohort} launch record",
    )
    record = read_object(path, f"{cohort} launch record")
    cells = record.get("cells")
    controls = record.get("controls")
    if (
        reference.get("model") != expected_model
        or reference.get("cells") != expected_cells
        or reference.get("run_kind") != "final"
        or reference.get("source_tree_sha256") != PRE_FIX_SOURCE_SHA256
        or record.get("schema_version") != 2
        or record.get("status") != "completed"
        or record.get("campaign_id") != reference.get("campaign_id")
        or record.get("run_kind") != "final"
        or record.get("source_tree_sha256") != PRE_FIX_SOURCE_SHA256
        or not isinstance(cells, list)
        or len(cells) != expected_cells
        or not isinstance(controls, dict)
        or controls.get("models") != [expected_model]
        or tuple(controls.get("datasets", [])) != EXPECTED_DATASETS
        or controls.get("iterations") != 5
        or tuple(controls.get("seeds", [])) != EXPECTED_SEEDS
        or controls.get("train_epochs") != 300
    ):
        raise BetaRecoveryPlanError(f"{cohort} launch record changed")

    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for cell in cells:
        identity = _cell_identity(cell)
        if identity in indexed or not _cell_completed(cell):
            raise BetaRecoveryPlanError(f"{cohort} contains an invalid cell")
        indexed[identity] = cell
    if set(indexed) != _expected_identities(expected_model):
        raise BetaRecoveryPlanError(f"{cohort} identities changed")
    if cohort == "latent-post-fix" and record.get("continuation_plan") != continuation_gate:
        raise BetaRecoveryPlanError("Latent-ODE launch lost continuation provenance")

    return {
        "cohort": cohort,
        "path": reference["path"],
        "sha256": digest,
        "campaign_id": reference["campaign_id"],
        "run_kind": "final",
        "source_tree_sha256": PRE_FIX_SOURCE_SHA256,
        "model": expected_model,
        "cells": expected_cells,
    }


def _verify_failed_beta_launch(
    reference: Any,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    if not isinstance(reference, dict):
        raise BetaRecoveryPlanError("superseded beta launch must be an object")
    _require_exact_keys(
        reference,
        {
            "path",
            "sha256",
            "campaign_id",
            "run_kind",
            "source_tree_sha256",
            "beta",
            "cells",
            "completed_seeds",
            "failed_seed",
            "failure_metadata",
        },
        "superseded beta launch",
    )
    path, digest = _sha_reference(
        reference,
        repo_root=repo_root,
        label="superseded beta launch",
    )
    record = read_object(path, "superseded beta launch")
    cells = record.get("cells")
    controls = record.get("controls")
    overrides = record.get("config_overrides")
    beta_override = overrides.get("dtami_c_beta") if isinstance(overrides, dict) else None
    if (
        reference.get("campaign_id") != "20261029T045719885204Z"
        or reference.get("run_kind") != "final_reliability_beta_0"
        or reference.get("source_tree_sha256") != PRE_FIX_SOURCE_SHA256
        or reference.get("beta") != 0.0
        or reference.get("cells") != 5
        or tuple(reference.get("completed_seeds", [])) != COMPLETED_BETA_ZERO_SEEDS
        or reference.get("failed_seed") != FAILED_BETA_ZERO_SEED
        or record.get("schema_version") != 2
        or record.get("status") != "failed"
        or record.get("campaign_id") != reference.get("campaign_id")
        or record.get("run_kind") != reference.get("run_kind")
        or record.get("source_tree_sha256") != PRE_FIX_SOURCE_SHA256
        or not isinstance(cells, list)
        or len(cells) != 5
        or not isinstance(controls, dict)
        or controls.get("group") != "proposed"
        or controls.get("models") != ["DTAMI_C"]
        or controls.get("datasets") != ["USHCN"]
        or controls.get("iterations") != 5
        or tuple(controls.get("seeds", [])) != EXPECTED_SEEDS
        or controls.get("train_epochs") != 300
        or not isinstance(beta_override, dict)
        or beta_override.get("resolved") != 0.0
    ):
        raise BetaRecoveryPlanError("superseded beta=0 launch record changed")

    indexed: dict[int, dict[str, Any]] = {}
    for cell in cells:
        identity = _cell_identity(cell)
        if identity[:2] != ("USHCN", "DTAMI_C") or identity[2] in indexed:
            raise BetaRecoveryPlanError("superseded beta=0 identities changed")
        indexed[identity[2]] = cell
    if set(indexed) != set(EXPECTED_SEEDS):
        raise BetaRecoveryPlanError("superseded beta=0 seed panel changed")
    if any(not _cell_completed(indexed[seed]) for seed in COMPLETED_BETA_ZERO_SEEDS):
        raise BetaRecoveryPlanError("a completed beta=0 cell changed")
    failed = indexed[FAILED_BETA_ZERO_SEED]
    verification = failed.get("verification")
    runs = verification.get("runs") if isinstance(verification, dict) else None
    if (
        failed.get("status") != "failed"
        or failed.get("exit_code") != 1
        or not isinstance(verification, dict)
        or verification.get("status") != "failed"
        or verification.get("process_exit_code") != 1
        or not isinstance(runs, list)
        or len(runs) != 1
        or runs[0].get("run_status") != "failed"
    ):
        raise BetaRecoveryPlanError("the exact beta=0 seed-2025 failure changed")

    metadata_ref = reference.get("failure_metadata")
    metadata_path, metadata_digest = _sha_reference(
        metadata_ref,
        repo_root=repo_root,
        label="beta=0 failure metadata",
        expected_fields={"path", "sha256"},
    )
    expected_metadata = Path(runs[0].get("run_dir", "")) / "run_metadata.json"
    if metadata_ref["path"] != expected_metadata.as_posix():
        raise BetaRecoveryPlanError("failure metadata no longer matches the failed cell")
    metadata = read_object(metadata_path, "beta=0 failure metadata")
    if (
        metadata.get("run_status") != "failed"
        or metadata.get("failure_type") != "FloatingPointError"
        or metadata.get("non_finite_stage") != "train"
        or metadata.get("stopping_epoch") != 2
        or metadata.get("seed") != FAILED_BETA_ZERO_SEED
        or metadata.get("campaign_id") != reference.get("campaign_id")
        or metadata.get("launch_record") != reference.get("path")
        or metadata.get("source_tree_sha256") != PRE_FIX_SOURCE_SHA256
        or metadata.get("run_kind") != reference.get("run_kind")
    ):
        raise BetaRecoveryPlanError("beta=0 failure metadata changed")

    return {
        "path": reference["path"],
        "sha256": digest,
        "campaign_id": reference["campaign_id"],
        "run_kind": reference["run_kind"],
        "source_tree_sha256": PRE_FIX_SOURCE_SHA256,
        "beta": 0.0,
        "cells": 5,
        "completed_seeds": list(COMPLETED_BETA_ZERO_SEEDS),
        "failed_seed": FAILED_BETA_ZERO_SEED,
        "failure_metadata": {
            "path": metadata_ref["path"],
            "sha256": metadata_digest,
        },
    }


def _verify_failed_status(
    path: Path,
    *,
    continuation_gate: dict[str, Any],
    retained: list[dict[str, Any]],
) -> None:
    status = read_object(path, "failed continuation status")
    steps = status.get("steps")
    if (
        status.get("schema_version") != 2
        or status.get("workflow") != "continuation-campaign"
        or status.get("status") != "failed"
        or status.get("continuation_plan") != continuation_gate
        or status.get("retained_final_cells") != 93
        or status.get("new_campaign_cells") != 50
        or status.get("effective_publication_cells") != 143
        or status.get("continuation_source_tree", {}).get("sha256")
        != PRE_FIX_SOURCE_SHA256
        or status.get("continuation_source_tree", {}).get("file_count") != 249
        or not isinstance(steps, list)
        or len(steps) != 3
    ):
        raise BetaRecoveryPlanError("failed continuation status header changed")

    by_id = {
        step.get("id"): step
        for step in steps
        if isinstance(step, dict) and isinstance(step.get("id"), str)
    }
    if set(by_id) != {"latent_ode_repair", "dtami_c", "ushcn_beta"}:
        raise BetaRecoveryPlanError("failed continuation steps changed")
    expected = {
        "latent_ode_repair": ("completed", 0, 15),
        "dtami_c": ("completed", 0, 15),
        "ushcn_beta": ("failed", 1, 20),
    }
    retained_by_cohort = {item["cohort"]: item for item in retained}
    for step_id, (step_status, exit_code, cells) in expected.items():
        step = by_id[step_id]
        if (
            step.get("status") != step_status
            or step.get("exit_code") != exit_code
            or step.get("expected_cells") != cells
        ):
            raise BetaRecoveryPlanError(f"failed continuation step changed: {step_id}")
    if by_id["ushcn_beta"].get("launch_records") != []:
        raise BetaRecoveryPlanError("failed continuation unexpectedly attests beta launches")

    mappings = {
        "latent_ode_repair": "latent-post-fix",
        "dtami_c": "dtami-main",
    }
    for step_id, cohort in mappings.items():
        launch_records = by_id[step_id].get("launch_records")
        retained_ref = retained_by_cohort[cohort]
        if not isinstance(launch_records, list) or len(launch_records) != 1:
            raise BetaRecoveryPlanError(f"{step_id} launch mapping changed")
        status_ref = launch_records[0]
        for field in (
            "path",
            "sha256",
            "campaign_id",
            "run_kind",
            "source_tree_sha256",
            "cells",
        ):
            if status_ref.get(field) != retained_ref.get(field):
                raise BetaRecoveryPlanError(f"{step_id} launch reference changed")


def verify_plan(plan_path: Path, *, repo_root: Path) -> dict[str, Any]:
    """Verify the exact failed attempt and return a normalized recovery gate."""
    plan_path = _resolve(str(plan_path), repo_root=repo_root, label="beta recovery plan")
    plan = read_object(plan_path, "beta recovery plan")
    _require_exact_keys(
        plan,
        {
            "schema_version",
            "status",
            "recovery_id",
            "reason",
            "scope",
            "counts",
            "continuation_plan",
            "failed_continuation_status",
            "pre_fix_source",
            "required_model_fix",
            "retained_launch_records",
            "superseded_beta_launch",
        },
        "beta recovery plan",
    )
    if (
        plan.get("schema_version") != 1
        or plan.get("status") != "frozen"
        or plan.get("recovery_id") != RECOVERY_ID
        or not isinstance(plan.get("reason"), str)
        or not plan["reason"]
    ):
        raise BetaRecoveryPlanError("beta recovery plan header changed")

    scope = plan.get("scope")
    expected_scope = {
        "dataset": "USHCN",
        "model": "DTAMI_C",
        "betas": list(EXPECTED_BETAS),
        "seeds": list(EXPECTED_SEEDS),
        "iterations": 5,
        "train_epochs": 300,
    }
    if scope != expected_scope or plan.get("counts") != EXPECTED_COUNTS:
        raise BetaRecoveryPlanError("beta recovery scope or counts changed")

    continuation_ref = plan.get("continuation_plan")
    continuation_path, continuation_digest = _sha_reference(
        continuation_ref,
        repo_root=repo_root,
        label="continuation plan",
        expected_fields={"path", "sha256"},
    )
    try:
        continuation_gate = verify_continuation_plan(
            continuation_path,
            repo_root=repo_root,
        )
    except ContinuationPlanError as error:
        raise BetaRecoveryPlanError(
            f"referenced continuation plan did not verify: {error}"
        ) from error
    if (
        continuation_gate.get("path") != continuation_ref["path"]
        or continuation_gate.get("sha256") != continuation_digest
        or continuation_gate.get("prior_source_tree_sha256")
        != ORIGINAL_SOURCE_SHA256
        or continuation_gate.get("retained_cells") != 93
        or continuation_gate.get("superseded_cells") != 15
    ):
        raise BetaRecoveryPlanError("continuation-plan attestation changed")

    pre_fix = plan.get("pre_fix_source")
    if not isinstance(pre_fix, dict):
        raise BetaRecoveryPlanError("pre_fix_source must be an object")
    _require_exact_keys(
        pre_fix,
        {"source_tree_sha256", "file_count", "snapshot", "manifest"},
        "pre_fix_source",
    )
    if (
        pre_fix.get("source_tree_sha256") != PRE_FIX_SOURCE_SHA256
        or pre_fix.get("file_count") != 249
    ):
        raise BetaRecoveryPlanError("pre-fix source identity changed")
    snapshot_path, snapshot_digest = _sha_reference(
        pre_fix.get("snapshot"),
        repo_root=repo_root,
        label="pre-fix source snapshot",
        expected_fields={"path", "sha256"},
    )
    snapshot = source_snapshot_fingerprint(snapshot_path)
    if (
        snapshot.get("sha256") != PRE_FIX_SOURCE_SHA256
        or snapshot.get("file_count") != 249
    ):
        raise BetaRecoveryPlanError("pre-fix snapshot does not reproduce the source")
    manifest_path, manifest_digest = _sha_reference(
        pre_fix.get("manifest"),
        repo_root=repo_root,
        label="pre-fix source manifest",
        expected_fields={"path", "sha256"},
    )
    manifest_files = _verify_source_manifest(
        manifest_path,
        source_sha256=PRE_FIX_SOURCE_SHA256,
        file_count=249,
    )

    model_fix = plan.get("required_model_fix")
    if not isinstance(model_fix, dict):
        raise BetaRecoveryPlanError("required_model_fix must be an object")
    _require_exact_keys(
        model_fix,
        {
            "path",
            "pre_fix_sha256",
            "expected_post_fix_sha256",
            "contract",
        },
        "required_model_fix",
    )
    model_path = model_fix.get("path")
    if (
        model_path != "models/DTAMI_C.py"
        or model_fix.get("pre_fix_sha256")
        != "7e3179ad41cbc94b7f5a1c2be20cb1903b0388f5a2600dc3e6151d7a161e8bc0"
        or model_fix.get("expected_post_fix_sha256")
        != "eee1bd242e1728bf2bbdf469e1e327af8714f0088f22e4ff72dcacea845f45a0"
        or not isinstance(model_fix.get("contract"), str)
        or not model_fix["contract"]
        or manifest_files.get(model_path, {}).get("sha256")
        != model_fix.get("pre_fix_sha256")
    ):
        raise BetaRecoveryPlanError("required DTAMI-C correction contract changed")

    retained_raw = plan.get("retained_launch_records")
    if not isinstance(retained_raw, list) or len(retained_raw) != 2:
        raise BetaRecoveryPlanError("exactly two retained launch records are required")
    retained = [
        _verified_launch_reference(
            reference,
            repo_root=repo_root,
            continuation_gate=continuation_gate,
        )
        for reference in retained_raw
        if isinstance(reference, dict)
    ]
    if len(retained) != 2 or {item["cohort"] for item in retained} != set(EXPECTED_RETAINED):
        raise BetaRecoveryPlanError("retained launch mapping changed")

    status_path, status_digest = _sha_reference(
        plan.get("failed_continuation_status"),
        repo_root=repo_root,
        label="failed continuation status",
        expected_fields={"path", "sha256"},
    )
    _verify_failed_status(
        status_path,
        continuation_gate=continuation_gate,
        retained=retained,
    )
    superseded = _verify_failed_beta_launch(
        plan.get("superseded_beta_launch"),
        repo_root=repo_root,
    )

    return {
        "verified": True,
        "recovery_id": RECOVERY_ID,
        "path": plan_path.relative_to(repo_root.resolve()).as_posix(),
        "sha256": sha256_file(plan_path),
        "scope": expected_scope,
        "counts": dict(EXPECTED_COUNTS),
        "continuation_plan": continuation_gate,
        "failed_continuation_status": {
            "path": plan["failed_continuation_status"]["path"],
            "sha256": status_digest,
        },
        "pre_fix_source": {
            "source_tree_sha256": PRE_FIX_SOURCE_SHA256,
            "file_count": 249,
            "snapshot": {
                "path": pre_fix["snapshot"]["path"],
                "sha256": snapshot_digest,
            },
            "manifest": {
                "path": pre_fix["manifest"]["path"],
                "sha256": manifest_digest,
            },
        },
        "required_model_fix": dict(model_fix),
        "retained_launch_records": retained,
        "superseded_beta_launch": superseded,
    }


def corrected_model_sha256(
    gate: dict[str, Any],
    *,
    repo_root: Path,
) -> str:
    """Require the exact reviewed DTAMI-C implementation bytes."""
    fix = gate.get("required_model_fix")
    if not isinstance(fix, dict):
        raise BetaRecoveryPlanError("verified recovery gate lacks model-fix evidence")
    path = _resolve(fix.get("path"), repo_root=repo_root, label="corrected DTAMI-C model")
    observed = sha256_file(path)
    expected = fix.get("expected_post_fix_sha256")
    if not _is_sha256(expected) or observed != expected:
        raise BetaRecoveryPlanError(
            "DTAMI-C model does not match the frozen reviewed post-fix SHA-256 "
            f"(expected {expected}, observed {observed})"
        )
    return observed


__all__ = [
    "BetaRecoveryPlanError",
    "EXPECTED_BETAS",
    "EXPECTED_COUNTS",
    "EXPECTED_SEEDS",
    "PRE_FIX_SOURCE_SHA256",
    "RECOVERY_ID",
    "corrected_model_sha256",
    "verify_plan",
]

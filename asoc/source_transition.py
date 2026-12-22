"""Verify and apply the narrow ASOC source-cohort transition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from asoc.continuation_plan import (
        ContinuationPlanError,
        source_snapshot_fingerprint,
        verify_plan,
    )
    from asoc.beta_recovery_plan import (
        BetaRecoveryPlanError,
        RECOVERY_ID,
        verify_plan as verify_recovery_plan,
    )
except ModuleNotFoundError:  # direct execution/import from the asoc directory
    from continuation_plan import (  # type: ignore[no-redef]
        ContinuationPlanError,
        source_snapshot_fingerprint,
        verify_plan,
    )
    from beta_recovery_plan import (  # type: ignore[no-redef]
        BetaRecoveryPlanError,
        RECOVERY_ID,
        verify_plan as verify_recovery_plan,
    )


RETAINED_MODELS = (
    "LastObservation",
    "GRU_D",
    "mTAN",
    "Warpformer",
    "HyperIMTS",
    "APN",
    "tPatchGNN",
)
EXPECTED_DATASETS = ("P12", "HumanActivity", "USHCN")
EXPECTED_SEEDS = (2024, 2025, 2026, 2027, 2028)
ALL_COMPARATOR_MODELS = (*RETAINED_MODELS, "Latent_ODE")
EXPECTED_RELIABILITY_RUN_KINDS = {
    "final_reliability_beta_0": 0.0,
    "final_reliability_beta_0p1": 0.1,
    "final_reliability_beta_0p5": 0.5,
    "final_reliability_beta_1p0": 1.0,
}
ACTIVE_SPEC = {
    "retained-comparators": {
        "models": RETAINED_MODELS,
        "role": "retained",
        "count": 93,
    },
    "latent-post-fix": {
        "models": ("Latent_ODE",),
        "role": "replacement",
        "count": 15,
    },
    "dtami-main": {
        "models": ("DTAMI_C",),
        "role": "new",
        "count": 15,
    },
}
RECOVERY_BETA_COHORT = "ushcn-beta-stability-recovery"
SUPERSEDED_BETA_COHORT = "ushcn-beta-pre-stability-fix"


class SourceTransitionError(ValueError):
    """Raised when source-transition evidence is missing or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    normalized = dict(payload)
    normalized.pop("integrity", None)
    encoded = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise SourceTransitionError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> Any:
    raise SourceTransitionError(f"non-finite JSON value is forbidden: {value}")


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SourceTransitionError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise SourceTransitionError(f"{label} must be a JSON object")
    return value


def _require_exact_keys(
    value: dict[str, Any], expected: set[str], label: str
) -> None:
    observed = set(value)
    if observed != expected:
        raise SourceTransitionError(
            f"{label} fields changed "
            f"(missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)})"
        )


def _resolve_file(value: Any, *, repo_root: Path, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise SourceTransitionError(f"{label} must be a non-empty path")
    root = repo_root.resolve()
    raw = Path(value)
    candidate = raw if raw.is_absolute() else root / raw
    if candidate.is_symlink():
        raise SourceTransitionError(f"{label} must not be a symbolic link")
    path = candidate.resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise SourceTransitionError(f"{label} escapes the repository") from error
    if not path.is_file():
        raise SourceTransitionError(f"{label} is not a regular file")
    return path


def _verify_launch_reference(
    reference: Any,
    *,
    repo_root: Path,
    expected_source: str,
    expected_models: tuple[str, ...],
    expected_datasets: tuple[str, ...],
    expected_cells: int,
    expected_run_kind: str,
    allow_failed_record: bool,
    require_completed_cells: bool,
    expected_beta: float | None = None,
) -> dict[str, Any]:
    if not isinstance(reference, dict):
        raise SourceTransitionError("launch-record reference must be an object")
    path = _resolve_file(
        reference.get("path"), repo_root=repo_root, label="launch record"
    )
    portable = path.relative_to(repo_root.resolve()).as_posix()
    if reference.get("path") != portable:
        raise SourceTransitionError("launch record path is not canonical")
    observed_sha256 = sha256_file(path)
    if reference.get("sha256") != observed_sha256:
        raise SourceTransitionError(f"launch record hash changed: {path.name}")
    if reference.get("source_tree_sha256") != expected_source:
        raise SourceTransitionError(f"launch reference source changed: {path.name}")

    record = _read_object(path, "launch record")
    campaign_id = record.get("campaign_id")
    if (
        record.get("schema_version") != 2
        or record.get("source_tree_sha256") != expected_source
        or record.get("run_kind") != expected_run_kind
        or not isinstance(campaign_id, str)
        or not campaign_id
    ):
        raise SourceTransitionError(f"launch record provenance changed: {path.name}")
    allowed_statuses = {"completed", "failed"} if allow_failed_record else {"completed"}
    if record.get("status") not in allowed_statuses:
        raise SourceTransitionError(f"launch record status is invalid: {path.name}")

    cells = record.get("cells")
    expected_identities = _expected_identities(
        expected_models,
        expected_datasets,
    )
    if (
        not isinstance(cells, list)
        or len(cells) != expected_cells
        or len(expected_identities) != expected_cells
    ):
        raise SourceTransitionError(f"launch record cell count changed: {path.name}")
    observed_identities: set[tuple[str, str, int]] = set()
    for cell in cells:
        identity = _cell_identity(cell, label="launch-record cell")
        if identity in observed_identities:
            raise SourceTransitionError(
                f"launch record has duplicate cell identities: {path.name}"
            )
        observed_identities.add(identity)
        if require_completed_cells:
            verification = cell.get("verification")
            exit_code = cell.get("exit_code")
            if (
                cell.get("status") != "completed"
                or isinstance(exit_code, bool)
                or exit_code != 0
                or not isinstance(verification, dict)
                or verification.get("status") != "passed"
            ):
                raise SourceTransitionError(
                    f"launch record has an unverified cell: {path.name}"
                )
    if observed_identities != expected_identities:
        raise SourceTransitionError(f"launch record identities changed: {path.name}")

    declared_beta: float | None = None
    if expected_beta is not None:
        overrides = record.get("config_overrides")
        beta_override = (
            overrides.get("dtami_c_beta")
            if isinstance(overrides, dict)
            else None
        )
        raw_beta = (
            beta_override.get("resolved")
            if isinstance(beta_override, dict)
            else None
        )
        if isinstance(raw_beta, bool) or not isinstance(raw_beta, (int, float)):
            raise SourceTransitionError(
                f"reliability launch has no valid beta: {path.name}"
            )
        declared_beta = float(raw_beta)
        if declared_beta != expected_beta:
            raise SourceTransitionError(
                f"reliability launch beta changed: {path.name}"
            )

    verified = {
        "path": portable,
        "sha256": observed_sha256,
        "campaign_id": campaign_id,
        "run_kind": expected_run_kind,
        "source_tree_sha256": expected_source,
        "cells": len(cells),
    }
    if declared_beta is not None:
        verified["beta"] = declared_beta
    return verified


def _verify_legacy_transition_record(
    record_path: Path, *, repo_root: Path
) -> dict[str, Any]:
    """Freshly verify a completed transition record and all referenced files."""
    record_path = _resolve_file(
        str(record_path),
        repo_root=repo_root,
        label="source-transition record",
    )
    record = _read_object(record_path, "source-transition record")
    if (
        record.get("schema_version") != 1
        or record.get("status") != "completed"
        or record.get("transition_id")
        != "latent-ode-posterior-scale-floor-v1"
    ):
        raise SourceTransitionError("source-transition record header is invalid")
    integrity = record.get("integrity")
    if (
        not isinstance(integrity, dict)
        or integrity.get("payload_sha256") != canonical_payload_sha256(record)
    ):
        raise SourceTransitionError("source-transition payload hash does not match")
    embedded_plan = record.get("continuation_plan")
    if not isinstance(embedded_plan, dict):
        raise SourceTransitionError("verified continuation plan is missing")
    plan_path = _resolve_file(
        embedded_plan.get("path"),
        repo_root=repo_root,
        label="continuation plan",
    )
    try:
        verified_plan = verify_plan(plan_path, repo_root=repo_root)
    except ContinuationPlanError as error:
        raise SourceTransitionError(
            f"continuation plan did not verify: {error}"
        ) from error
    if embedded_plan != verified_plan:
        raise SourceTransitionError(
            "embedded continuation-plan attestation changed"
        )
    transition = record.get("source_transition")
    if not isinstance(transition, dict):
        raise SourceTransitionError("source_transition must be an object")
    old_source = transition.get("from_source_tree_sha256")
    new_source = transition.get("to_source_tree_sha256")
    if (
        not is_sha256(old_source)
        or not is_sha256(new_source)
        or old_source == new_source
        or transition.get("allowed_nonuniform_fields") != ["source_tree_sha256"]
    ):
        raise SourceTransitionError("source transition hashes or scope are invalid")
    if verified_plan.get("prior_source_tree_sha256") != old_source:
        raise SourceTransitionError("continuation plan and old source disagree")
    manifest_ref = transition.get("post_fix_source_manifest")
    if not isinstance(manifest_ref, dict):
        raise SourceTransitionError("post-fix source manifest is missing")
    manifest_path = _resolve_file(
        manifest_ref.get("path"),
        repo_root=repo_root,
        label="post-fix source manifest",
    )
    manifest_portable = manifest_path.relative_to(repo_root.resolve()).as_posix()
    if manifest_ref.get("path") != manifest_portable:
        raise SourceTransitionError("post-fix source manifest path is not canonical")
    if (
        sha256_file(manifest_path) != manifest_ref.get("sha256")
        or manifest_ref.get("source_tree_sha256") != new_source
    ):
        raise SourceTransitionError("post-fix source manifest changed")
    manifest = _read_object(manifest_path, "post-fix source manifest")
    _validate_source_manifest(
        manifest,
        expected_source=new_source,
        expected_file_count=manifest_ref.get("file_count"),
    )

    cohorts = record.get("active_cohorts")
    if not isinstance(cohorts, list) or len(cohorts) != 3:
        raise SourceTransitionError("exactly three active cohorts are required")
    resolved_cohorts = []
    seen_models: set[str] = set()
    for cohort in cohorts:
        if not isinstance(cohort, dict):
            raise SourceTransitionError("active cohort must be an object")
        cohort_id = cohort.get("id")
        expected = ACTIVE_SPEC.get(cohort_id)
        if expected is None:
            raise SourceTransitionError("unknown active cohort")
        models = tuple(cohort.get("models", []))
        if (
            models != expected["models"]
            or cohort.get("role") != expected["role"]
            or cohort.get("expected_run_count") != expected["count"]
            or seen_models.intersection(models)
        ):
            raise SourceTransitionError(f"active cohort changed: {cohort_id}")
        seen_models.update(models)
        source = cohort.get("source_tree_sha256")
        expected_source = old_source if cohort_id == "retained-comparators" else new_source
        if source != expected_source:
            raise SourceTransitionError(f"cohort source changed: {cohort_id}")
        references = cohort.get("launch_records")
        if not isinstance(references, list) or len(references) != 1:
            raise SourceTransitionError(f"cohort launch mapping changed: {cohort_id}")
        launch = _verify_launch_reference(
            references[0],
            repo_root=repo_root,
            expected_source=expected_source,
            expected_models=(
                ALL_COMPARATOR_MODELS
                if cohort_id == "retained-comparators"
                else models
            ),
            expected_datasets=EXPECTED_DATASETS,
            expected_cells=(
                108 if cohort_id == "retained-comparators" else expected["count"]
            ),
            expected_run_kind="final",
            allow_failed_record=cohort_id == "retained-comparators",
            require_completed_cells=cohort_id != "retained-comparators",
        )
        resolved_cohorts.append(
            {
                "id": cohort_id,
                "role": expected["role"],
                "models": list(models),
                "expected_run_count": expected["count"],
                "source_tree_sha256": expected_source,
                "launch_records": [launch],
            }
        )
    if set(seen_models) != {
        *RETAINED_MODELS,
        "Latent_ODE",
        "DTAMI_C",
    }:
        raise SourceTransitionError("active model panel is incomplete")

    superseded = record.get("superseded_cohorts")
    if not isinstance(superseded, list) or len(superseded) != 1:
        raise SourceTransitionError("one superseded cohort is required")
    old_latent = superseded[0]
    if (
        old_latent.get("id") != "latent-pre-fix"
        or old_latent.get("models") != ["Latent_ODE"]
        or old_latent.get("expected_run_count") != 15
        or old_latent.get("source_tree_sha256") != old_source
        or old_latent.get("replaced_by") != "latent-post-fix"
    ):
        raise SourceTransitionError("superseded cohort changed")
    old_reference = old_latent.get("launch_records")
    if not isinstance(old_reference, list) or len(old_reference) != 1:
        raise SourceTransitionError("superseded launch mapping changed")
    superseded_launch = _verify_launch_reference(
        old_reference[0],
        repo_root=repo_root,
        expected_source=old_source,
        expected_models=ALL_COMPARATOR_MODELS,
        expected_datasets=EXPECTED_DATASETS,
        expected_cells=108,
        expected_run_kind="final",
        allow_failed_record=True,
        require_completed_cells=False,
    )

    reliability_refs = record.get("reliability_launch_records")
    if not isinstance(reliability_refs, list) or len(reliability_refs) != 4:
        raise SourceTransitionError("four reliability launch records are required")
    reliability = []
    reliability_paths: set[str] = set()
    observed_run_kinds: set[str] = set()
    observed_betas: set[float] = set()
    for reference in reliability_refs:
        if not isinstance(reference, dict):
            raise SourceTransitionError(
                "reliability launch-record reference must be an object"
            )
        run_kind = reference.get("run_kind")
        if run_kind not in EXPECTED_RELIABILITY_RUN_KINDS:
            raise SourceTransitionError("reliability run kinds changed")
        launch = _verify_launch_reference(
            reference,
            repo_root=repo_root,
            expected_source=new_source,
            expected_models=("DTAMI_C",),
            expected_datasets=("USHCN",),
            expected_cells=5,
            expected_run_kind=run_kind,
            allow_failed_record=False,
            require_completed_cells=True,
            expected_beta=EXPECTED_RELIABILITY_RUN_KINDS[run_kind],
        )
        if (
            launch["path"] in reliability_paths
            or run_kind in observed_run_kinds
            or launch["beta"] in observed_betas
        ):
            raise SourceTransitionError("reliability launch mapping overlaps")
        reliability_paths.add(launch["path"])
        observed_run_kinds.add(run_kind)
        observed_betas.add(launch["beta"])
        reliability.append(launch)
    if (
        observed_run_kinds != set(EXPECTED_RELIABILITY_RUN_KINDS)
        or observed_betas != set(EXPECTED_RELIABILITY_RUN_KINDS.values())
    ):
        raise SourceTransitionError("reliability beta panel is incomplete")
    attestation = {
        "verified": True,
        "transition_id": record["transition_id"],
        "record_path": record_path.relative_to(repo_root.resolve()).as_posix(),
        "record_sha256": sha256_file(record_path),
        "payload_sha256": integrity["payload_sha256"],
        "from_source_tree_sha256": old_source,
        "to_source_tree_sha256": new_source,
        "allowed_nonuniform_fields": ["source_tree_sha256"],
        "active_cohorts": resolved_cohorts,
        "superseded_cohorts": [
            {
                "id": "latent-pre-fix",
                "models": ["Latent_ODE"],
                "expected_run_count": 15,
                "source_tree_sha256": old_source,
                "launch_records": [superseded_launch],
                "replaced_by": "latent-post-fix",
            }
        ],
        "reliability_launch_records": reliability,
        "post_fix_source_manifest": dict(manifest_ref),
    }
    return attestation


def _completed_cell(cell: dict[str, Any]) -> bool:
    verification = cell.get("verification")
    exit_code = cell.get("exit_code")
    return (
        cell.get("status") == "completed"
        and not isinstance(exit_code, bool)
        and exit_code == 0
        and isinstance(verification, dict)
        and verification.get("status") == "passed"
    )


def _verify_recovery_record(
    record_path: Path, *, repo_root: Path
) -> dict[str, Any]:
    """Verify the immutable beta recovery and normalize its three-source chain."""
    record_path = _resolve_file(
        str(record_path),
        repo_root=repo_root,
        label="beta recovery record",
    )
    record = _read_object(record_path, "beta recovery record")
    _require_exact_keys(
        record,
        {
            "schema_version",
            "status",
            "recovery_id",
            "reason",
            "completed_at",
            "recovery_plan",
            "corrected_model_sha256",
            "source_transition",
            "retained_main_cells",
            "new_reliability_cells",
            "retained_launch_records",
            "superseded_reliability_launch_records",
            "reliability_launch_records",
            "integrity",
        },
        "beta recovery record",
    )
    if (
        record.get("schema_version") != 1
        or record.get("status") != "completed"
        or record.get("recovery_id") != RECOVERY_ID
        or not isinstance(record.get("reason"), str)
        or not record["reason"]
        or not isinstance(record.get("completed_at"), str)
        or not record["completed_at"]
        or record.get("retained_main_cells") != 123
        or record.get("new_reliability_cells") != 20
    ):
        raise SourceTransitionError("beta recovery record header is invalid")

    integrity = record.get("integrity")
    if not isinstance(integrity, dict):
        raise SourceTransitionError("beta recovery integrity is missing")
    _require_exact_keys(
        integrity,
        {"canonicalization", "payload_sha256"},
        "beta recovery integrity",
    )
    if (
        integrity.get("canonicalization")
        != "UTF-8 JSON, sorted keys, compact separators"
        or integrity.get("payload_sha256") != canonical_payload_sha256(record)
    ):
        raise SourceTransitionError("beta recovery payload hash does not match")

    embedded_plan = record.get("recovery_plan")
    if not isinstance(embedded_plan, dict):
        raise SourceTransitionError("verified beta recovery plan is missing")
    plan_path = _resolve_file(
        embedded_plan.get("path"),
        repo_root=repo_root,
        label="beta recovery plan",
    )
    try:
        recovery_gate = verify_recovery_plan(plan_path, repo_root=repo_root)
    except BetaRecoveryPlanError as error:
        raise SourceTransitionError(
            f"beta recovery plan did not verify: {error}"
        ) from error
    if embedded_plan != recovery_gate:
        raise SourceTransitionError("embedded beta recovery plan attestation changed")

    required_fix = recovery_gate.get("required_model_fix")
    corrected_model_sha256 = record.get("corrected_model_sha256")
    pre_guard_model_sha256 = (
        required_fix.get("pre_fix_sha256")
        if isinstance(required_fix, dict)
        else None
    )
    if (
        not isinstance(required_fix, dict)
        or not is_sha256(pre_guard_model_sha256)
        or not is_sha256(corrected_model_sha256)
        or pre_guard_model_sha256 == corrected_model_sha256
        or corrected_model_sha256
        != required_fix.get("expected_post_fix_sha256")
    ):
        raise SourceTransitionError("attested DTAMI-C model hashes changed")

    continuation_gate = recovery_gate.get("continuation_plan")
    pre_fix = recovery_gate.get("pre_fix_source")
    if not isinstance(continuation_gate, dict) or not isinstance(pre_fix, dict):
        raise SourceTransitionError("beta recovery plan lost its source chain")
    original_source = continuation_gate.get("prior_source_tree_sha256")
    intermediate_source = pre_fix.get("source_tree_sha256")
    if not is_sha256(original_source) or not is_sha256(intermediate_source):
        raise SourceTransitionError("beta recovery plan source chain is invalid")

    transition = record.get("source_transition")
    if not isinstance(transition, dict):
        raise SourceTransitionError("source_transition must be an object")
    _require_exact_keys(
        transition,
        {
            "from_source_tree_sha256",
            "to_source_tree_sha256",
            "allowed_nonuniform_fields",
            "post_recovery_source_manifest",
            "post_recovery_source_snapshot",
        },
        "beta recovery source_transition",
    )
    recovery_source = transition.get("to_source_tree_sha256")
    if (
        transition.get("from_source_tree_sha256") != intermediate_source
        or not is_sha256(recovery_source)
        or recovery_source in {original_source, intermediate_source}
        or transition.get("allowed_nonuniform_fields")
        != ["source_tree_sha256"]
    ):
        raise SourceTransitionError("beta recovery source hashes or scope are invalid")

    manifest_ref = transition.get("post_recovery_source_manifest")
    if not isinstance(manifest_ref, dict):
        raise SourceTransitionError("post-recovery source manifest is missing")
    _require_exact_keys(
        manifest_ref,
        {"path", "sha256", "source_tree_sha256", "file_count"},
        "post-recovery source manifest reference",
    )
    manifest_path = _resolve_file(
        manifest_ref.get("path"),
        repo_root=repo_root,
        label="post-recovery source manifest",
    )
    if (
        manifest_ref.get("path")
        != manifest_path.relative_to(repo_root.resolve()).as_posix()
        or manifest_ref.get("source_tree_sha256") != recovery_source
        or manifest_ref.get("sha256") != sha256_file(manifest_path)
    ):
        raise SourceTransitionError("post-recovery source manifest changed")
    recovery_manifest = _read_object(
        manifest_path, "post-recovery source manifest"
    )
    _validate_source_manifest(
        recovery_manifest,
        expected_source=recovery_source,
        expected_file_count=manifest_ref.get("file_count"),
    )
    corrected_model_entries = [
        item
        for item in recovery_manifest["files"]
        if item.get("path") == "models/DTAMI_C.py"
    ]
    if (
        len(corrected_model_entries) != 1
        or corrected_model_entries[0].get("sha256") != corrected_model_sha256
    ):
        raise SourceTransitionError(
            "recovery source does not contain the attested corrected model"
        )

    snapshot_ref = transition.get("post_recovery_source_snapshot")
    if not isinstance(snapshot_ref, dict):
        raise SourceTransitionError("post-recovery source snapshot is missing")
    _require_exact_keys(
        snapshot_ref,
        {"path", "sha256", "source_tree_sha256", "file_count"},
        "post-recovery source snapshot reference",
    )
    snapshot_path = _resolve_file(
        snapshot_ref.get("path"),
        repo_root=repo_root,
        label="post-recovery source snapshot",
    )
    if (
        snapshot_ref.get("path")
        != snapshot_path.relative_to(repo_root.resolve()).as_posix()
        or snapshot_ref.get("sha256") != sha256_file(snapshot_path)
        or snapshot_ref.get("source_tree_sha256") != recovery_source
        or snapshot_ref.get("file_count") != manifest_ref.get("file_count")
    ):
        raise SourceTransitionError("post-recovery source snapshot changed")
    try:
        snapshot_fingerprint = source_snapshot_fingerprint(snapshot_path)
    except ContinuationPlanError as error:
        raise SourceTransitionError(
            f"post-recovery source snapshot did not verify: {error}"
        ) from error
    if (
        snapshot_fingerprint.get("sha256") != recovery_source
        or snapshot_fingerprint.get("file_count") != manifest_ref.get("file_count")
    ):
        raise SourceTransitionError(
            "post-recovery source snapshot does not reproduce the source"
        )

    prior_reference = {
        "path": continuation_gate.get("prior_launch_record_path"),
        "sha256": continuation_gate.get("prior_launch_record_sha256"),
        "source_tree_sha256": original_source,
    }
    original_launch = _verify_launch_reference(
        prior_reference,
        repo_root=repo_root,
        expected_source=original_source,
        expected_models=ALL_COMPARATOR_MODELS,
        expected_datasets=EXPECTED_DATASETS,
        expected_cells=108,
        expected_run_kind="final",
        allow_failed_record=True,
        require_completed_cells=False,
    )
    original_record = _read_object(
        _resolve_file(
            original_launch["path"],
            repo_root=repo_root,
            label="original final launch",
        ),
        "original final launch",
    )
    if any(
        cell.get("model") in RETAINED_MODELS and not _completed_cell(cell)
        for cell in original_record["cells"]
    ):
        raise SourceTransitionError("a retained comparator cell is not completed")

    retained_raw = record.get("retained_launch_records")
    expected_retained = recovery_gate.get("retained_launch_records")
    if (
        not isinstance(retained_raw, list)
        or retained_raw != expected_retained
        or len(retained_raw) != 2
    ):
        raise SourceTransitionError("retained main launch mapping changed")
    retained_by_cohort = {
        item.get("cohort"): item
        for item in retained_raw
        if isinstance(item, dict)
    }
    if set(retained_by_cohort) != {"latent-post-fix", "dtami-main"}:
        raise SourceTransitionError("retained main launch mapping is incomplete")
    retained_launches: dict[str, dict[str, Any]] = {}
    for cohort_id, model in (
        ("latent-post-fix", "Latent_ODE"),
        ("dtami-main", "DTAMI_C"),
    ):
        reference = retained_by_cohort[cohort_id]
        retained_launches[cohort_id] = _verify_launch_reference(
            reference,
            repo_root=repo_root,
            expected_source=intermediate_source,
            expected_models=(model,),
            expected_datasets=EXPECTED_DATASETS,
            expected_cells=15,
            expected_run_kind="final",
            allow_failed_record=False,
            require_completed_cells=True,
        )

    superseded_raw = record.get("superseded_reliability_launch_records")
    expected_superseded = recovery_gate.get("superseded_beta_launch")
    if (
        not isinstance(superseded_raw, list)
        or len(superseded_raw) != 1
        or superseded_raw[0] != expected_superseded
        or not isinstance(expected_superseded, dict)
    ):
        raise SourceTransitionError("superseded beta launch mapping changed")
    superseded_beta = _verify_launch_reference(
        expected_superseded,
        repo_root=repo_root,
        expected_source=intermediate_source,
        expected_models=("DTAMI_C",),
        expected_datasets=("USHCN",),
        expected_cells=5,
        expected_run_kind="final_reliability_beta_0",
        allow_failed_record=True,
        require_completed_cells=False,
        expected_beta=0.0,
    )
    if superseded_beta["path"] == original_launch["path"]:
        raise SourceTransitionError("superseded beta launch overlaps the final launch")

    reliability_raw = record.get("reliability_launch_records")
    if not isinstance(reliability_raw, list) or len(reliability_raw) != 4:
        raise SourceTransitionError("four recovered reliability launches are required")
    reliability: list[dict[str, Any]] = []
    reliability_paths: set[str] = set()
    reliability_campaigns: set[str] = set()
    run_kinds: set[str] = set()
    betas: set[float] = set()
    for reference in reliability_raw:
        if not isinstance(reference, dict):
            raise SourceTransitionError("recovered reliability reference is malformed")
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
            },
            "recovered reliability reference",
        )
        run_kind = reference.get("run_kind")
        expected_beta = EXPECTED_RELIABILITY_RUN_KINDS.get(run_kind)
        if expected_beta is None:
            raise SourceTransitionError("recovered reliability run kind changed")
        launch = _verify_launch_reference(
            reference,
            repo_root=repo_root,
            expected_source=recovery_source,
            expected_models=("DTAMI_C",),
            expected_datasets=("USHCN",),
            expected_cells=5,
            expected_run_kind=run_kind,
            allow_failed_record=False,
            require_completed_cells=True,
            expected_beta=expected_beta,
        )
        if (
            launch["path"] in reliability_paths
            or launch["campaign_id"] in reliability_campaigns
            or launch["run_kind"] in run_kinds
            or launch["beta"] in betas
            or launch["path"] == superseded_beta["path"]
            or launch["campaign_id"] == superseded_beta["campaign_id"]
        ):
            raise SourceTransitionError("recovered reliability launch mapping overlaps")
        reliability_paths.add(launch["path"])
        reliability_campaigns.add(launch["campaign_id"])
        run_kinds.add(launch["run_kind"])
        betas.add(launch["beta"])
        reliability.append(launch)
    if (
        run_kinds != set(EXPECTED_RELIABILITY_RUN_KINDS)
        or betas != set(EXPECTED_RELIABILITY_RUN_KINDS.values())
    ):
        raise SourceTransitionError("recovered reliability beta panel is incomplete")

    return {
        "verified": True,
        "transition_id": RECOVERY_ID,
        "record_path": record_path.relative_to(repo_root.resolve()).as_posix(),
        "record_sha256": sha256_file(record_path),
        "payload_sha256": integrity["payload_sha256"],
        "original_source_tree_sha256": original_source,
        "from_source_tree_sha256": intermediate_source,
        "to_source_tree_sha256": recovery_source,
        "pre_guard_model_sha256": pre_guard_model_sha256,
        "corrected_model_sha256": corrected_model_sha256,
        "allowed_nonuniform_fields": ["source_tree_sha256"],
        "recovery_plan": {
            "path": recovery_gate["path"],
            "sha256": recovery_gate["sha256"],
        },
        "active_cohorts": [
            {
                "id": "retained-comparators",
                "role": "retained",
                "models": list(RETAINED_MODELS),
                "expected_run_count": 93,
                "source_tree_sha256": original_source,
                "launch_records": [original_launch],
            },
            {
                "id": "latent-post-fix",
                "role": "replacement",
                "models": ["Latent_ODE"],
                "expected_run_count": 15,
                "source_tree_sha256": intermediate_source,
                "launch_records": [retained_launches["latent-post-fix"]],
            },
            {
                "id": "dtami-main",
                "role": "new",
                "models": ["DTAMI_C"],
                "expected_run_count": 15,
                "source_tree_sha256": intermediate_source,
                "launch_records": [retained_launches["dtami-main"]],
            },
        ],
        "superseded_cohorts": [
            {
                "id": "latent-pre-fix",
                "models": ["Latent_ODE"],
                "expected_run_count": 15,
                "source_tree_sha256": original_source,
                "launch_records": [original_launch],
                "replaced_by": "latent-post-fix",
            },
            {
                "id": SUPERSEDED_BETA_COHORT,
                "models": ["DTAMI_C"],
                "expected_run_count": 5,
                "source_tree_sha256": intermediate_source,
                "launch_records": [dict(expected_superseded)],
                "replaced_by": RECOVERY_BETA_COHORT,
            },
        ],
        "reliability_launch_records": sorted(
            reliability, key=lambda item: item["beta"]
        ),
        "post_fix_source_manifest": dict(manifest_ref),
        "post_fix_source_snapshot": dict(snapshot_ref),
    }


def verify_transition_record(
    record_path: Path, *, repo_root: Path
) -> dict[str, Any]:
    """Freshly verify either the original transition or its beta recovery."""
    resolved = _resolve_file(
        str(record_path),
        repo_root=repo_root,
        label="source-transition record",
    )
    record = _read_object(resolved, "source-transition record")
    if "recovery_id" in record:
        if record.get("recovery_id") != RECOVERY_ID:
            raise SourceTransitionError("unknown beta recovery identity")
        return _verify_recovery_record(resolved, repo_root=repo_root)
    return _verify_legacy_transition_record(resolved, repo_root=repo_root)


def apply_transition_to_rows(
    rows: list[dict[str, Any]], attestation: dict[str, Any]
) -> None:
    """Classify superseded rows and verify exact active/reliability mappings."""
    active: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    expected_active: dict[str, set[tuple[str, str, int]]] = {}
    observed_active: dict[str, set[tuple[str, str, int]]] = {}
    for cohort in attestation["active_cohorts"]:
        launch = cohort["launch_records"][0]
        cohort_id = cohort["id"]
        expected_active[cohort_id] = _expected_identities(
            tuple(cohort["models"]),
            EXPECTED_DATASETS,
        )
        observed_active[cohort_id] = set()
        for model in cohort["models"]:
            key = (launch["path"], model)
            if key in active:
                raise SourceTransitionError("active cohort mapping overlaps")
            active[key] = (cohort, launch)

    superseded: dict[
        tuple[str, str],
        tuple[dict[str, Any], dict[str, Any]],
    ] = {}
    expected_superseded: dict[str, set[tuple[str, str, int]]] = {}
    observed_superseded: dict[str, set[tuple[str, str, int]]] = {}
    for cohort in attestation["superseded_cohorts"]:
        cohort_id = cohort["id"]
        if cohort_id == "latent-pre-fix":
            datasets = EXPECTED_DATASETS
        elif cohort_id == SUPERSEDED_BETA_COHORT:
            datasets = ("USHCN",)
        else:
            raise SourceTransitionError("unknown superseded cohort")
        launch = cohort["launch_records"][0]
        expected_superseded[cohort_id] = _expected_identities(
            tuple(cohort["models"]),
            datasets,
        )
        observed_superseded[cohort_id] = set()
        for model in cohort["models"]:
            key = (launch["path"], model)
            if key in superseded:
                raise SourceTransitionError("superseded cohort mapping overlaps")
            superseded[key] = (cohort, launch)

    reliability_by_path: dict[str, dict[str, Any]] = {}
    expected_reliability = _expected_identities(
        ("DTAMI_C",),
        ("USHCN",),
    )
    observed_reliability: dict[str, set[tuple[str, str, int]]] = {}
    for launch in attestation["reliability_launch_records"]:
        launch_path = launch["path"]
        if launch_path in reliability_by_path:
            raise SourceTransitionError("reliability launch mapping overlaps")
        reliability_by_path[launch_path] = launch
        observed_reliability[launch_path] = set()

    active_beta_cohort = (
        RECOVERY_BETA_COHORT
        if attestation.get("transition_id") == RECOVERY_ID
        else "ushcn-beta-post-fix"
    )
    assignments: list[tuple[dict[str, Any], str, bool]] = []
    for row in rows:
        campaign = row.get("campaign")
        launch_path = str(row.get("launch_record_path"))
        model = row.get("model")
        source = row.get("source_tree_sha256")
        campaign_id = row.get("campaign_id")

        superseded_binding = superseded.get((launch_path, str(model)))
        if (
            campaign == "final"
            and superseded_binding is not None
            and superseded_binding[0]["id"] == "latent-pre-fix"
        ):
            cohort, launch = superseded_binding
            if (
                source != cohort["source_tree_sha256"]
                or campaign_id != launch["campaign_id"]
            ):
                raise SourceTransitionError("superseded Latent-ODE provenance changed")
            identity = _cell_identity(row, label="superseded final row")
            cohort_id = cohort["id"]
            if (
                identity not in expected_superseded[cohort_id]
                or identity in observed_superseded[cohort_id]
            ):
                raise SourceTransitionError(
                    "superseded Latent-ODE identities changed"
                )
            observed_superseded[cohort_id].add(identity)
            assignments.append((row, cohort_id, True))
            continue

        if campaign == "final":
            binding = active.get((launch_path, str(model)))
            if binding is None:
                raise SourceTransitionError(
                    f"unclassified or mismatched final row: {launch_path}/{model}"
                )
            cohort, launch = binding
            if (
                source != cohort["source_tree_sha256"]
                or campaign_id != launch["campaign_id"]
            ):
                raise SourceTransitionError(
                    f"unclassified or mismatched final row: {launch_path}/{model}"
                )
            identity = _cell_identity(row, label="active final row")
            cohort_id = cohort["id"]
            if (
                identity not in expected_active[cohort_id]
                or identity in observed_active[cohort_id]
            ):
                raise SourceTransitionError(
                    f"active cohort identities changed: {cohort_id}"
                )
            observed_active[cohort_id].add(identity)
            assignments.append((row, cohort_id, False))
            continue

        if campaign == "reliability":
            is_transition_row = (
                row.get("dataset") == "USHCN"
                and model == "DTAMI_C"
            )
            if (
                superseded_binding is not None
                and superseded_binding[0]["id"] == SUPERSEDED_BETA_COHORT
            ):
                cohort, launch = superseded_binding
                raw_beta = row.get("beta")
                if (
                    not is_transition_row
                    or source != cohort["source_tree_sha256"]
                    or campaign_id != launch["campaign_id"]
                    or isinstance(raw_beta, bool)
                    or not isinstance(raw_beta, (int, float))
                    or float(raw_beta) != float(launch["beta"])
                ):
                    raise SourceTransitionError(
                        "superseded beta row provenance changed"
                    )
                identity = _cell_identity(
                    row, label="superseded beta row"
                )
                cohort_id = cohort["id"]
                if (
                    identity not in expected_superseded[cohort_id]
                    or identity in observed_superseded[cohort_id]
                ):
                    raise SourceTransitionError(
                        "superseded beta identities changed"
                    )
                observed_superseded[cohort_id].add(identity)
                assignments.append((row, cohort_id, True))
                continue

            launch = reliability_by_path.get(launch_path)
            if launch is None:
                if is_transition_row:
                    raise SourceTransitionError(
                        "USHCN reliability row is not bound to the transition"
                    )
                continue
            if (
                not is_transition_row
                or source != launch["source_tree_sha256"]
                or campaign_id != launch["campaign_id"]
            ):
                raise SourceTransitionError(
                    "reliability row does not match transition"
                )
            raw_beta = row.get("beta")
            if (
                isinstance(raw_beta, bool)
                or not isinstance(raw_beta, (int, float))
                or float(raw_beta) != launch.get("beta")
            ):
                raise SourceTransitionError(
                    "reliability row beta does not match its launch"
                )
            identity = _cell_identity(row, label="reliability row")
            if (
                identity not in expected_reliability
                or identity in observed_reliability[launch["path"]]
            ):
                raise SourceTransitionError(
                    "reliability launch identities changed"
                )
            observed_reliability[launch["path"]].add(identity)
            assignments.append((row, active_beta_cohort, False))

    for cohort in attestation["active_cohorts"]:
        cohort_id = cohort["id"]
        if observed_active[cohort_id] != expected_active[cohort_id]:
            raise SourceTransitionError(
                f"active cohort count changed: {cohort_id}"
            )
    for cohort_id, expected in expected_superseded.items():
        if observed_superseded[cohort_id] != expected:
            raise SourceTransitionError(
                f"superseded cohort count changed: {cohort_id}"
            )
    if any(
        identities != expected_reliability
        for identities in observed_reliability.values()
    ):
        raise SourceTransitionError(
            "each USHCN beta launch must bind all five seeds"
        )

    for row, cohort_id, should_supersede in assignments:
        row["source_transition_cohort"] = cohort_id
        if should_supersede:
            row["original_campaign"] = row["campaign"]
            row["campaign"] = "superseded"


def _cell_identity(value: Any, *, label: str) -> tuple[str, str, int]:
    if not isinstance(value, dict):
        raise SourceTransitionError(f"{label} must be an object")
    dataset = value.get("dataset")
    model = value.get("model")
    seed = value.get("seed")
    if (
        not isinstance(dataset, str)
        or not dataset
        or not isinstance(model, str)
        or not model
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise SourceTransitionError(f"{label} identity is invalid")
    return dataset, model, seed


def _expected_identities(
    models: tuple[str, ...], datasets: tuple[str, ...]
) -> set[tuple[str, str, int]]:
    return {
        (dataset, model, seed)
        for dataset in datasets
        for model in models
        for seed in (
            (EXPECTED_SEEDS[0],) if model == "LastObservation" else EXPECTED_SEEDS
        )
    }


def _validate_source_manifest(
    manifest: dict[str, Any],
    *,
    expected_source: str,
    expected_file_count: Any,
) -> None:
    files = manifest.get("files")
    file_count = manifest.get("file_count")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("source_tree_sha256") != expected_source
        or isinstance(file_count, bool)
        or not isinstance(file_count, int)
        or isinstance(expected_file_count, bool)
        or not isinstance(expected_file_count, int)
        or file_count != expected_file_count
        or not isinstance(files, list)
        or file_count != len(files)
    ):
        raise SourceTransitionError("post-fix source manifest is inconsistent")

    digest = hashlib.sha256()
    previous_path: str | None = None
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "sha256", "bytes"}:
            raise SourceTransitionError("post-fix source manifest entry is invalid")
        portable = item.get("path")
        content_sha256 = item.get("sha256")
        byte_count = item.get("bytes")
        if (
            not isinstance(portable, str)
            or not portable
            or "\\" in portable
            or PurePosixPath(portable).is_absolute()
            or PurePosixPath(portable).as_posix() != portable
            or ".." in PurePosixPath(portable).parts
            or previous_path is not None
            and portable <= previous_path
            or not is_sha256(content_sha256)
            or isinstance(byte_count, bool)
            or not isinstance(byte_count, int)
            or byte_count < 0
        ):
            raise SourceTransitionError("post-fix source manifest entry is invalid")
        digest.update(portable.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(content_sha256))
        digest.update(b"\n")
        previous_path = portable
    if digest.hexdigest() != expected_source:
        raise SourceTransitionError(
            "post-fix source manifest entries do not match its source tree"
        )

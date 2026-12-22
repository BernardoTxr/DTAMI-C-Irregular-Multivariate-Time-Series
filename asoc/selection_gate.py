#!/usr/bin/env python3
"""Freeze and verify ASOC fixed-comparator feasibility evidence.

The comparator identities are fixed before any new run. This gate deliberately
accepts only a small, test-blind evidence schema proving that the predeclared
tPatchGNN and Latent_ODE cells trained with finite validation loss and reloaded
strictly. It never opens metric files or launch records and cannot rank or
replace comparators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN = REPO_ROOT / "asoc" / "real_data_campaign.json"
DEFAULT_MATRIX = REPO_ROOT / "asoc" / "experiment_matrix.json"
DEFAULT_RECORD = REPO_ROOT / "asoc" / "selection_record.json"
CATEGORIES = ("graph_or_patch", "continuous_time")


class GateError(ValueError):
    """Selection evidence or configuration violates the frozen policy."""


def _reject_json_constant(value: str) -> None:
    raise GateError(f"non-finite JSON constant is forbidden: {value}")


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, json.JSONDecodeError) as error:
        raise GateError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(value, dict):
        raise GateError(f"expected a JSON object in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise GateError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def portable_path(path: Path, repo_root: Path) -> str:
    try:
        relative = path.resolve(strict=True).relative_to(repo_root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise GateError(f"path must exist inside the repository: {path}") from error
    return relative.as_posix()


def resolve_portable(path_text: str, repo_root: Path) -> Path:
    if not isinstance(path_text, str) or not path_text:
        raise GateError("artifact references must be non-empty relative paths")
    portable = PurePosixPath(path_text)
    if portable.is_absolute() or ".." in portable.parts or "\\" in path_text:
        raise GateError(f"artifact reference is not portable: {path_text!r}")
    resolved = (repo_root / Path(*portable.parts)).resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError as error:
        raise GateError(f"artifact reference escapes the repository: {path_text!r}") from error
    return resolved


def file_reference(path: Path, repo_root: Path) -> dict[str, str]:
    return {
        "path": portable_path(path, repo_root),
        "sha256": sha256_file(path),
    }


def require_shape(
    value: Any,
    *,
    required: set[str],
    allowed: set[str],
    location: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GateError(f"{location} must be an object")
    missing = required - set(value)
    extra = set(value) - allowed
    if missing:
        raise GateError(f"{location} is missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise GateError(f"{location} has forbidden fields: {', '.join(sorted(extra))}")
    return value


def _normalized_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def reject_test_metric_fields(value: Any, location: str = "evidence") -> None:
    """Reject common test-result keys anywhere in selection evidence."""
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = _normalized_key(str(key))
            if (
                normalized in {"mse", "mae", "rmse", "loss_test"}
                or "test_metric" in normalized
                or normalized.startswith("test_")
                or normalized.endswith("_test")
            ):
                raise GateError(f"{location} contains forbidden test-metric field {key!r}")
            reject_test_metric_fields(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_test_metric_fields(child, f"{location}[{index}]")


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _validate_reference(value: Any, location: str) -> dict[str, str]:
    reference = require_shape(
        value,
        required={"path", "sha256"},
        allowed={"path", "sha256"},
        location=location,
    )
    path_text = reference["path"]
    if not isinstance(path_text, str):
        raise GateError(f"{location}.path must be a string")
    # Validate syntax without opening the referenced launch/metadata artifact.
    portable = PurePosixPath(path_text)
    if portable.is_absolute() or ".." in portable.parts or "\\" in path_text:
        raise GateError(f"{location}.path is not portable")
    if not _is_sha256(reference["sha256"]):
        raise GateError(f"{location}.sha256 must be a SHA-256 hex digest")
    return {"path": path_text, "sha256": reference["sha256"].lower()}


def _strict_reload(value: Any, location: str) -> tuple[dict[str, Any] | None, bool]:
    if value is None:
        return None, False
    reload_record = require_shape(
        value,
        required={
            "required",
            "status",
            "succeeded",
            "strict",
            "missing_keys",
            "unexpected_keys",
        },
        allowed={
            "required",
            "status",
            "succeeded",
            "strict",
            "source",
            "format",
            "missing_keys",
            "unexpected_keys",
        },
        location=location,
    )
    passed = (
        reload_record["required"] is True
        and reload_record["status"] == "succeeded"
        and reload_record["succeeded"] is True
        and reload_record["strict"] is True
        and reload_record["missing_keys"] == []
        and reload_record["unexpected_keys"] == []
    )
    return reload_record, passed


def validate_evidence(path: Path, repo_root: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    evidence = read_json(path)
    reject_test_metric_fields(evidence)
    require_shape(
        evidence,
        required={
            "schema_version",
            "kind",
            "campaign_id",
            "run_kind",
            "source_launch_record",
            "attempts",
        },
        allowed={
            "schema_version",
            "kind",
            "campaign_id",
            "run_kind",
            "source_launch_record",
            "attempts",
        },
        location=str(path),
    )
    if evidence["schema_version"] != 1:
        raise GateError(f"{path}: unsupported schema_version")
    if evidence["kind"] != "asoc-candidate-preflight-selection-evidence":
        raise GateError(f"{path}: unexpected evidence kind")
    if not isinstance(evidence["campaign_id"], str) or not evidence["campaign_id"]:
        raise GateError(f"{path}: campaign_id must be a non-empty string")
    if not isinstance(evidence["run_kind"], str) or "preflight" not in evidence["run_kind"].lower():
        raise GateError(f"{path}: run_kind must identify a preflight")
    source_launch = _validate_reference(
        evidence["source_launch_record"], f"{path}.source_launch_record"
    )
    if not isinstance(evidence["attempts"], list) or not evidence["attempts"]:
        raise GateError(f"{path}: attempts must be a non-empty list")

    attempts: list[dict[str, Any]] = []
    for index, raw in enumerate(evidence["attempts"]):
        location = f"{path}.attempts[{index}]"
        attempt = require_shape(
            raw,
            required={
                "attempt_id",
                "model",
                "category",
                "dataset",
                "seed",
                "attempted",
                "process_exit_code",
                "status",
                "best_validation_loss",
                "checkpoint_reload",
                "run_metadata",
                "failure_reason",
            },
            allowed={
                "attempt_id",
                "model",
                "category",
                "dataset",
                "seed",
                "attempted",
                "process_exit_code",
                "status",
                "best_validation_loss",
                "checkpoint_reload",
                "run_metadata",
                "failure_reason",
            },
            location=location,
        )
        for key in ("attempt_id", "model", "category", "dataset", "status"):
            if not isinstance(attempt[key], str) or not attempt[key]:
                raise GateError(f"{location}.{key} must be a non-empty string")
        if attempt["category"] not in CATEGORIES:
            raise GateError(f"{location}.category is invalid")
        if not isinstance(attempt["seed"], int) or isinstance(attempt["seed"], bool):
            raise GateError(f"{location}.seed must be an integer")
        if not isinstance(attempt["attempted"], bool):
            raise GateError(f"{location}.attempted must be boolean")
        if attempt["process_exit_code"] is not None and (
            not isinstance(attempt["process_exit_code"], int)
            or isinstance(attempt["process_exit_code"], bool)
        ):
            raise GateError(f"{location}.process_exit_code must be integer or null")
        if attempt["best_validation_loss"] is not None and not _is_finite_number(
            attempt["best_validation_loss"]
        ):
            raise GateError(f"{location}.best_validation_loss must be finite or null")
        if attempt["failure_reason"] is not None and not isinstance(
            attempt["failure_reason"], str
        ):
            raise GateError(f"{location}.failure_reason must be string or null")
        metadata = (
            None
            if attempt["run_metadata"] is None
            else _validate_reference(attempt["run_metadata"], f"{location}.run_metadata")
        )
        reload_record, reload_passed = _strict_reload(
            attempt["checkpoint_reload"], f"{location}.checkpoint_reload"
        )
        attempts.append(
            {
                **attempt,
                "checkpoint_reload": reload_record,
                "run_metadata": metadata,
                "source_evidence": portable_path(path, repo_root),
                "source_launch_record": source_launch,
                "qualifies": (
                    attempt["attempted"] is True
                    and attempt["process_exit_code"] == 0
                    and attempt["status"] == "completed"
                    and _is_finite_number(attempt["best_validation_loss"])
                    and reload_passed
                    and metadata is not None
                ),
            }
        )
    return file_reference(path, repo_root), attempts


def _selection_pair(config: dict[str, Any], matrix: dict[str, Any]) -> dict[str, str]:
    try:
        campaign_pair = config["candidate_selection_policy"]["current_selection"]
        matrix_pair = matrix["models"]["final_selection"]
    except (KeyError, TypeError) as error:
        raise GateError("campaign and matrix selection fields are required") from error
    if not isinstance(campaign_pair, dict) or set(campaign_pair) != set(CATEGORIES):
        raise GateError("campaign current_selection must contain exactly both categories")
    if not isinstance(matrix_pair, dict) or matrix_pair.get("status") != "frozen":
        raise GateError("matrix final_selection.status must be 'frozen'")
    matrix_values = {category: matrix_pair.get(category) for category in CATEGORIES}
    if campaign_pair != matrix_values:
        raise GateError("campaign and matrix frozen candidate pairs disagree")
    return {category: campaign_pair[category] for category in CATEGORIES}


def _candidate_universe(
    config: dict[str, Any], matrix: dict[str, Any]
) -> tuple[dict[str, list[str]], list[str]]:
    try:
        campaign_groups = config["model_groups"]["candidates"]
        matrix_groups = matrix["models"]["preflight_candidates"]
        campaign_datasets = list(config["datasets"])
        matrix_datasets = list(matrix["datasets"])
    except (KeyError, TypeError) as error:
        raise GateError("candidate groups or datasets are missing") from error
    groups: dict[str, list[str]] = {}
    for category in CATEGORIES:
        campaign_names = campaign_groups.get(category)
        matrix_names = matrix_groups.get(category)
        if (
            not isinstance(campaign_names, list)
            or not campaign_names
            or any(not isinstance(name, str) or not name for name in campaign_names)
            or len(set(campaign_names)) != len(campaign_names)
        ):
            raise GateError(f"invalid campaign candidate group {category}")
        if campaign_names != matrix_names:
            raise GateError(f"campaign and matrix candidate group {category} disagree")
        groups[category] = campaign_names
    if campaign_datasets != matrix_datasets or not campaign_datasets:
        raise GateError("campaign and matrix dataset lists disagree")
    return groups, campaign_datasets


def build_frozen_record(
    *,
    repo_root: Path,
    campaign_path: Path,
    matrix_path: Path,
    evidence_paths: list[Path],
    graph_or_patch: str,
    continuous_time: str,
    rationale_path: Path,
    frozen_at_utc: str | None = None,
) -> dict[str, Any]:
    campaign = read_json(campaign_path)
    matrix = read_json(matrix_path)
    groups, datasets = _candidate_universe(campaign, matrix)
    requested = {
        "graph_or_patch": graph_or_patch,
        "continuous_time": continuous_time,
    }
    for category, model in requested.items():
        if model not in groups[category]:
            raise GateError(f"{model!r} is not a configured {category} candidate")
    if _selection_pair(campaign, matrix) != requested:
        raise GateError("requested pair does not match the runner/matrix frozen pair")

    if not evidence_paths:
        raise GateError("at least one selection-evidence file is required")
    evidence_refs: list[dict[str, str]] = []
    attempts: list[dict[str, Any]] = []
    for path in evidence_paths:
        reference, file_attempts = validate_evidence(path, repo_root)
        evidence_refs.append(reference)
        attempts.extend(file_attempts)
    if len({item["path"] for item in evidence_refs}) != len(evidence_refs):
        raise GateError("selection-evidence paths must be unique")
    attempt_ids = [attempt["attempt_id"] for attempt in attempts]
    if len(set(attempt_ids)) != len(attempt_ids):
        raise GateError("attempt_id values must be unique across all evidence")

    category_for_model = {
        model: category for category, names in groups.items() for model in names
    }
    expected_cells = {
        (model, dataset)
        for names in groups.values()
        for model in names
        for dataset in datasets
    }
    observed_cells: set[tuple[str, str]] = set()
    for attempt in attempts:
        model = attempt["model"]
        cell = (model, attempt["dataset"])
        if cell not in expected_cells:
            raise GateError(f"unexpected candidate cell in evidence: {cell}")
        if attempt["category"] != category_for_model[model]:
            raise GateError(f"wrong category for candidate {model}")
        if attempt["attempted"]:
            observed_cells.add(cell)
    missing = sorted(expected_cells - observed_cells)
    if missing:
        formatted = ", ".join(f"{model}/{dataset}" for model, dataset in missing)
        raise GateError(f"not all candidate cells were attempted: {formatted}")

    selected_attempts: list[str] = []
    for model in requested.values():
        for dataset in datasets:
            qualifying = [
                attempt
                for attempt in attempts
                if attempt["model"] == model
                and attempt["dataset"] == dataset
                and attempt["qualifies"]
            ]
            if len(qualifying) != 1:
                raise GateError(
                    f"selected cell {model}/{dataset} must have exactly one "
                    f"qualifying attempt; found {len(qualifying)}"
                )
            selected_attempts.append(qualifying[0]["attempt_id"])

    try:
        rationale_text = rationale_path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise GateError(f"cannot read rationale {rationale_path}: {error}") from error
    if len(rationale_text) < 20:
        raise GateError("selection rationale must contain at least 20 characters")

    audit_attempts = []
    for attempt in sorted(
        attempts,
        key=lambda item: (item["model"], item["dataset"], item["attempt_id"]),
    ):
        audit_attempts.append(
            {
                key: attempt[key]
                for key in (
                    "attempt_id",
                    "model",
                    "category",
                    "dataset",
                    "seed",
                    "attempted",
                    "process_exit_code",
                    "status",
                    "best_validation_loss",
                    "checkpoint_reload",
                    "run_metadata",
                    "failure_reason",
                    "source_evidence",
                    "source_launch_record",
                    "qualifies",
                )
            }
        )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "asoc-candidate-selection",
        "status": "frozen",
        "frozen_at_utc": frozen_at_utc or datetime.now(timezone.utc).isoformat(),
        "policy": {
            "selection_split": "not-applicable-model-identities-fixed-a-priori",
            "selection_metric": (
                "feasibility-only: finite best_validation_loss and strict "
                "checkpoint reload"
            ),
            "metric_direction": "not-applicable",
            "test_results_permitted": False,
            "expected_candidate_cells": len(expected_cells),
            "required_datasets": datasets,
        },
        "selection": requested,
        "rationale": {
            "text": rationale_text,
            "source": file_reference(rationale_path, repo_root),
        },
        "source_configs": {
            "campaign": file_reference(campaign_path, repo_root),
            "matrix": file_reference(matrix_path, repo_root),
        },
        "evidence_files": sorted(evidence_refs, key=lambda item: item["path"]),
        "audit": {
            "expected_candidate_cells": len(expected_cells),
            "attempted_candidate_cells": len(observed_cells),
            "attempts_retained": len(attempts),
            "selected_qualifying_attempt_ids": sorted(selected_attempts),
            "attempts": audit_attempts,
        },
    }
    return {
        **payload,
        "integrity": {
            "canonicalization": "UTF-8 JSON, sorted keys, compact separators",
            "payload_sha256": canonical_sha256(payload),
        },
    }


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def freeze_record(output: Path, value: dict[str, Any]) -> None:
    if output.exists():
        existing = read_json(output)
        if existing.get("status") == "frozen":
            raise GateError(f"refusing to overwrite frozen selection record: {output}")
    write_json_atomic(output, value)


def verify_record(record_path: Path, repo_root: Path) -> dict[str, Any]:
    record = read_json(record_path)
    if record.get("status") != "frozen":
        raise GateError("selection record is not frozen")
    integrity = record.get("integrity")
    if not isinstance(integrity, dict):
        raise GateError("selection record integrity block is missing")
    payload = {key: value for key, value in record.items() if key != "integrity"}
    if integrity.get("payload_sha256") != canonical_sha256(payload):
        raise GateError("selection record payload hash does not match")

    configs = record.get("source_configs", {})
    campaign_ref = configs.get("campaign", {})
    matrix_ref = configs.get("matrix", {})
    evidence_refs = record.get("evidence_files")
    rationale_ref = record.get("rationale", {}).get("source", {})
    for reference, location in (
        (campaign_ref, "source_configs.campaign"),
        (matrix_ref, "source_configs.matrix"),
        (rationale_ref, "rationale.source"),
    ):
        _validate_reference(reference, location)
        path = resolve_portable(reference["path"], repo_root)
        if sha256_file(path) != reference["sha256"]:
            raise GateError(f"referenced file changed: {reference['path']}")
    if not isinstance(evidence_refs, list) or not evidence_refs:
        raise GateError("selection record has no evidence files")
    evidence_paths = []
    for index, reference in enumerate(evidence_refs):
        _validate_reference(reference, f"evidence_files[{index}]")
        path = resolve_portable(reference["path"], repo_root)
        if sha256_file(path) != reference["sha256"]:
            raise GateError(f"referenced evidence changed: {reference['path']}")
        evidence_paths.append(path)

    rebuilt = build_frozen_record(
        repo_root=repo_root,
        campaign_path=resolve_portable(campaign_ref["path"], repo_root),
        matrix_path=resolve_portable(matrix_ref["path"], repo_root),
        evidence_paths=evidence_paths,
        graph_or_patch=record.get("selection", {}).get("graph_or_patch"),
        continuous_time=record.get("selection", {}).get("continuous_time"),
        rationale_path=resolve_portable(rationale_ref["path"], repo_root),
        frozen_at_utc=record.get("frozen_at_utc"),
    )
    if rebuilt != record:
        raise GateError("selection record does not reproduce from frozen evidence")
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze", help="freeze a validated selection")
    freeze.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    freeze.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    freeze.add_argument("--evidence", type=Path, action="append", required=True)
    freeze.add_argument("--graph-or-patch", required=True)
    freeze.add_argument("--continuous-time", required=True)
    freeze.add_argument("--rationale-file", type=Path, required=True)
    freeze.add_argument("--output", type=Path, default=DEFAULT_RECORD)

    verify = subparsers.add_parser("verify", help="verify a frozen selection")
    verify.add_argument("--record", type=Path, default=DEFAULT_RECORD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    if args.command == "freeze":
        record = build_frozen_record(
            repo_root=repo_root,
            campaign_path=args.campaign.resolve(),
            matrix_path=args.matrix.resolve(),
            evidence_paths=[path.resolve() for path in args.evidence],
            graph_or_patch=args.graph_or_patch,
            continuous_time=args.continuous_time,
            rationale_path=args.rationale_file.resolve(),
        )
        freeze_record(args.output.resolve(), record)
        print(f"Frozen selection record: {portable_path(args.output.resolve(), repo_root)}")
    else:
        record = verify_record(args.record.resolve(), repo_root)
        pair = record["selection"]
        print(
            "Verified frozen selection: "
            f"{pair['graph_or_patch']} + {pair['continuous_time']}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error

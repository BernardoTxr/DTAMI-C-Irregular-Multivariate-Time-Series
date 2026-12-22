#!/usr/bin/env python3
"""Validate and aggregate frozen PyOmniTS runs without hiding failures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml

try:
    from asoc.environment_gate import (
        EnvironmentGateError,
        require_uniform_final_environments,
        validate_final_environment,
    )
    from asoc.reliability_gate import verify_trigger as verify_reliability_trigger
    from asoc.selection_gate import (
        GateError,
        resolve_portable,
        verify_record as verify_selection_record,
    )
    from asoc.source_transition import (
        SourceTransitionError,
        apply_transition_to_rows,
        verify_transition_record,
    )
except ModuleNotFoundError:  # direct execution: python asoc/aggregate_results.py
    from environment_gate import (  # type: ignore[no-redef]
        EnvironmentGateError,
        require_uniform_final_environments,
        validate_final_environment,
    )
    from reliability_gate import (  # type: ignore[no-redef]
        verify_trigger as verify_reliability_trigger,
    )
    from selection_gate import (  # type: ignore[no-redef]
        GateError,
        resolve_portable,
        verify_record as verify_selection_record,
    )
    from source_transition import (  # type: ignore[no-redef]
        SourceTransitionError,
        apply_transition_to_rows,
        verify_transition_record,
    )


BASE_SEED = 2024
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = Path(__file__).with_name("experiment_matrix.json")
DEFAULT_SELECTION_RECORD = Path(__file__).with_name("selection_record.json")
PUBLICATION_CAMPAIGN = "final"

T_CRITICAL_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}

RUN_FIELDS = [
    "dataset",
    "model",
    "model_id",
    "campaign",
    "original_campaign",
    "source_transition_cohort",
    "iteration",
    "seed",
    "seed_source",
    "metadata_seed",
    "run_kind",
    "campaign_id",
    "run_status",
    "status",
    "integrity_status",
    "integrity_issues",
    "MSE",
    "MAE",
    "beta",
    "stopping_epoch",
    "total_parameters",
    "trainable_parameters",
    "training_ms_per_iteration",
    "inference_ms_per_sample",
    "inference_samples",
    "inference_recovered_from_cache",
    "warmup_batches",
    "timing_protocol",
    "training_peak_allocated_memory",
    "inference_peak_allocated_memory",
    "peak_allocated_memory",
    "peak_allocated_memory_unit",
    "basis_orthogonality_error",
    "normalized_composition_defect",
    "context_length",
    "prediction_length",
    "batch_size",
    "missing_rate",
    "train_epochs",
    "patience",
    "is_training",
    "source_tree_sha256",
    "source_revision",
    "source_working_tree_dirty",
    "source_diff_sha256",
    "campaign_config_sha256",
    "selection_record_path",
    "selection_record_sha256",
    "selection_record_payload_sha256",
    "dependency_lock_sha256",
    "dataset_manifest_sha256",
    "dataset_manifest_path",
    "dataset_raw_tree_sha256",
    "dataset_processed_tree_sha256",
    "dataset_loader_sha256",
    "split_sha256",
    "reliability_trigger_required",
    "reliability_trigger_record_path",
    "reliability_trigger_record_sha256",
    "reliability_trigger_predeclaration_sha256",
    "reliability_trigger_outcome",
    "reliability_trigger_verified",
    "launch_record_id",
    "launch_record_path",
    "metadata_config_sha256",
    "checkpoint_reload_required",
    "checkpoint_reload_status",
    "checkpoint_reload_succeeded",
    "checkpoint_reload_strict",
    "checkpoint_reload_source",
    "checkpoint_reload_format",
    "checkpoint_reload_missing_keys",
    "checkpoint_reload_unexpected_keys",
    "metric_file_count",
    "config_sha256",
    "checkpoint_sha256",
    "metric_sha256",
    "hardware",
    "software",
    "environment_sha256",
    "environment_gate_error",
    "config_path",
    "checkpoint_path",
    "metric_path",
    "metadata_path",
]
INTERNAL_RUN_FIELDS = frozenset({"_raw_runtime_metadata"})

SUMMARY_METRICS = (
    "MSE",
    "MAE",
    "training_ms_per_iteration",
    "inference_ms_per_sample",
    "training_peak_allocated_memory",
    "inference_peak_allocated_memory",
    "peak_allocated_memory",
    "basis_orthogonality_error",
    "normalized_composition_defect",
)

NUMERIC_METRIC_FIELDS = (
    *SUMMARY_METRICS,
    "stopping_epoch",
    "total_parameters",
    "trainable_parameters",
    "inference_samples",
    "warmup_batches",
)

SUMMARY_FIELDS = [
    "dataset",
    "model",
    "model_id",
    "model_ids",
    "campaign",
    "beta",
    "seeds",
    "runs",
    *[
        f"{metric}_{suffix}"
        for metric in SUMMARY_METRICS
        for suffix in ("runs", "mean", "std", "ci95")
    ],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("storage/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("asoc/results"))
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument(
        "--selection-record", type=Path, default=DEFAULT_SELECTION_RECORD
    )
    parser.add_argument(
        "--source-transition-record",
        type=Path,
        help="Completed source-cohort transition record for a partial rerun.",
    )
    parser.add_argument(
        "--include-preflight",
        action="store_true",
        help="Include valid preflight rows in descriptive summaries only.",
    )
    parser.add_argument(
        "--include-reliability",
        action="store_true",
        help="Include valid reliability-sweep rows in descriptive summaries.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return nonzero unless the frozen final matrix is publication-ready.",
    )
    return parser.parse_args()


def read_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def read_json_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_files(run_dir: Path) -> list[Path]:
    candidates: set[Path] = set()
    for pattern in ("pytorch_model*.bin", "*.safetensors"):
        candidates.update(path for path in run_dir.glob(pattern) if path.is_file())
    return sorted(candidates)


def sha256_file_set(paths: Iterable[Path], *, relative_to: Path) -> str:
    paths = list(paths)
    if not paths:
        return ""
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative_path = path.relative_to(relative_to).as_posix()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def compact_json(value: Any) -> str:
    if value in (None, "", {}):
        return ""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def artifact_path(path: Path, *, relative_to: Path) -> str:
    return path.relative_to(relative_to).as_posix()


def portable_input_path(path: Path) -> str:
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.name


def nested_value(mapping: dict[str, Any], *paths: tuple[str, ...]) -> Any:
    """Return the first non-null value found at one of ``paths``."""
    for path in paths:
        value: Any = mapping
        for part in path:
            if not isinstance(value, dict) or part not in value:
                break
            value = value[part]
        else:
            if value is not None and value != "":
                return value
    return None


def as_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes"}:
            return True
        if normalized in {"0", "false", "no"}:
            return False
    return bool(value)


def finite_scalar(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def campaign_from_model_id(model_id: str) -> str:
    lowered = model_id.lower()
    for campaign in ("preflight", "reliability", "final"):
        if f"_{campaign}_" in lowered or lowered.endswith(f"_{campaign}"):
            return campaign
    return "unclassified"


def resolve_campaign(
    config: dict[str, Any], metadata: dict[str, Any], model_id: str
) -> str:
    """Prefer an explicit campaign/run-kind, then inspect the model ID."""
    explicit = nested_value(
        config,
        ("campaign",),
        ("run_kind",),
        ("asoc_run_kind",),
    ) or nested_value(
        metadata,
        ("campaign",),
        ("run_kind",),
        ("provenance", "campaign"),
        ("provenance", "run_kind"),
    )
    if explicit is not None:
        normalized = str(explicit).lower()
        for campaign in ("preflight", "reliability", "final"):
            if campaign in normalized:
                return campaign
    return campaign_from_model_id(model_id)


def metric_files(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("eval_*/metric.json"))


def latest_metric(run_dir: Path) -> Path | None:
    """Backward-compatible helper; strict discovery rejects multiple files."""
    candidates = metric_files(run_dir)
    return candidates[-1] if candidates else None


def resolve_seed(
    config: dict[str, Any], metadata: dict[str, Any], iteration: int | None
) -> tuple[int | None, str]:
    candidates = (
        (nested_value(config, ("seed",), ("random_seed",)), "config"),
        (nested_value(metadata, ("seed",), ("provenance", "seed")), "metadata"),
    )
    for value, source in candidates:
        if value is None:
            continue
        if isinstance(value, bool):
            return None, f"invalid_{source}"
        if isinstance(value, int):
            return value, source
        if isinstance(value, str):
            try:
                return int(value), source
            except ValueError:
                pass
        return None, f"invalid_{source}"
    if iteration is not None and iteration >= 0:
        return BASE_SEED + iteration, "inferred_from_iteration"
    return None, "missing"


def provenance_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_tree_sha256": nested_value(
            metadata,
            ("source_tree_sha256",),
            ("source", "tree_sha256"),
            ("provenance", "source_tree_sha256"),
        ) or "",
        "source_revision": nested_value(
            metadata,
            ("source_revision",),
            ("source", "revision"),
            ("provenance", "source_revision"),
            ("provenance", "git", "revision"),
            ("git", "revision"),
        ) or "",
        "source_working_tree_dirty": nested_value(
            metadata,
            ("source_working_tree_dirty",),
            ("source", "working_tree_dirty"),
            ("provenance", "source_working_tree_dirty"),
            ("provenance", "git", "working_tree_dirty"),
            ("git", "working_tree_dirty"),
        ),
        "source_diff_sha256": nested_value(
            metadata,
            ("source_diff_sha256",),
            ("source", "diff_sha256"),
            ("provenance", "source_diff_sha256"),
            ("provenance", "git", "diff_sha256"),
        ) or "",
        "campaign_config_sha256": nested_value(
            metadata,
            ("campaign_config_sha256",),
            ("campaign", "config_sha256"),
            ("provenance", "campaign_config_sha256"),
        ) or "",
        "selection_record_path": nested_value(
            metadata,
            ("selection_record_path",),
            ("provenance", "selection_record_path"),
        ) or "",
        "selection_record_sha256": nested_value(
            metadata,
            ("selection_record_sha256",),
            ("provenance", "selection_record_sha256"),
        ) or "",
        "selection_record_payload_sha256": nested_value(
            metadata,
            ("selection_record_payload_sha256",),
            ("provenance", "selection_record_payload_sha256"),
        ) or "",
        "dependency_lock_sha256": nested_value(
            metadata,
            ("dependency_lock_sha256",),
            ("environment", "lock_sha256"),
            ("provenance", "dependency_lock_sha256"),
        ) or "",
        "dataset_manifest_sha256": nested_value(
            metadata,
            ("dataset_manifest_sha256",),
            ("dataset", "manifest_sha256"),
            ("provenance", "dataset_manifest_sha256"),
        ) or "",
        "dataset_manifest_path": nested_value(
            metadata,
            ("dataset_manifest_path",),
            ("dataset", "manifest_path"),
            ("provenance", "dataset_manifest_path"),
        ) or "",
        "dataset_raw_tree_sha256": nested_value(
            metadata,
            ("dataset_raw_tree_sha256",),
            ("dataset", "raw_tree_sha256"),
            ("provenance", "dataset_raw_tree_sha256"),
        ) or "",
        "dataset_processed_tree_sha256": nested_value(
            metadata,
            ("dataset_processed_tree_sha256",),
            ("dataset", "processed_tree_sha256"),
            ("provenance", "dataset_processed_tree_sha256"),
        ) or "",
        "dataset_loader_sha256": nested_value(
            metadata,
            ("dataset_loader_sha256",),
            ("dataset", "loader_sha256"),
            ("provenance", "dataset_loader_sha256"),
        ) or "",
        "split_sha256": nested_value(
            metadata,
            ("split_sha256",),
            ("dataset", "split_sha256"),
            ("provenance", "split_sha256"),
        ) or "",
        "reliability_trigger_required": nested_value(
            metadata,
            ("reliability_trigger_required",),
            ("provenance", "reliability_trigger_required"),
        ),
        "reliability_trigger_record_path": nested_value(
            metadata,
            ("reliability_trigger_record_path",),
            ("provenance", "reliability_trigger_record_path"),
        ) or "",
        "reliability_trigger_record_sha256": nested_value(
            metadata,
            ("reliability_trigger_record_sha256",),
            ("provenance", "reliability_trigger_record_sha256"),
        ) or "",
        "reliability_trigger_predeclaration_sha256": nested_value(
            metadata,
            ("reliability_trigger_predeclaration_sha256",),
            ("provenance", "reliability_trigger_predeclaration_sha256"),
        ) or "",
        "reliability_trigger_outcome": nested_value(
            metadata,
            ("reliability_trigger_outcome",),
            ("provenance", "reliability_trigger_outcome"),
        ) or "",
        "reliability_trigger_verified": nested_value(
            metadata,
            ("reliability_trigger_verified",),
            ("provenance", "reliability_trigger_verified"),
        ),
        "launch_record_id": nested_value(
            metadata,
            ("campaign_id",),
            ("launch_record_id",),
            ("campaign", "launch_record_id"),
            ("provenance", "launch_record_id"),
        ) or "",
        "launch_record_path": nested_value(
            metadata,
            ("launch_record",),
            ("launch_record_path",),
            ("provenance", "launch_record"),
        ) or "",
        "metadata_config_sha256": nested_value(
            metadata,
            ("config_sha256",),
            ("provenance", "config_sha256"),
        ) or "",
    }


def checkpoint_reload_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    reload_info = metadata.get("checkpoint_reload")
    if not isinstance(reload_info, dict):
        reload_info = {}
    return {
        "checkpoint_reload_required": reload_info.get("required", ""),
        "checkpoint_reload_status": reload_info.get("status", ""),
        "checkpoint_reload_succeeded": reload_info.get("succeeded", ""),
        "checkpoint_reload_strict": reload_info.get("strict", ""),
        "checkpoint_reload_source": reload_info.get("source", "") or "",
        "checkpoint_reload_format": reload_info.get("format", "") or "",
        "checkpoint_reload_missing_keys": reload_info.get("missing_keys", []),
        "checkpoint_reload_unexpected_keys": reload_info.get("unexpected_keys", []),
    }


def add_integrity_issue(row: dict[str, Any], code: str) -> None:
    issues = row.setdefault("integrity_issues", [])
    if code not in issues:
        issues.append(code)
    row["integrity_status"] = "invalid"


def duplicate_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    base = (row["dataset"], row["model"], row["campaign"], row["seed"])
    return base if row["campaign"] == PUBLICATION_CAMPAIGN else (*base, row["model_id"])


def mark_duplicate_runs(rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[duplicate_identity(row)].append(row)
    for group in grouped.values():
        if len(group) > 1:
            for row in group:
                add_integrity_issue(row, "duplicate_run_identity")


def discover_runs(
    runs_root: Path, *, mark_duplicates: bool = True
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not runs_root.exists():
        return rows

    for config_path in sorted(runs_root.rglob("configs.yaml")):
        config = read_mapping(config_path)
        run_dir = config_path.parent
        metadata_path = run_dir / "run_metadata.json"
        metadata: dict[str, Any] = {}
        metadata_error = False
        if metadata_path.exists():
            try:
                metadata = read_json_mapping(metadata_path)
            except (OSError, ValueError, json.JSONDecodeError):
                metadata_error = True

        checkpoints = checkpoint_files(run_dir)
        metrics_paths = metric_files(run_dir)
        metric: dict[str, Any] = {}
        if not metrics_paths:
            status = "missing_metric"
        elif len(metrics_paths) > 1:
            status = "multiple_metric_files"
        else:
            try:
                metric = read_json_mapping(metrics_paths[0])
            except (OSError, ValueError, json.JSONDecodeError):
                status = "invalid_metric_json"
            else:
                if not all(key in metric for key in ("MSE", "MAE")):
                    status = "invalid_metric_missing_keys"
                elif any(finite_scalar(metric[key]) is None for key in ("MSE", "MAE")):
                    status = "invalid_metric_nonfinite"
                else:
                    status = "ok"

        model_name = str(config.get("model_name", "unknown"))
        is_training = as_bool(config.get("is_training"), default=model_name != "LastObservation")
        if status == "ok" and is_training and not checkpoints:
            status = "missing_checkpoint"

        metadata_status = str(metadata.get("run_status", ""))
        if metadata_status.startswith("failed"):
            run_status = metadata_status
        elif status == "ok":
            run_status = (
                metadata_status
                if metadata_status in {"training", "trained", "evaluating"}
                else "complete"
            )
        elif metadata_status in {"training", "trained", "evaluating"}:
            run_status = metadata_status
        else:
            run_status = status

        raw_iteration = config.get("itr_i")
        try:
            iteration = int(raw_iteration) if raw_iteration is not None else None
        except (TypeError, ValueError):
            iteration = None
        seed, seed_source = resolve_seed(config, metadata, iteration)
        model_id = str(config.get("model_id", "unknown"))
        campaign = resolve_campaign(config, metadata, model_id)
        config_digest = sha256_file(config_path)
        metadata_seed = nested_value(
            metadata, ("seed",), ("provenance", "seed")
        )
        row: dict[str, Any] = {
            "dataset": config.get("dataset_name", "unknown"),
            "model": model_name,
            "model_id": model_id,
            "campaign": campaign,
            "iteration": iteration if iteration is not None and iteration >= 0 else "",
            "seed": seed if seed is not None else "",
            "seed_source": seed_source,
            "metadata_seed": metadata_seed if metadata_seed is not None else "",
            "run_kind": metadata.get("run_kind", ""),
            "campaign_id": metadata.get("campaign_id", ""),
            "run_status": run_status,
            "status": "invalid_metadata_json" if metadata_error else status,
            "integrity_status": "ok",
            "integrity_issues": [],
            "MSE": metric.get("MSE", "") if status == "ok" else "",
            "MAE": metric.get("MAE", "") if status == "ok" else "",
            "beta": config.get("dtami_c_beta", ""),
            "stopping_epoch": metadata.get("stopping_epoch", ""),
            "total_parameters": metadata.get("total_parameters", ""),
            "trainable_parameters": metadata.get("trainable_parameters", ""),
            "training_ms_per_iteration": metadata.get("training_ms_per_iteration", ""),
            "inference_ms_per_sample": metadata.get("inference_ms_per_sample", ""),
            "inference_samples": metadata.get("inference_samples", ""),
            "inference_recovered_from_cache": metadata.get(
                "inference_recovered_from_cache", ""
            ),
            "warmup_batches": metadata.get("warmup_batches", ""),
            "timing_protocol": metadata.get("timing_protocol", ""),
            "training_peak_allocated_memory": metadata.get(
                "training_peak_allocated_memory", ""
            ),
            "inference_peak_allocated_memory": metadata.get(
                "inference_peak_allocated_memory", ""
            ),
            "peak_allocated_memory": metadata.get("peak_allocated_memory", ""),
            "peak_allocated_memory_unit": metadata.get("peak_allocated_memory_unit", ""),
            "basis_orthogonality_error": metadata.get("basis_orthogonality_error", ""),
            "normalized_composition_defect": metadata.get("normalized_composition_defect", ""),
            "context_length": config.get("seq_len", ""),
            "prediction_length": config.get("pred_len", ""),
            "batch_size": config.get("batch_size", ""),
            "missing_rate": config.get("missing_rate", ""),
            "train_epochs": config.get("train_epochs", ""),
            "patience": config.get("patience", ""),
            "is_training": is_training,
            "metric_file_count": len(metrics_paths),
            "config_sha256": config_digest,
            "checkpoint_sha256": sha256_file_set(checkpoints, relative_to=run_dir),
            "metric_sha256": sha256_file_set(metrics_paths, relative_to=run_dir),
            "hardware": compact_json(metadata.get("hardware")),
            "software": compact_json(metadata.get("software")),
            "environment_sha256": "",
            "environment_gate_error": "",
            "config_path": artifact_path(config_path, relative_to=runs_root),
            "checkpoint_path": ";".join(
                artifact_path(path, relative_to=runs_root) for path in checkpoints
            ),
            "metric_path": ";".join(
                artifact_path(path, relative_to=runs_root) for path in metrics_paths
            ),
            "metadata_path": (
                artifact_path(metadata_path, relative_to=runs_root)
                if metadata_path.exists()
                else ""
            ),
            **provenance_fields(metadata),
            **checkpoint_reload_fields(metadata),
        }

        if campaign == PUBLICATION_CAMPAIGN:
            row["_raw_runtime_metadata"] = metadata
            try:
                validated_environment = validate_final_environment(
                    metadata, repo_root=REPO_ROOT
                )
            except EnvironmentGateError as error:
                row["environment_gate_error"] = str(error)
                add_integrity_issue(row, "invalid_final_environment")
            else:
                payload = json.dumps(
                    validated_environment,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
                row["environment_sha256"] = hashlib.sha256(payload).hexdigest()

        if metadata_error:
            add_integrity_issue(row, "invalid_metadata_json")
        if seed is None:
            add_integrity_issue(row, "missing_seed")
        if metadata_seed is not None:
            try:
                recorded_seed = int(metadata_seed)
            except (TypeError, ValueError):
                add_integrity_issue(row, "invalid_metadata_seed")
            else:
                if seed is not None and recorded_seed != seed:
                    add_integrity_issue(row, "metadata_seed_mismatch")
        if (
            row["metadata_config_sha256"]
            and row["metadata_config_sha256"] != config_digest
        ):
            add_integrity_issue(row, "metadata_config_sha256_mismatch")
        if row["source_working_tree_dirty"] is None:
            row["source_working_tree_dirty"] = ""
        elif isinstance(row["source_working_tree_dirty"], str):
            normalized_dirty = row["source_working_tree_dirty"].strip().lower()
            if normalized_dirty in {"true", "false"}:
                row["source_working_tree_dirty"] = normalized_dirty == "true"
        for metric_name in NUMERIC_METRIC_FIELDS:
            value = row.get(metric_name)
            if value not in (None, "") and finite_scalar(value) is None:
                add_integrity_issue(row, f"nonfinite_metric:{metric_name}")
                row[metric_name] = ""
        if row["checkpoint_reload_required"] is True:
            if row["checkpoint_reload_succeeded"] is not True:
                add_integrity_issue(row, "checkpoint_reload_not_succeeded")
            if row["checkpoint_reload_strict"] is not True:
                add_integrity_issue(row, "checkpoint_reload_not_strict")
            if row["checkpoint_reload_missing_keys"]:
                add_integrity_issue(row, "checkpoint_reload_missing_keys")
            if row["checkpoint_reload_unexpected_keys"]:
                add_integrity_issue(row, "checkpoint_reload_unexpected_keys")
        rows.append(row)

    if mark_duplicates:
        mark_duplicate_runs(rows)
    return rows


def verify_reliability_trigger_rows(
    rows: list[dict[str, Any]], *, repo_root: Path = REPO_ROOT
) -> None:
    """Freshly verify optional reliability provenance; never trust its claim."""
    for row in rows:
        if row.get("campaign") != "reliability":
            continue
        dataset = row.get("dataset")
        claimed_verified = row.get("reliability_trigger_verified")
        row["reliability_trigger_verified"] = False
        if dataset == "USHCN":
            forbidden = (
                row.get("reliability_trigger_required") is not False
                or bool(row.get("reliability_trigger_record_path"))
                or bool(row.get("reliability_trigger_record_sha256"))
                or bool(row.get("reliability_trigger_predeclaration_sha256"))
                or bool(row.get("reliability_trigger_outcome"))
                or claimed_verified is not False
            )
            if forbidden:
                add_integrity_issue(row, "unexpected_USHCN_reliability_trigger")
            continue
        if dataset != "HumanActivity":
            continue
        if row.get("reliability_trigger_required") is not True:
            add_integrity_issue(row, "missing_HumanActivity_reliability_trigger")
            continue
        if claimed_verified is not True:
            add_integrity_issue(row, "trigger_not_verified_by_runner")
            continue
        try:
            record_path = resolve_portable(
                row.get("reliability_trigger_record_path"), repo_root
            )
            if sha256_file(record_path) != row.get(
                "reliability_trigger_record_sha256"
            ):
                raise GateError("trigger record hash does not match run metadata")
            record = verify_reliability_trigger(
                record_path, repo_root, required_outcome="run"
            )
            if row.get("reliability_trigger_predeclaration_sha256") != record.get(
                "integrity", {}
            ).get("predeclaration_sha256"):
                raise GateError("trigger predeclaration hash does not match")
            if row.get("reliability_trigger_outcome") != "run":
                raise GateError("trigger outcome is not 'run'")
        except (GateError, OSError, TypeError, ValueError):
            add_integrity_issue(row, "invalid_HumanActivity_reliability_trigger")
            continue
        row["reliability_trigger_verified"] = True


def estimate(values: list[float]) -> dict[str, float | int | None]:
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Cannot estimate non-finite values")
    n = len(values)
    if n == 0:
        return {"runs": 0, "mean": None, "std": None, "ci95": None}
    mean = statistics.fmean(values)
    if n == 1:
        return {"runs": 1, "mean": mean, "std": 0.0, "ci95": None}
    std = statistics.stdev(values)
    critical = T_CRITICAL_95.get(n - 1, 1.96)
    return {"runs": n, "mean": mean, "std": std, "ci95": critical * std / math.sqrt(n)}


def summarize(
    rows: list[dict[str, Any]],
    *,
    include_preflight: bool,
    include_reliability: bool = False,
) -> list[dict[str, Any]]:
    allowed_campaigns = {PUBLICATION_CAMPAIGN}
    if include_preflight:
        allowed_campaigns.add("preflight")
    if include_reliability:
        allowed_campaigns.add("reliability")
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["run_status"] != "complete" or row["status"] != "ok":
            continue
        if (
            row.get("integrity_status", "ok") != "ok"
            or row["campaign"] not in allowed_campaigns
        ):
            continue
        key = (
            str(row["dataset"]),
            str(row["model"]),
            str(row.get("beta", "")),
            str(row["campaign"]),
        )
        groups[key].append(row)

    summary: list[dict[str, Any]] = []
    for (dataset, model, _beta_key, campaign), group in sorted(groups.items()):
        model_ids = sorted({str(row["model_id"]) for row in group})
        seeds = sorted({int(row["seed"]) for row in group})
        result: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "model_id": model_ids[0] if len(model_ids) == 1 else "",
            "model_ids": model_ids,
            "campaign": campaign,
            "beta": group[0].get("beta", ""),
            "seeds": seeds,
            "runs": len(group),
        }
        for metric_name in SUMMARY_METRICS:
            values = [
                converted
                for row in group
                if (converted := finite_scalar(row.get(metric_name))) is not None
            ]
            metric_estimate = estimate(values)
            for field in ("runs", "mean", "std", "ci95"):
                result[f"{metric_name}_{field}"] = metric_estimate[field]
        summary.append(result)
    return summary


def issue(
    code: str,
    message: str,
    *,
    scope: str = "matrix",
    blocking: bool = True,
    row: dict[str, Any] | None = None,
    **details: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "scope": scope,
        "code": code,
        "blocking": blocking,
        "message": message,
    }
    if row is not None:
        payload.update(
            dataset=row.get("dataset"),
            model=row.get("model"),
            model_id=row.get("model_id"),
            campaign=row.get("campaign"),
            seed=row.get("seed"),
            config_path=row.get("config_path"),
        )
    payload.update(details)
    return payload


def verified_selection_attestation(
    record_path: Path,
    matrix_path: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify and bind the frozen selection to this exact matrix input."""
    record = verify_selection_record(record_path, repo_root)
    matrix_reference = record.get("source_configs", {}).get("matrix", {})
    referenced_matrix = resolve_portable(matrix_reference.get("path"), repo_root)
    if referenced_matrix.resolve() != matrix_path.resolve():
        raise GateError(
            "selection record was frozen against a different experiment matrix"
        )
    try:
        portable_record = record_path.resolve(strict=True).relative_to(
            repo_root.resolve(strict=True)
        ).as_posix()
    except (OSError, ValueError) as error:
        raise GateError("selection record must be inside the repository") from error
    return {
        "verified": True,
        "path": portable_record,
        "sha256": sha256_file(record_path),
        "payload_sha256": record.get("integrity", {}).get("payload_sha256"),
        "selection": record.get("selection", {}),
    }


def final_models(matrix: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    models = matrix.get("models", {})
    mandatory = list(models.get("mandatory", []))
    candidates = models.get("preflight_candidates", {})
    selection = models.get("final_selection")
    issues: list[dict[str, Any]] = []
    selected: list[str] = []
    if not isinstance(selection, dict) or selection.get("status") != "frozen":
        issues.append(
            issue(
                "final_selection_not_frozen",
                "The graph/patch and continuous-time final selection is not frozen.",
            )
        )
        return mandatory, issues
    for category in ("graph_or_patch", "continuous_time"):
        model_name = selection.get(category)
        if model_name not in candidates.get(category, []):
            issues.append(
                issue(
                    "invalid_final_selection",
                    f"final_selection.{category} is not a configured candidate.",
                    category=category,
                    selected=model_name,
                )
            )
        else:
            selected.append(model_name)
    return list(dict.fromkeys([*mandatory, *selected])), issues


def expected_final_runs(
    matrix: dict[str, Any]
) -> tuple[set[tuple[str, str, int]], list[str], list[dict[str, Any]]]:
    models, issues = final_models(matrix)
    seeds = matrix.get("seeds", [])
    deterministic = set(
        matrix.get("aggregation_policy", {}).get(
            "deterministic_models", ["LastObservation"]
        )
    )
    if not seeds:
        issues.append(issue("missing_seed_matrix", "The experiment matrix has no seeds."))
        return set(), models, issues
    expected: set[tuple[str, str, int]] = set()
    for dataset in matrix.get("datasets", {}):
        for model in models:
            model_seeds = [seeds[0]] if model in deterministic else seeds
            expected.update((dataset, model, int(seed)) for seed in model_seeds)
    return expected, models, issues


def row_value_missing(row: dict[str, Any], field: str) -> bool:
    return row.get(field) in (None, "", {}, [])


def required_metric_fields(
    policy: dict[str, Any], model: str, *, deterministic: bool
) -> list[str]:
    metric_policy = policy.get("required_metrics", {})
    fields = list(metric_policy.get("all_models", ["MSE", "MAE"]))
    if not deterministic:
        fields.extend(metric_policy.get("learned_models", []))
    fields.extend(metric_policy.get("by_model", {}).get(model, []))
    return list(dict.fromkeys(fields))


def build_reliability_gate(
    rows: list[dict[str, Any]], matrix: dict[str, Any]
) -> dict[str, Any]:
    """Reconcile the unconditional USHCN sweep and optional HA sweep."""
    policy = matrix.get("reliability_policy", {})
    required_policy = policy.get("required_sweep", {})
    required_dataset = required_policy.get("dataset", "USHCN")
    required_model = required_policy.get("model", "DTAMI_C")
    betas = required_policy.get(
        "betas", matrix.get("dtami_c", {}).get("beta_sweep", [])
    )
    seeds = required_policy.get("seeds", matrix.get("seeds", []))
    expected = {
        (float(beta), int(seed)) for beta in betas for seed in seeds
    }
    required_rows = [
        row
        for row in rows
        if row.get("campaign") == "reliability"
        and row.get("dataset") == required_dataset
        and row.get("model") == required_model
    ]
    indexed: dict[tuple[float, int], list[dict[str, Any]]] = defaultdict(list)
    malformed_required: list[str] = []
    for row in required_rows:
        beta = finite_scalar(row.get("beta"))
        try:
            seed = int(row.get("seed"))
        except (TypeError, ValueError):
            seed = None
        if beta is None or seed is None:
            malformed_required.append(str(row.get("config_path")))
            continue
        indexed[(beta, seed)].append(row)

    gate_issues: list[dict[str, Any]] = []
    missing = sorted(expected - set(indexed))
    duplicates = sorted(key for key, values in indexed.items() if len(values) != 1)
    unexpected = sorted(set(indexed) - expected)
    invalid_required = [
        row.get("config_path")
        for key in expected
        for row in indexed.get(key, [])
        if row.get("run_status") != "complete"
        or row.get("status") != "ok"
        or row.get("integrity_status") != "ok"
        or row.get("reliability_trigger_required") is not False
    ]
    if missing:
        gate_issues.append(
            issue(
                "missing_required_USHCN_reliability_runs",
                "The unconditional USHCN beta sweep is incomplete.",
                scope="reliability",
                missing=[{"beta": beta, "seed": seed} for beta, seed in missing],
            )
        )
    if duplicates:
        gate_issues.append(
            issue(
                "duplicate_USHCN_reliability_runs",
                "The USHCN beta sweep has duplicate beta/seed cells.",
                scope="reliability",
                duplicates=[
                    {"beta": beta, "seed": seed} for beta, seed in duplicates
                ],
            )
        )
    if unexpected or malformed_required:
        gate_issues.append(
            issue(
                "unexpected_USHCN_reliability_runs",
                "The USHCN beta sweep contains undeclared or malformed cells.",
                scope="reliability",
                unexpected=[
                    {"beta": beta, "seed": seed} for beta, seed in unexpected
                ],
                malformed=sorted(malformed_required),
            )
        )
    if invalid_required:
        gate_issues.append(
            issue(
                "invalid_USHCN_reliability_runs",
                "USHCN reliability cells must be complete, valid, and trigger-free.",
                scope="reliability",
                config_paths=sorted(str(path) for path in invalid_required),
            )
        )

    human_rows = [
        row
        for row in rows
        if row.get("campaign") == "reliability"
        and row.get("dataset") == "HumanActivity"
        and row.get("model") == "DTAMI_C"
    ]
    human_valid = all(
        row.get("run_status") == "complete"
        and row.get("status") == "ok"
        and row.get("integrity_status") == "ok"
        and row.get("reliability_trigger_required") is True
        and row.get("reliability_trigger_verified") is True
        and row.get("reliability_trigger_outcome") == "run"
        for row in human_rows
    )
    signature_fields = (
        "reliability_trigger_record_path",
        "reliability_trigger_record_sha256",
        "reliability_trigger_predeclaration_sha256",
        "reliability_trigger_outcome",
    )
    signatures = {
        field: sorted(
            {str(row.get(field)) for row in human_rows if row.get(field)}
        )
        for field in signature_fields
    }
    uniform_signature = all(len(values) == 1 for values in signatures.values())
    if human_rows and (not human_valid or not uniform_signature):
        gate_issues.append(
            issue(
                "invalid_HumanActivity_reliability_authorization",
                "HumanActivity reliability rows are not uniformly authorized by a freshly verified run trigger.",
                scope="reliability",
                config_paths=sorted(str(row.get("config_path")) for row in human_rows),
                trigger_signatures=signatures,
            )
        )

    return {
        "schema_version": 1,
        "ready": not gate_issues,
        "required_USHCN_sweep": {
            "policy": "unconditional",
            "dataset": required_dataset,
            "model": required_model,
            "betas": list(betas),
            "seeds": list(seeds),
            "trigger_required": False,
            "expected_run_count": len(expected),
            "observed_run_count": len(required_rows),
            "complete": not (
                missing
                or duplicates
                or unexpected
                or malformed_required
                or invalid_required
            ),
        },
        "HumanActivity_optional_sweep": {
            "policy": "optional-only-after-evaluated-run-trigger",
            "rows_present": bool(human_rows),
            "observed_run_count": len(human_rows),
            "all_freshly_verified": bool(human_rows) and human_valid and uniform_signature,
            "status": (
                "absent"
                if not human_rows
                else "verified"
                if human_valid and uniform_signature
                else "invalid"
            ),
            "record_path": signatures["reliability_trigger_record_path"][0]
            if uniform_signature and human_rows
            else None,
            "record_sha256": signatures["reliability_trigger_record_sha256"][0]
            if uniform_signature and human_rows
            else None,
            "predeclaration_sha256": signatures[
                "reliability_trigger_predeclaration_sha256"
            ][0]
            if uniform_signature and human_rows
            else None,
            "outcome": signatures["reliability_trigger_outcome"][0]
            if uniform_signature and human_rows
            else None,
        },
        "issues": gate_issues,
    }


def reconcile_final_matrix(
    rows: list[dict[str, Any]],
    matrix: dict[str, Any],
    *,
    selection_gate: dict[str, Any] | None = None,
    selection_error: str | None = None,
    require_selection_record: bool = False,
    require_reliability_gate: bool = False,
    source_transition_gate: dict[str, Any] | None = None,
    source_transition_error: str | None = None,
) -> dict[str, Any]:
    expected, models, issues = expected_final_runs(matrix)
    reliability_gate = build_reliability_gate(rows, matrix)
    if require_reliability_gate:
        issues.extend(reliability_gate["issues"])
    if source_transition_error:
        issues.append(
            issue(
                "source_transition_invalid",
                "The declared source-cohort transition did not verify.",
                error=source_transition_error,
            )
        )
    if require_selection_record:
        if selection_error or selection_gate is None:
            issues.append(
                issue(
                    "selection_record_invalid",
                    "A reproducible frozen selection record is required.",
                    error=selection_error or "selection record was not verified",
                )
            )
        else:
            matrix_selection = matrix.get("models", {}).get("final_selection", {})
            matrix_pair = {
                "graph_or_patch": matrix_selection.get("graph_or_patch"),
                "continuous_time": matrix_selection.get("continuous_time"),
            }
            if matrix_pair != selection_gate.get("selection"):
                issues.append(
                    issue(
                        "selection_pair_mismatch",
                        "The matrix pair differs from the verified selection record.",
                        matrix_selection=matrix_pair,
                        record_selection=selection_gate.get("selection"),
                    )
                )
    policy = matrix.get("aggregation_policy", {})
    publication_campaign = policy.get("publication_campaign", PUBLICATION_CAMPAIGN)
    required_provenance = policy.get("required_per_run_provenance", [])
    expected_metric_files = int(policy.get("expected_metric_files_per_run", 1))
    deterministic = set(policy.get("deterministic_models", ["LastObservation"]))
    final_rows = [row for row in rows if row["campaign"] == publication_campaign]
    final_policy = matrix.get("final_execution")
    cuda_required = (
        isinstance(final_policy, dict)
        and final_policy.get("require_cuda") is True
    )
    if not cuda_required:
        issues.append(
            issue(
                "final_cuda_policy_missing",
                "experiment_matrix.final_execution.require_cuda must be true.",
            )
        )

    final_environment_sha256: str | None = None
    for row in final_rows:
        if row.get("environment_gate_error") or not row.get(
            "environment_sha256"
        ):
            issues.append(
                issue(
                    "invalid_final_environment",
                    "Final runtime metadata did not pass the CUDA environment gate.",
                    row=row,
                    error=row.get("environment_gate_error")
                    or "environment signature is missing",
                )
            )
    try:
        final_environment_sha256 = require_uniform_final_environments(
            [row.get("_raw_runtime_metadata") for row in final_rows],
            repo_root=REPO_ROOT,
        )
    except EnvironmentGateError as error:
        issues.append(
            issue(
                "invalid_or_nonuniform_final_environment",
                "Final runtime environments must all validate and be uniform.",
                error=str(error),
            )
        )
    else:
        recorded_signatures = {
            row.get("environment_sha256") for row in final_rows
        }
        if recorded_signatures != {final_environment_sha256}:
            issues.append(
                issue(
                    "final_environment_signature_mismatch",
                    "Fresh environment validation disagrees with discovered signatures.",
                    signatures=sorted(str(value) for value in recorded_signatures),
                    validated_signature=final_environment_sha256,
                )
            )
    indexed: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in final_rows:
        try:
            seed = int(row["seed"])
        except (TypeError, ValueError):
            issues.append(issue("invalid_final_seed", "Final run has no valid seed.", row=row))
            continue
        indexed[(str(row["dataset"]), str(row["model"]), seed)].append(row)

    eligible = 0
    expected_rows: list[dict[str, Any]] = []
    for dataset, model, seed in sorted(expected):
        matching = indexed.get((dataset, model, seed), [])
        if not matching:
            issues.append(
                issue(
                    "missing_final_run",
                    "Expected final run is missing.",
                    dataset=dataset,
                    model=model,
                    seed=seed,
                )
            )
            continue
        if len(matching) > 1:
            issues.append(
                issue(
                    "duplicate_final_run",
                    "More than one final artifact has the same dataset/model/seed.",
                    dataset=dataset,
                    model=model,
                    seed=seed,
                    config_paths=[row["config_path"] for row in matching],
                )
            )
            continue
        row = matching[0]
        expected_rows.append(row)
        issue_count_before = len(issues)
        if row["run_status"] != "complete" or row["status"] != "ok":
            issues.append(
                issue(
                    "final_run_not_complete",
                    "Expected final run is not a valid completed artifact.",
                    row=row,
                    run_status=row["run_status"],
                    artifact_status=row["status"],
                )
            )
        if row.get("integrity_status") != "ok":
            issues.append(
                issue(
                    "final_run_integrity_failure",
                    "Expected final run has integrity violations.",
                    row=row,
                    integrity_issues=row.get("integrity_issues", []),
                )
            )
        if row["metric_file_count"] != expected_metric_files:
            issues.append(
                issue(
                    "invalid_metric_file_count",
                    "Final run has the wrong number of metric files.",
                    row=row,
                    expected=expected_metric_files,
                    actual=row["metric_file_count"],
                )
            )
        if row["seed_source"] not in {"config", "metadata"}:
            issues.append(
                issue(
                    "missing_explicit_seed",
                    "Final seed is inferred rather than recorded explicitly.",
                    row=row,
                )
            )
        for field in required_provenance:
            if field != "seed" and row_value_missing(row, field):
                issues.append(
                    issue(
                        "missing_run_provenance",
                        f"Required per-run provenance field {field!r} is missing.",
                        row=row,
                        field=field,
                    )
                )
        if selection_gate is not None:
            expected_selection_provenance = {
                "selection_record_path": selection_gate["path"],
                "selection_record_sha256": selection_gate["sha256"],
                "selection_record_payload_sha256": selection_gate[
                    "payload_sha256"
                ],
            }
            for field, expected_value in expected_selection_provenance.items():
                if row.get(field) != expected_value:
                    issues.append(
                        issue(
                            "selection_record_provenance_mismatch",
                            f"Final run does not match verified {field!r}.",
                            row=row,
                            field=field,
                            expected=expected_value,
                            actual=row.get(field),
                        )
                    )
        for field in policy.get("sha256_provenance_fields", []):
            value = row.get(field)
            if not row_value_missing(row, field) and not is_sha256(value):
                issues.append(
                    issue(
                        "invalid_provenance_sha256",
                        f"Provenance field {field!r} is not a SHA-256 digest.",
                        row=row,
                        field=field,
                    )
                )
        for field in policy.get("required_per_run_metadata", []):
            if row_value_missing(row, field):
                issues.append(
                    issue(
                        "missing_required_metadata",
                        f"Required per-run metadata field {field!r} is missing.",
                        row=row,
                        field=field,
                    )
                )
        if row.get("inference_recovered_from_cache") is True:
            issues.append(
                issue(
                    "inference_timing_recovered_from_cache",
                    "Final inference timing was not measured in this run.",
                    row=row,
                )
            )
        timing_minima = {
            "inference_samples": policy.get("minimum_inference_samples"),
            "warmup_batches": policy.get("minimum_warmup_batches"),
        }
        for field, minimum in timing_minima.items():
            value = finite_scalar(row.get(field))
            if minimum is not None and value is not None and value < minimum:
                issues.append(
                    issue(
                        "invalid_timing_metadata",
                        f"Timing field {field!r} is below the declared minimum.",
                        row=row,
                        field=field,
                        minimum=minimum,
                        actual=value,
                    )
                )
        for field in required_metric_fields(
            policy, model, deterministic=model in deterministic
        ):
            if row_value_missing(row, field):
                issues.append(
                    issue(
                        "missing_required_metric",
                        f"Required final metric {field!r} is missing.",
                        row=row,
                        field=field,
                    )
                )
            elif finite_scalar(row.get(field)) is None:
                issues.append(
                    issue(
                        "nonfinite_required_metric",
                        f"Required final metric {field!r} is not finite.",
                        row=row,
                        field=field,
                    )
                )
        expected_memory_unit = matrix.get("artifact_schema", {}).get(
            "peak_allocated_memory_unit"
        )
        if (
            not row_value_missing(row, "peak_allocated_memory")
            and expected_memory_unit
            and row.get("peak_allocated_memory_unit") != expected_memory_unit
        ):
            issues.append(
                issue(
                    "metric_unit_mismatch",
                    "Peak allocated memory uses the wrong or missing unit.",
                    row=row,
                    field="peak_allocated_memory_unit",
                    expected=expected_memory_unit,
                    actual=row.get("peak_allocated_memory_unit"),
                )
            )
        phase_peak_fields = ["inference_peak_allocated_memory"]
        if model not in deterministic:
            phase_peak_fields.append("training_peak_allocated_memory")
        phase_peaks = [finite_scalar(row.get(field)) for field in phase_peak_fields]
        combined_peak = finite_scalar(row.get("peak_allocated_memory"))
        if (
            combined_peak is not None
            and all(value is not None for value in phase_peaks)
            and combined_peak
            != max(value for value in phase_peaks if value is not None)
        ):
            issues.append(
                issue(
                    "inconsistent_peak_allocated_memory",
                    "Combined peak memory is not the maximum required phase peak.",
                    row=row,
                    phase_fields=phase_peak_fields,
                    combined=combined_peak,
                    phase_values=phase_peaks,
                )
            )
        source_snapshot_attested = (
            source_transition_gate is not None
            and row.get("source_transition_cohort")
            in {
                "retained-comparators",
                "latent-post-fix",
                "dtami-main",
            }
            and row.get("source_working_tree_dirty") in {"", None}
        )
        if (
            policy.get("require_clean_source", False)
            and row["source_working_tree_dirty"] is not False
            and not source_snapshot_attested
        ):
            issues.append(
                issue(
                    "source_not_recorded_clean",
                    "Final run must record a clean or transition-attested source.",
                    row=row,
                    source_working_tree_dirty=row["source_working_tree_dirty"],
                )
            )

        dataset_spec = matrix.get("datasets", {}).get(dataset, {})
        comparisons = {
            "context_length": dataset_spec.get("context_length"),
            "prediction_length": dataset_spec.get("prediction_length"),
            "batch_size": dataset_spec.get("batch_size"),
            "missing_rate": dataset_spec.get("missing_rate"),
        }
        for field, expected_value in comparisons.items():
            if expected_value is not None and row.get(field) != expected_value:
                issues.append(
                    issue(
                        "final_config_mismatch",
                        f"Final run does not match matrix field {field!r}.",
                        row=row,
                        field=field,
                        expected=expected_value,
                        actual=row.get(field),
                    )
                )
        if model == "DTAMI_C":
            expected_beta = matrix.get("dtami_c", {}).get("main_beta")
            if expected_beta is not None and row.get("beta") != expected_beta:
                issues.append(
                    issue(
                        "final_config_mismatch",
                        "DTAMI-C final beta does not match the matrix.",
                        row=row,
                        field="beta",
                        expected=expected_beta,
                        actual=row.get("beta"),
                    )
                )

        if model not in deterministic:
            if not row["checkpoint_sha256"]:
                issues.append(
                    issue(
                        "missing_final_checkpoint",
                        "Learned final run has no checkpoint artifact.",
                        row=row,
                    )
                )
            if policy.get("require_strict_checkpoint_reload", False) and (
                row["checkpoint_reload_required"] is not True
                or row["checkpoint_reload_status"] != "succeeded"
                or row["checkpoint_reload_succeeded"] is not True
                or row["checkpoint_reload_strict"] is not True
                or not row["checkpoint_reload_source"]
                or row["checkpoint_reload_format"]
                not in {"pytorch_model.bin", "sharded"}
                or row["checkpoint_reload_missing_keys"]
                or row["checkpoint_reload_unexpected_keys"]
            ):
                issues.append(
                    issue(
                        "missing_strict_checkpoint_reload_evidence",
                        "Learned final run lacks a successful strict reload record.",
                        row=row,
                    )
                )
        elif policy.get("require_checkpoint_reload_record", False) and (
            row["checkpoint_reload_required"] is not False
            or row["checkpoint_reload_status"] != "not_required"
            or row["checkpoint_reload_succeeded"] is not None
            or row["checkpoint_reload_strict"] is not None
            or row["checkpoint_reload_source"]
            or row["checkpoint_reload_format"]
            or row["checkpoint_reload_missing_keys"]
            or row["checkpoint_reload_unexpected_keys"]
        ):
            issues.append(
                issue(
                    "deterministic_checkpoint_policy_mismatch",
                    "Deterministic final run lacks an explicit no-checkpoint record.",
                    row=row,
                )
            )
        if len(issues) == issue_count_before:
            eligible += 1

    for key, matching in sorted(indexed.items()):
        if key not in expected:
            for row in matching:
                issues.append(
                    issue(
                        "unexpected_final_run",
                        "Final artifact is outside the frozen expected matrix.",
                        row=row,
                    )
                )

    for field in policy.get("uniform_provenance_fields", []):
        if source_transition_gate is not None and field in set(
            source_transition_gate["allowed_nonuniform_fields"]
        ):
            continue
        signatures = {row.get(field) for row in expected_rows if row.get(field)}
        if len(signatures) > 1:
            issues.append(
                issue(
                    "inconsistent_final_provenance",
                    f"Expected final runs contain multiple {field!r} values.",
                    field=field,
                    values=sorted(signatures),
                )
            )

    per_dataset_fields = policy.get(
        "uniform_per_dataset_provenance_fields", []
    )
    for dataset in sorted({str(row["dataset"]) for row in expected_rows}):
        dataset_rows = [
            row for row in expected_rows if str(row["dataset"]) == dataset
        ]
        for field in per_dataset_fields:
            signatures = {row.get(field) for row in dataset_rows if row.get(field)}
            if len(signatures) > 1:
                issues.append(
                    issue(
                        "inconsistent_dataset_provenance",
                        f"Final runs for {dataset!r} contain multiple {field!r} values.",
                        dataset=dataset,
                        field=field,
                        values=sorted(signatures),
                    )
                )

    if policy.get("require_uniform_hardware", False):
        signatures = {row["hardware"] for row in expected_rows if row["hardware"]}
        if len(signatures) > 1:
            issues.append(
                issue(
                    "inconsistent_final_hardware",
                    "Expected final runs contain multiple hardware signatures.",
                    signatures=sorted(signatures),
                )
            )
    if policy.get("require_uniform_software", False):
        signatures = {row["software"] for row in expected_rows if row["software"]}
        if len(signatures) > 1:
            issues.append(
                issue(
                    "inconsistent_final_software",
                    "Expected final runs contain multiple software signatures.",
                    signatures=sorted(signatures),
                )
            )

    return {
        "schema_version": 1,
        "publication_campaign": publication_campaign,
        "ready_for_publication": not any(item["blocking"] for item in issues),
        "expected_models": models,
        "expected_run_count": len(expected),
        "observed_final_run_count": len(final_rows),
        "eligible_expected_run_count": eligible,
        "selection_gate": selection_gate
        or {"verified": False, "error": selection_error},
        "source_transition_gate": source_transition_gate,
        "reliability_gate": reliability_gate,
        "final_environment_gate": {
            "cuda_required": cuda_required,
            "validated_run_count": len(final_rows),
            "uniform": final_environment_sha256 is not None,
            "environment_sha256": final_environment_sha256,
        },
        "issues": issues,
    }


def build_failure_inventory(
    rows: list[dict[str, Any]], reconciliation: dict[str, Any]
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    for row in rows:
        blocking = row["campaign"] == reconciliation["publication_campaign"]
        if row["status"] != "ok":
            failures.append(
                issue(
                    row["status"],
                    "Run artifact did not pass metric/checkpoint validation.",
                    scope="run",
                    blocking=blocking,
                    row=row,
                    run_status=row["run_status"],
                )
            )
        elif row["run_status"] != "complete":
            failures.append(
                issue(
                    "incomplete_run_status",
                    "Run metadata does not report completion.",
                    scope="run",
                    blocking=blocking,
                    row=row,
                    run_status=row["run_status"],
                )
            )
        for code in row.get("integrity_issues", []):
            failures.append(
                issue(
                    code,
                    "Run has an integrity violation.",
                    scope="run",
                    blocking=blocking,
                    row=row,
                )
            )
    failures.extend(reconciliation["issues"])
    counts = Counter(item["code"] for item in failures)
    return {
        "schema_version": 1,
        "ready_for_publication": reconciliation["ready_for_publication"],
        "blocking_count": sum(item["blocking"] for item in failures),
        "issue_count": len(failures),
        "counts_by_code": dict(sorted(counts.items())),
        "issues": failures,
    }


def csv_value(value: Any) -> Any:
    return compact_json(value) if isinstance(value, (dict, list)) else value


def project_public_run_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Project internal discovery rows onto the declared public run schema."""
    declared = set(RUN_FIELDS)
    projected: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        unexpected = set(row) - declared - INTERNAL_RUN_FIELDS
        if unexpected:
            raise ValueError(
                f"Run row {index} has undeclared public fields: {sorted(unexpected)}"
            )
        projected.append({field: row.get(field, "") for field in RUN_FIELDS})
    return projected


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field, "")) for field in fields})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> int:
    args = parse_args()
    rows = discover_runs(args.runs_root, mark_duplicates=False)
    source_transition_gate = None
    source_transition_error = None
    source_transition_path: Path | None = None
    if args.source_transition_record is not None:
        source_transition_path = (
            args.source_transition_record.resolve()
            if args.source_transition_record.is_absolute()
            else (REPO_ROOT / args.source_transition_record).resolve()
        )
        try:
            source_transition_gate = verify_transition_record(
                source_transition_path,
                repo_root=REPO_ROOT,
            )
            apply_transition_to_rows(rows, source_transition_gate)
        except (
            SourceTransitionError,
            OSError,
            ValueError,
            json.JSONDecodeError,
        ) as error:
            source_transition_error = str(error)
    mark_duplicate_runs(rows)
    verify_reliability_trigger_rows(rows)
    matrix = read_json_mapping(args.matrix)
    selection_gate = None
    selection_error = None
    try:
        selection_gate = verified_selection_attestation(
            args.selection_record, args.matrix
        )
    except (GateError, OSError, ValueError, json.JSONDecodeError) as error:
        selection_error = str(error)
    summary = summarize(
        rows,
        include_preflight=args.include_preflight,
        include_reliability=args.include_reliability,
    )
    reconciliation = reconcile_final_matrix(
        rows,
        matrix,
        selection_gate=selection_gate,
        selection_error=selection_error,
        require_selection_record=True,
        require_reliability_gate=True,
        source_transition_gate=source_transition_gate,
        source_transition_error=source_transition_error,
    )
    public_rows = project_public_run_rows(rows)
    failure_inventory = build_failure_inventory(public_rows, reconciliation)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(args.output_dir / "runs.csv", public_rows, RUN_FIELDS)
    write_csv(args.output_dir / "summary.csv", summary, SUMMARY_FIELDS)

    payload = {
        "schema": {
            "version": 3,
            "run_fields": RUN_FIELDS,
            "summary_metrics": SUMMARY_METRICS,
            "hash_algorithm": "sha256",
        },
        "provenance": {
            "aggregation_script_sha256": sha256_file(Path(__file__)),
            "python": sys.version,
            "platform": platform.platform(),
            "runs_root": portable_input_path(args.runs_root),
            "matrix_path": portable_input_path(args.matrix),
            "matrix_sha256": sha256_file(args.matrix),
            "selection_record_path": portable_input_path(args.selection_record),
            "selection_record_sha256": (
                selection_gate["sha256"] if selection_gate else None
            ),
            "selection_record_payload_sha256": (
                selection_gate["payload_sha256"] if selection_gate else None
            ),
            "selection_record_verified": selection_gate is not None,
            "selection_record_error": selection_error,
            "source_transition_record_path": (
                source_transition_gate["record_path"]
                if source_transition_gate
                else portable_input_path(source_transition_path)
                if source_transition_path is not None
                else None
            ),
            "source_transition_record_sha256": (
                source_transition_gate["record_sha256"]
                if source_transition_gate
                else None
            ),
            "source_transition_record_payload_sha256": (
                source_transition_gate["payload_sha256"]
                if source_transition_gate
                else None
            ),
            "source_transition_record_verified": source_transition_gate is not None,
            "source_transition_record_error": source_transition_error,
            "include_preflight": args.include_preflight,
            "include_reliability": args.include_reliability,
        },
        "run_counts": {
            "discovered": len(public_rows),
            "execution_complete": sum(
                row["run_status"] == "complete" for row in public_rows
            ),
            "artifact_valid": sum(row["status"] == "ok" for row in public_rows),
            "publication_eligible": sum(
                row["run_status"] == "complete"
                and row["status"] == "ok"
                and row["integrity_status"] == "ok"
                and row["campaign"] == reconciliation["publication_campaign"]
                for row in public_rows
            ),
            "incomplete_or_failed": sum(
                row["run_status"] != "complete"
                or row["status"] != "ok"
                or row["integrity_status"] != "ok"
                for row in public_rows
            ),
        },
        "reconciliation": reconciliation,
        "runs": public_rows,
        "summary": summary,
    }
    write_json(args.output_dir / "summary.json", payload)
    write_json(args.output_dir / "matrix_reconciliation.json", reconciliation)
    write_json(args.output_dir / "failure_inventory.json", failure_inventory)
    print(
        f"Discovered {len(rows)} run(s); wrote {len(summary)} aggregate row(s) "
        f"to {args.output_dir}. Final matrix ready: {reconciliation['ready_for_publication']}."
    )
    return 1 if args.strict and not reconciliation["ready_for_publication"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate deterministic paper artifacts from a strict ASOC result bundle.

This script deliberately consumes the five files written by
``aggregate_results.py`` rather than rediscovering runs.  It fails before
writing anything unless the independent readiness records agree and all
evidence needed by the paper tables is complete, finite, and internally
consistent.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


REQUIRED_BUNDLE_FILES = (
    "runs.csv",
    "summary.csv",
    "summary.json",
    "matrix_reconciliation.json",
    "failure_inventory.json",
)
OUTPUT_FILES = (
    "forecasting_metrics.json",
    "forecasting_metrics.tex",
    "average_ranks.json",
    "average_ranks.tex",
    "accuracy_cost.json",
    "accuracy_cost.tex",
    "efficiency_tradeoff.pdf",
    "efficiency_tradeoff.png",
    "efficiency_tradeoff.svg",
    "beta_sensitivity.json",
    "beta_sensitivity.tex",
    "failure_inventory.json",
    "failure_inventory.tex",
    "publication_manifest.json",
)
EXPECTED_BETAS = (0.0, 0.1, 0.5, 1.0)
REQUIRED_BETA_DATASETS = ("USHCN",)
ALLOWED_BETA_DATASETS = frozenset({"USHCN", "HumanActivity"})
ACCURACY_METRICS = ("MSE", "MAE")
BETA_DIAGNOSTIC_METRICS = (
    "basis_orthogonality_error",
    "normalized_composition_defect",
)
COST_METRICS = (
    "inference_ms_per_sample",
    "inference_peak_allocated_memory",
    "peak_allocated_memory",
)
SHA256_FIELDS = (
    "source_tree_sha256",
    "campaign_config_sha256",
    "dependency_lock_sha256",
    "metadata_config_sha256",
    "config_sha256",
    "metric_sha256",
    "dataset_manifest_sha256",
    "dataset_raw_tree_sha256",
    "dataset_processed_tree_sha256",
    "dataset_loader_sha256",
    "split_sha256",
)
DATASET_SHA256_FIELDS = (
    "dataset_manifest_sha256",
    "dataset_raw_tree_sha256",
    "dataset_processed_tree_sha256",
    "dataset_loader_sha256",
    "split_sha256",
)
SOURCE_TRANSITION_ID = "dtami-c-beta-stability-recovery-v1"
SOURCE_TRANSITION_PRE_GUARD_MODEL_SHA256 = (
    "7e3179ad41cbc94b7f5a1c2be20cb1903b0388f5a2600dc3e6151d7a161e8bc0"
)
SOURCE_TRANSITION_CORRECTED_MODEL_SHA256 = (
    "eee1bd242e1728bf2bbdf469e1e327af8714f0088f22e4ff72dcacea845f45a0"
)
SOURCE_TRANSITION_BETA_COHORT = "ushcn-beta-stability-recovery"
SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT = "ushcn-beta-pre-stability-fix"
SOURCE_TRANSITION_DATASETS = ("P12", "HumanActivity", "USHCN")
SOURCE_TRANSITION_SEEDS = (2024, 2025, 2026, 2027, 2028)
SOURCE_TRANSITION_ACTIVE_COHORTS = {
    "retained-comparators": {
        "role": "retained",
        "models": (
            "LastObservation",
            "GRU_D",
            "mTAN",
            "Warpformer",
            "HyperIMTS",
            "APN",
            "tPatchGNN",
        ),
        "expected_run_count": 93,
        "source": "original",
        "launch_cells": 108,
    },
    "latent-post-fix": {
        "role": "replacement",
        "models": ("Latent_ODE",),
        "expected_run_count": 15,
        "source": "intermediate",
        "launch_cells": 15,
    },
    "dtami-main": {
        "role": "new",
        "models": ("DTAMI_C",),
        "expected_run_count": 15,
        "source": "intermediate",
        "launch_cells": 15,
    },
}
SOURCE_TRANSITION_RELIABILITY_RUN_KINDS = {
    "final_reliability_beta_0": 0.0,
    "final_reliability_beta_0p1": 0.1,
    "final_reliability_beta_0p5": 0.5,
    "final_reliability_beta_1p0": 1.0,
}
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


class ArtifactError(ValueError):
    """Raised when the frozen evidence cannot support publication artifacts."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=Path("asoc/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("asoc/publication"))
    return parser.parse_args(argv)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _reject_constant(value: str) -> None:
    raise ArtifactError(f"Non-finite JSON constant {value!r} is forbidden")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite(value: Any, location: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ArtifactError(f"Non-finite number at {location}")
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_nonfinite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_nonfinite(item, f"{location}[{index}]")


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(
                stream,
                parse_constant=_reject_constant,
                object_pairs_hook=_unique_object,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Cannot read valid JSON from {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"{path.name} must contain a JSON object")
    _reject_nonfinite(value)
    return value


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            if fields is None:
                raise ArtifactError(f"{path.name} has no header")
            if len(fields) != len(set(fields)):
                raise ArtifactError(f"{path.name} has duplicate columns")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ArtifactError(f"Cannot read valid CSV from {path.name}: {exc}") from exc
    if any(None in row for row in rows):
        raise ArtifactError(f"{path.name} contains a row wider than its header")
    return fields, rows


def finite_number(value: Any, location: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArtifactError(f"Missing or non-numeric value at {location}")
    result = float(value)
    if not math.isfinite(result):
        raise ArtifactError(f"Non-finite value at {location}")
    if minimum is not None and result < minimum:
        raise ArtifactError(f"Value at {location} is below {minimum}")
    return result


def integer(value: Any, location: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ArtifactError(f"Expected an integer at {location}")
    if minimum is not None and value < minimum:
        raise ArtifactError(f"Integer at {location} is below {minimum}")
    return value


def nonempty_string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactError(f"Missing string at {location}")
    return value


def portable_path(value: Any, location: str) -> str:
    path_text = nonempty_string(value, location)
    path = Path(path_text)
    if path.is_absolute() or ".." in path.parts or "\\" in path_text:
        raise ArtifactError(f"Non-portable path at {location}: {path_text!r}")
    return path_text


def compact_json(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    if value is None:
        return ""
    return str(value)


def validate_csv_copy(
    *,
    name: str,
    fields: list[str],
    csv_rows: list[dict[str, str]],
    json_rows: list[dict[str, Any]],
    expected_fields: list[str] | None = None,
) -> None:
    if expected_fields is not None and fields != expected_fields:
        raise ArtifactError(f"{name} header disagrees with summary.json schema")
    if len(csv_rows) != len(json_rows):
        raise ArtifactError(f"{name} row count disagrees with summary.json")
    json_keys = {key for row in json_rows for key in row}
    if not json_keys <= set(fields):
        missing = sorted(json_keys - set(fields))
        raise ArtifactError(f"{name} omits JSON fields: {missing}")
    for index, (csv_row, json_row) in enumerate(zip(csv_rows, json_rows)):
        for field in fields:
            expected = compact_json(json_row.get(field, ""))
            if csv_row.get(field, "") != expected:
                raise ArtifactError(
                    f"{name} row {index} field {field!r} disagrees with summary.json"
                )


def validate_failure_inventory(payload: dict[str, Any]) -> None:
    if payload.get("ready_for_publication") is not True:
        raise ArtifactError("failure_inventory.json is not publication-ready")
    issues = payload.get("issues")
    if not isinstance(issues, list):
        raise ArtifactError("failure_inventory.json issues must be a list")
    counts: Counter[str] = Counter()
    blocking = 0
    for index, item in enumerate(issues):
        if not isinstance(item, dict):
            raise ArtifactError(f"Failure issue {index} is not an object")
        code = nonempty_string(item.get("code"), f"failure issues[{index}].code")
        if not isinstance(item.get("blocking"), bool):
            raise ArtifactError(f"Failure issue {index} has no Boolean blocking flag")
        counts[code] += 1
        blocking += int(item["blocking"])
    if payload.get("issue_count") != len(issues):
        raise ArtifactError("Failure issue_count is inconsistent")
    if payload.get("blocking_count") != blocking or blocking != 0:
        raise ArtifactError("Failure inventory contains blocking issues")
    if payload.get("counts_by_code") != dict(sorted(counts.items())):
        raise ArtifactError("Failure counts_by_code is inconsistent")


def _require_exact_keys(
    value: dict[str, Any], expected: set[str], location: str
) -> None:
    observed = set(value)
    if observed != expected:
        raise ArtifactError(
            f"{location} fields changed: expected {sorted(expected)}, "
            f"observed {sorted(observed)}"
        )


def _validate_transition_launch_reference(
    reference: Any,
    *,
    location: str,
    expected_source: str,
    expected_cells: int,
    final: bool,
) -> dict[str, Any]:
    if not isinstance(reference, dict):
        raise ArtifactError(f"{location} must be an object")
    expected_fields = {
        "path",
        "sha256",
        "campaign_id",
        "run_kind",
        "source_tree_sha256",
        "cells",
    }
    if not final:
        expected_fields.add("beta")
    _require_exact_keys(
        reference,
        expected_fields,
        location,
    )
    portable_path(reference.get("path"), f"{location}.path")
    if not is_sha256(reference.get("sha256")):
        raise ArtifactError(f"{location}.sha256 is not a SHA-256 digest")
    nonempty_string(reference.get("campaign_id"), f"{location}.campaign_id")
    run_kind = nonempty_string(reference.get("run_kind"), f"{location}.run_kind")
    if final:
        if run_kind != "final":
            raise ArtifactError(f"{location} is not a final launch record")
    else:
        expected_beta = SOURCE_TRANSITION_RELIABILITY_RUN_KINDS.get(run_kind)
        if expected_beta is None:
            raise ArtifactError(
                f"{location} is not a frozen final reliability launch record"
            )
        beta = finite_number(reference.get("beta"), f"{location}.beta", minimum=0.0)
        if beta != expected_beta:
            raise ArtifactError(f"{location} run kind and beta disagree")
    if reference.get("source_tree_sha256") != expected_source:
        raise ArtifactError(f"{location} source does not match its cohort")
    if (
        integer(reference.get("cells"), f"{location}.cells", minimum=1)
        != expected_cells
    ):
        raise ArtifactError(f"{location} cell count changed")
    return reference


def _validate_superseded_beta_launch_reference(
    reference: Any,
    *,
    location: str,
    expected_source: str,
) -> dict[str, Any]:
    if not isinstance(reference, dict):
        raise ArtifactError(f"{location} must be an object")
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
        location,
    )
    base = {
        field: reference[field]
        for field in (
            "path",
            "sha256",
            "campaign_id",
            "run_kind",
            "source_tree_sha256",
            "beta",
            "cells",
        )
    }
    _validate_transition_launch_reference(
        base,
        location=location,
        expected_source=expected_source,
        expected_cells=5,
        final=False,
    )
    if (
        reference.get("run_kind") != "final_reliability_beta_0"
        or reference.get("beta") != 0.0
        or reference.get("completed_seeds") != [2024, 2026, 2027, 2028]
        or reference.get("failed_seed") != 2025
    ):
        raise ArtifactError("Superseded beta=0 failure definition changed")
    failure = reference.get("failure_metadata")
    if not isinstance(failure, dict):
        raise ArtifactError("Superseded beta=0 failure metadata is missing")
    _require_exact_keys(failure, {"path", "sha256"}, f"{location}.failure_metadata")
    portable_path(failure.get("path"), f"{location}.failure_metadata.path")
    if not is_sha256(failure.get("sha256")):
        raise ArtifactError("Superseded beta=0 failure metadata hash is invalid")
    return reference


def _transition_identities(
    models: Iterable[str], datasets: Iterable[str]
) -> set[tuple[str, str, int]]:
    return {
        (dataset, model, seed)
        for dataset in datasets
        for model in models
        for seed in (
            (SOURCE_TRANSITION_SEEDS[0],)
            if model == "LastObservation"
            else SOURCE_TRANSITION_SEEDS
        )
    }


def _transition_row_identity(row: dict[str, Any], location: str) -> tuple[str, str, int]:
    return (
        nonempty_string(row.get("dataset"), f"{location}.dataset"),
        nonempty_string(row.get("model"), f"{location}.model"),
        integer(row.get("seed"), f"{location}.seed", minimum=0),
    )


def _validate_legacy_source_transition_gate(
    reconciliation: dict[str, Any],
    runs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Validate the embedded, freshly verified source transition and row mapping."""
    gate = reconciliation.get("source_transition_gate")
    if gate is None:
        return None
    if not isinstance(gate, dict):
        raise ArtifactError("Source-transition gate must be an object")
    _require_exact_keys(
        gate,
        {
            "verified",
            "transition_id",
            "record_path",
            "record_sha256",
            "payload_sha256",
            "from_source_tree_sha256",
            "to_source_tree_sha256",
            "allowed_nonuniform_fields",
            "active_cohorts",
            "superseded_cohorts",
            "reliability_launch_records",
            "post_fix_source_manifest",
        },
        "source_transition_gate",
    )
    if gate.get("verified") is not True:
        raise ArtifactError("Source-transition gate is not freshly verified")
    if gate.get("transition_id") != SOURCE_TRANSITION_ID:
        raise ArtifactError("Source-transition identity changed")
    portable_path(gate.get("record_path"), "source_transition_gate.record_path")
    for field in ("record_sha256", "payload_sha256"):
        if not is_sha256(gate.get(field)):
            raise ArtifactError(f"Source-transition {field} is invalid")
    old_source = gate.get("from_source_tree_sha256")
    new_source = gate.get("to_source_tree_sha256")
    if (
        not is_sha256(old_source)
        or not is_sha256(new_source)
        or old_source == new_source
        or gate.get("allowed_nonuniform_fields") != ["source_tree_sha256"]
    ):
        raise ArtifactError("Source-transition hashes or exception scope changed")

    manifest = gate.get("post_fix_source_manifest")
    if not isinstance(manifest, dict):
        raise ArtifactError("Post-fix source manifest reference is missing")
    _require_exact_keys(
        manifest,
        {"path", "sha256", "source_tree_sha256", "file_count"},
        "source_transition_gate.post_fix_source_manifest",
    )
    portable_path(
        manifest.get("path"),
        "source_transition_gate.post_fix_source_manifest.path",
    )
    if (
        not is_sha256(manifest.get("sha256"))
        or manifest.get("source_tree_sha256") != new_source
    ):
        raise ArtifactError("Post-fix source manifest reference changed")
    integer(
        manifest.get("file_count"),
        "source_transition_gate.post_fix_source_manifest.file_count",
        minimum=1,
    )

    cohorts = gate.get("active_cohorts")
    if not isinstance(cohorts, list) or len(cohorts) != 3:
        raise ArtifactError("Source transition must have exactly three active cohorts")
    by_id: dict[str, dict[str, Any]] = {}
    for index, cohort in enumerate(cohorts):
        location = f"source_transition_gate.active_cohorts[{index}]"
        if not isinstance(cohort, dict):
            raise ArtifactError(f"{location} must be an object")
        _require_exact_keys(
            cohort,
            {
                "id",
                "role",
                "models",
                "expected_run_count",
                "source_tree_sha256",
                "launch_records",
            },
            location,
        )
        cohort_id = cohort.get("id")
        if not isinstance(cohort_id, str):
            raise ArtifactError(f"Active cohort ID is invalid at {location}")
        spec = SOURCE_TRANSITION_ACTIVE_COHORTS.get(cohort_id)
        if spec is None or cohort_id in by_id:
            raise ArtifactError(f"Unknown or duplicate active cohort at {location}")
        expected_source = old_source if spec["source"] == "old" else new_source
        if (
            cohort.get("role") != spec["role"]
            or cohort.get("models") != list(spec["models"])
            or cohort.get("expected_run_count") != spec["expected_run_count"]
            or cohort.get("source_tree_sha256") != expected_source
        ):
            raise ArtifactError(f"Active cohort definition changed: {cohort_id}")
        references = cohort.get("launch_records")
        if not isinstance(references, list) or len(references) != 1:
            raise ArtifactError(f"Active cohort launch mapping changed: {cohort_id}")
        _validate_transition_launch_reference(
            references[0],
            location=f"{location}.launch_records[0]",
            expected_source=expected_source,
            expected_cells=spec["launch_cells"],
            final=True,
        )
        by_id[str(cohort_id)] = cohort
    if set(by_id) != set(SOURCE_TRANSITION_ACTIVE_COHORTS):
        raise ArtifactError("Active source-transition cohorts are incomplete")
    active_paths = [
        cohort["launch_records"][0]["path"] for cohort in by_id.values()
    ]
    if len(set(active_paths)) != len(active_paths):
        raise ArtifactError("Active source-transition launch records overlap")

    superseded = gate.get("superseded_cohorts")
    if not isinstance(superseded, list) or len(superseded) != 1:
        raise ArtifactError("Exactly one superseded source cohort is required")
    old_latent = superseded[0]
    if not isinstance(old_latent, dict):
        raise ArtifactError("Superseded source cohort must be an object")
    _require_exact_keys(
        old_latent,
        {
            "id",
            "models",
            "expected_run_count",
            "source_tree_sha256",
            "launch_records",
            "replaced_by",
        },
        "source_transition_gate.superseded_cohorts[0]",
    )
    if (
        old_latent.get("id") != "latent-pre-fix"
        or old_latent.get("models") != ["Latent_ODE"]
        or old_latent.get("expected_run_count") != 15
        or old_latent.get("source_tree_sha256") != old_source
        or old_latent.get("replaced_by") != "latent-post-fix"
    ):
        raise ArtifactError("Superseded Latent-ODE cohort definition changed")
    old_references = old_latent.get("launch_records")
    if not isinstance(old_references, list) or len(old_references) != 1:
        raise ArtifactError("Superseded Latent-ODE launch mapping changed")
    old_launch = _validate_transition_launch_reference(
        old_references[0],
        location="source_transition_gate.superseded_cohorts[0].launch_records[0]",
        expected_source=old_source,
        expected_cells=108,
        final=True,
    )
    if old_launch != by_id["retained-comparators"]["launch_records"][0]:
        raise ArtifactError("Retained and superseded old-source launch records disagree")

    reliability = gate.get("reliability_launch_records")
    if not isinstance(reliability, list) or len(reliability) != 4:
        raise ArtifactError("Exactly four source-transition reliability launches are required")
    reliability_by_path: dict[str, dict[str, Any]] = {}
    for index, reference in enumerate(reliability):
        validated = _validate_transition_launch_reference(
            reference,
            location=f"source_transition_gate.reliability_launch_records[{index}]",
            expected_source=new_source,
            expected_cells=5,
            final=False,
        )
        path = validated["path"]
        if path in reliability_by_path:
            raise ArtifactError("Source-transition reliability launch path is duplicated")
        reliability_by_path[path] = validated
    if (
        {float(item["beta"]) for item in reliability} != set(EXPECTED_BETAS)
        or {item["run_kind"] for item in reliability}
        != set(SOURCE_TRANSITION_RELIABILITY_RUN_KINDS)
    ):
        raise ArtifactError(
            "Source-transition reliability run-kind and beta panel changed"
        )
    if len({item["campaign_id"] for item in reliability}) != 4:
        raise ArtifactError("Source-transition reliability campaign IDs are not unique")

    active_mapping: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    for cohort_id, cohort in by_id.items():
        launch = cohort["launch_records"][0]
        for model in cohort["models"]:
            active_mapping[(launch["path"], model)] = (cohort_id, launch)
    active_counts: Counter[str] = Counter()
    superseded_count = 0
    reliability_counts: Counter[str] = Counter()
    for index, row in enumerate(runs):
        campaign = row.get("campaign")
        launch_path = row.get("launch_record_path")
        model = row.get("model")
        source = row.get("source_tree_sha256")
        cohort_id = row.get("source_transition_cohort")
        location = f"runs[{index}]"
        launch_text = str(launch_path)
        if campaign == "final":
            mapping = active_mapping.get((launch_text, str(model)))
            if mapping is None:
                raise ArtifactError(f"Final row is outside the source transition at {location}")
            expected_cohort, launch = mapping
            if (
                cohort_id != expected_cohort
                or source != by_id[expected_cohort]["source_tree_sha256"]
                or row.get("campaign_id") != launch["campaign_id"]
            ):
                raise ArtifactError(f"Final row source-transition mapping changed at {location}")
            active_counts[expected_cohort] += 1
        elif campaign == "superseded" and (
            cohort_id == "latent-pre-fix"
            or (
                launch_path == old_launch["path"]
                and model == "Latent_ODE"
            )
        ):
            if (
                cohort_id != "latent-pre-fix"
                or row.get("original_campaign") != "final"
                or launch_path != old_launch["path"]
                or model != "Latent_ODE"
                or source != old_source
                or row.get("campaign_id") != old_launch["campaign_id"]
            ):
                raise ArtifactError(
                    f"Superseded Latent-ODE mapping changed at {location}"
                )
            superseded_count += 1
        elif campaign == "reliability" and launch_text in reliability_by_path:
            launch = reliability_by_path[launch_text]
            if (
                cohort_id != "ushcn-beta-post-fix"
                or row.get("dataset") != "USHCN"
                or model != "DTAMI_C"
                or source != new_source
                or row.get("campaign_id") != launch["campaign_id"]
            ):
                raise ArtifactError(f"Reliability source-transition mapping changed at {location}")
            reliability_counts[launch_text] += 1
        elif (
            campaign == "reliability"
            and row.get("dataset") == "USHCN"
            and model == "DTAMI_C"
        ):
            raise ArtifactError(
                f"Required USHCN beta row is not bound to an attested launch at {location}"
            )
        elif cohort_id not in (None, ""):
            raise ArtifactError(f"Unexpected source-transition cohort at {location}")

    for cohort_id, spec in SOURCE_TRANSITION_ACTIVE_COHORTS.items():
        if active_counts[cohort_id] != spec["expected_run_count"]:
            raise ArtifactError(f"Active source-transition count changed: {cohort_id}")
    if superseded_count != 15:
        raise ArtifactError("All 15 pre-fix Latent-ODE rows must be superseded")
    if set(reliability_counts) != set(reliability_by_path) or any(
        reliability_counts[path] != 5 for path in reliability_by_path
    ):
        raise ArtifactError("All four reliability launches must map to exactly five rows")
    return gate


def validate_source_transition_gate(
    reconciliation: dict[str, Any],
    runs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Validate the completed beta-recovery attestation and every bound row."""
    gate = reconciliation.get("source_transition_gate")
    if gate is None:
        return None
    if not isinstance(gate, dict):
        raise ArtifactError("Source-transition gate must be an object")
    _require_exact_keys(
        gate,
        {
            "verified",
            "transition_id",
            "record_path",
            "record_sha256",
            "payload_sha256",
            "original_source_tree_sha256",
            "from_source_tree_sha256",
            "to_source_tree_sha256",
            "pre_guard_model_sha256",
            "corrected_model_sha256",
            "allowed_nonuniform_fields",
            "recovery_plan",
            "active_cohorts",
            "superseded_cohorts",
            "reliability_launch_records",
            "post_fix_source_manifest",
            "post_fix_source_snapshot",
        },
        "source_transition_gate",
    )
    if gate.get("verified") is not True:
        raise ArtifactError("Source-transition gate is not freshly verified")
    if gate.get("transition_id") != SOURCE_TRANSITION_ID:
        raise ArtifactError("Source-transition identity changed")
    portable_path(gate.get("record_path"), "source_transition_gate.record_path")
    for field in ("record_sha256", "payload_sha256"):
        if not is_sha256(gate.get(field)):
            raise ArtifactError(f"Source-transition {field} is invalid")

    original_source = gate.get("original_source_tree_sha256")
    intermediate_source = gate.get("from_source_tree_sha256")
    recovery_source = gate.get("to_source_tree_sha256")
    if (
        not is_sha256(original_source)
        or not is_sha256(intermediate_source)
        or not is_sha256(recovery_source)
        or len({original_source, intermediate_source, recovery_source}) != 3
        or gate.get("allowed_nonuniform_fields") != ["source_tree_sha256"]
    ):
        raise ArtifactError("Source-transition hashes or exception scope changed")
    if gate.get("pre_guard_model_sha256") != SOURCE_TRANSITION_PRE_GUARD_MODEL_SHA256:
        raise ArtifactError("Pre-guard DTAMI-C model digest is invalid")
    if gate.get("corrected_model_sha256") != SOURCE_TRANSITION_CORRECTED_MODEL_SHA256:
        raise ArtifactError("Corrected DTAMI-C model digest is invalid")

    plan = gate.get("recovery_plan")
    if not isinstance(plan, dict):
        raise ArtifactError("Verified beta recovery plan reference is missing")
    _require_exact_keys(plan, {"path", "sha256"}, "source_transition_gate.recovery_plan")
    portable_path(plan.get("path"), "source_transition_gate.recovery_plan.path")
    if not is_sha256(plan.get("sha256")):
        raise ArtifactError("Beta recovery plan hash is invalid")

    manifest = gate.get("post_fix_source_manifest")
    if not isinstance(manifest, dict):
        raise ArtifactError("Post-recovery source manifest reference is missing")
    _require_exact_keys(
        manifest,
        {"path", "sha256", "source_tree_sha256", "file_count"},
        "source_transition_gate.post_fix_source_manifest",
    )
    portable_path(
        manifest.get("path"),
        "source_transition_gate.post_fix_source_manifest.path",
    )
    if (
        not is_sha256(manifest.get("sha256"))
        or manifest.get("source_tree_sha256") != recovery_source
    ):
        raise ArtifactError("Post-recovery source manifest reference changed")
    integer(
        manifest.get("file_count"),
        "source_transition_gate.post_fix_source_manifest.file_count",
        minimum=1,
    )

    snapshot = gate.get("post_fix_source_snapshot")
    if not isinstance(snapshot, dict):
        raise ArtifactError("Post-recovery source snapshot reference is missing")
    _require_exact_keys(
        snapshot,
        {"path", "sha256", "source_tree_sha256", "file_count"},
        "source_transition_gate.post_fix_source_snapshot",
    )
    portable_path(
        snapshot.get("path"),
        "source_transition_gate.post_fix_source_snapshot.path",
    )
    if (
        not is_sha256(snapshot.get("sha256"))
        or snapshot.get("source_tree_sha256") != recovery_source
        or snapshot.get("file_count") != manifest.get("file_count")
    ):
        raise ArtifactError("Post-recovery source snapshot reference changed")

    source_by_role = {
        "original": original_source,
        "intermediate": intermediate_source,
    }
    cohorts = gate.get("active_cohorts")
    if not isinstance(cohorts, list) or len(cohorts) != 3:
        raise ArtifactError("Source recovery must have exactly three active main cohorts")
    by_id: dict[str, dict[str, Any]] = {}
    for index, cohort in enumerate(cohorts):
        location = f"source_transition_gate.active_cohorts[{index}]"
        if not isinstance(cohort, dict):
            raise ArtifactError(f"{location} must be an object")
        _require_exact_keys(
            cohort,
            {
                "id",
                "role",
                "models",
                "expected_run_count",
                "source_tree_sha256",
                "launch_records",
            },
            location,
        )
        cohort_id = cohort.get("id")
        spec = SOURCE_TRANSITION_ACTIVE_COHORTS.get(cohort_id)
        if spec is None or cohort_id in by_id:
            raise ArtifactError(f"Unknown or duplicate active cohort at {location}")
        expected_source = source_by_role[spec["source"]]
        if (
            cohort.get("role") != spec["role"]
            or cohort.get("models") != list(spec["models"])
            or cohort.get("expected_run_count") != spec["expected_run_count"]
            or cohort.get("source_tree_sha256") != expected_source
        ):
            raise ArtifactError(f"Active cohort definition changed: {cohort_id}")
        references = cohort.get("launch_records")
        if not isinstance(references, list) or len(references) != 1:
            raise ArtifactError(f"Active cohort launch mapping changed: {cohort_id}")
        _validate_transition_launch_reference(
            references[0],
            location=f"{location}.launch_records[0]",
            expected_source=expected_source,
            expected_cells=spec["launch_cells"],
            final=True,
        )
        by_id[str(cohort_id)] = cohort
    if set(by_id) != set(SOURCE_TRANSITION_ACTIVE_COHORTS):
        raise ArtifactError("Active source-transition cohorts are incomplete")
    active_paths = {
        cohort["launch_records"][0]["path"] for cohort in by_id.values()
    }
    if len(active_paths) != 3:
        raise ArtifactError("Active source-transition launch records overlap")

    superseded = gate.get("superseded_cohorts")
    if not isinstance(superseded, list) or len(superseded) != 2:
        raise ArtifactError("Exactly two superseded source cohorts are required")
    superseded_by_id = {
        item.get("id"): item for item in superseded if isinstance(item, dict)
    }
    if set(superseded_by_id) != {
        "latent-pre-fix",
        SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT,
    }:
        raise ArtifactError("Superseded source cohorts changed")

    old_latent = superseded_by_id["latent-pre-fix"]
    _require_exact_keys(
        old_latent,
        {
            "id",
            "models",
            "expected_run_count",
            "source_tree_sha256",
            "launch_records",
            "replaced_by",
        },
        "source_transition_gate.superseded_cohorts.latent-pre-fix",
    )
    if (
        old_latent.get("models") != ["Latent_ODE"]
        or old_latent.get("expected_run_count") != 15
        or old_latent.get("source_tree_sha256") != original_source
        or old_latent.get("replaced_by") != "latent-post-fix"
        or not isinstance(old_latent.get("launch_records"), list)
        or len(old_latent["launch_records"]) != 1
    ):
        raise ArtifactError("Superseded Latent-ODE cohort definition changed")
    old_launch = _validate_transition_launch_reference(
        old_latent["launch_records"][0],
        location="source_transition_gate.superseded_cohorts.latent.launch_records[0]",
        expected_source=original_source,
        expected_cells=108,
        final=True,
    )
    if old_launch != by_id["retained-comparators"]["launch_records"][0]:
        raise ArtifactError("Retained and superseded original launch records disagree")

    old_beta_cohort = superseded_by_id[SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT]
    _require_exact_keys(
        old_beta_cohort,
        {
            "id",
            "models",
            "expected_run_count",
            "source_tree_sha256",
            "launch_records",
            "replaced_by",
        },
        "source_transition_gate.superseded_cohorts.beta-pre-fix",
    )
    if (
        old_beta_cohort.get("models") != ["DTAMI_C"]
        or old_beta_cohort.get("expected_run_count") != 5
        or old_beta_cohort.get("source_tree_sha256") != intermediate_source
        or old_beta_cohort.get("replaced_by") != SOURCE_TRANSITION_BETA_COHORT
        or not isinstance(old_beta_cohort.get("launch_records"), list)
        or len(old_beta_cohort["launch_records"]) != 1
    ):
        raise ArtifactError("Superseded beta=0 cohort definition changed")
    old_beta_launch = _validate_superseded_beta_launch_reference(
        old_beta_cohort["launch_records"][0],
        location="source_transition_gate.superseded_cohorts.beta.launch_records[0]",
        expected_source=intermediate_source,
    )
    if old_beta_launch["path"] in active_paths:
        raise ArtifactError("Superseded beta launch overlaps an active main launch")

    reliability = gate.get("reliability_launch_records")
    if not isinstance(reliability, list) or len(reliability) != 4:
        raise ArtifactError("Exactly four recovered reliability launches are required")
    reliability_by_path: dict[str, dict[str, Any]] = {}
    for index, reference in enumerate(reliability):
        validated = _validate_transition_launch_reference(
            reference,
            location=f"source_transition_gate.reliability_launch_records[{index}]",
            expected_source=recovery_source,
            expected_cells=5,
            final=False,
        )
        path = validated["path"]
        if path in reliability_by_path or path == old_beta_launch["path"]:
            raise ArtifactError("Recovered reliability launch path is duplicated")
        reliability_by_path[path] = validated
    if (
        {float(item["beta"]) for item in reliability} != set(EXPECTED_BETAS)
        or {item["run_kind"] for item in reliability}
        != set(SOURCE_TRANSITION_RELIABILITY_RUN_KINDS)
        or len({item["campaign_id"] for item in reliability}) != 4
        or old_beta_launch["campaign_id"]
        in {item["campaign_id"] for item in reliability}
    ):
        raise ArtifactError("Recovered reliability run-kind, beta, or campaign panel changed")

    active_mapping: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    expected_active: dict[str, set[tuple[str, str, int]]] = {}
    observed_active: dict[str, set[tuple[str, str, int]]] = {}
    for cohort_id, cohort in by_id.items():
        launch = cohort["launch_records"][0]
        expected_active[cohort_id] = _transition_identities(
            cohort["models"], SOURCE_TRANSITION_DATASETS
        )
        observed_active[cohort_id] = set()
        for model in cohort["models"]:
            active_mapping[(launch["path"], model)] = (cohort_id, launch)

    expected_latent = _transition_identities(["Latent_ODE"], SOURCE_TRANSITION_DATASETS)
    observed_latent: set[tuple[str, str, int]] = set()
    expected_old_beta = _transition_identities(["DTAMI_C"], ["USHCN"])
    observed_old_beta: set[tuple[str, str, int]] = set()
    expected_reliability = _transition_identities(["DTAMI_C"], ["USHCN"])
    observed_reliability = {path: set() for path in reliability_by_path}

    for index, row in enumerate(runs):
        campaign = row.get("campaign")
        launch_path = str(row.get("launch_record_path"))
        model = row.get("model")
        cohort_id = row.get("source_transition_cohort")
        location = f"runs[{index}]"
        if campaign == "final":
            mapping = active_mapping.get((launch_path, str(model)))
            if mapping is None:
                raise ArtifactError(f"Final row is outside the source transition at {location}")
            expected_cohort, launch = mapping
            identity = _transition_row_identity(row, location)
            if (
                cohort_id != expected_cohort
                or row.get("source_tree_sha256")
                != by_id[expected_cohort]["source_tree_sha256"]
                or row.get("campaign_id") != launch["campaign_id"]
                or identity not in expected_active[expected_cohort]
                or identity in observed_active[expected_cohort]
            ):
                raise ArtifactError(f"Final row source-transition mapping changed at {location}")
            observed_active[expected_cohort].add(identity)
        elif campaign == "superseded" and (
            cohort_id == "latent-pre-fix"
            or (launch_path == old_launch["path"] and model == "Latent_ODE")
        ):
            identity = _transition_row_identity(row, location)
            if (
                cohort_id != "latent-pre-fix"
                or row.get("original_campaign") != "final"
                or launch_path != old_launch["path"]
                or model != "Latent_ODE"
                or row.get("source_tree_sha256") != original_source
                or row.get("campaign_id") != old_launch["campaign_id"]
                or identity not in expected_latent
                or identity in observed_latent
            ):
                raise ArtifactError(f"Superseded Latent-ODE mapping changed at {location}")
            observed_latent.add(identity)
        elif campaign == "superseded" and (
            cohort_id == SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT
            or (
                launch_path == old_beta_launch["path"]
                and model == "DTAMI_C"
                and row.get("dataset") == "USHCN"
            )
        ):
            identity = _transition_row_identity(row, location)
            if (
                cohort_id != SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT
                or row.get("original_campaign") != "reliability"
                or launch_path != old_beta_launch["path"]
                or model != "DTAMI_C"
                or row.get("dataset") != "USHCN"
                or row.get("source_tree_sha256") != intermediate_source
                or row.get("campaign_id") != old_beta_launch["campaign_id"]
                or finite_number(row.get("beta"), f"{location}.beta", minimum=0.0)
                != 0.0
                or identity not in expected_old_beta
                or identity in observed_old_beta
            ):
                raise ArtifactError(f"Superseded beta=0 mapping changed at {location}")
            observed_old_beta.add(identity)
        elif campaign == "reliability" and launch_path in reliability_by_path:
            launch = reliability_by_path[launch_path]
            identity = _transition_row_identity(row, location)
            if (
                cohort_id != SOURCE_TRANSITION_BETA_COHORT
                or row.get("dataset") != "USHCN"
                or model != "DTAMI_C"
                or row.get("source_tree_sha256") != recovery_source
                or row.get("campaign_id") != launch["campaign_id"]
                or finite_number(row.get("beta"), f"{location}.beta", minimum=0.0)
                != float(launch["beta"])
                or identity not in expected_reliability
                or identity in observed_reliability[launch_path]
            ):
                raise ArtifactError(f"Recovered reliability mapping changed at {location}")
            observed_reliability[launch_path].add(identity)
        elif (
            campaign == "reliability"
            and row.get("dataset") == "USHCN"
            and model == "DTAMI_C"
        ):
            raise ArtifactError(
                f"Required USHCN beta row is not bound to an attested recovered launch at {location}"
            )
        elif cohort_id not in (None, ""):
            raise ArtifactError(f"Unexpected source-transition cohort at {location}")

    for cohort_id, expected in expected_active.items():
        if observed_active[cohort_id] != expected:
            raise ArtifactError(f"Active source-transition identities changed: {cohort_id}")
    if observed_latent != expected_latent:
        raise ArtifactError("All 15 pre-fix Latent-ODE rows must be superseded")
    if observed_old_beta != expected_old_beta:
        raise ArtifactError("All five failed-attempt beta=0 rows must be superseded")
    if any(identities != expected_reliability for identities in observed_reliability.values()):
        raise ArtifactError("Each recovered reliability launch must map all five seeds")
    return gate


def build_dtami_c_model_provenance(
    gate: dict[str, Any] | None,
    final_rows: list[dict[str, Any]],
    beta_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Bind publication evidence to verified DTAMI-C source provenance."""
    if gate is None:
        return None

    active_by_id = {
        str(cohort["id"]): cohort for cohort in gate["active_cohorts"]
    }
    main_evidence = active_by_id.get("dtami-main")
    if main_evidence is None:
        raise ArtifactError("Verified transition has no DTAMI-C main evidence")
    main_rows = [row for row in final_rows if row.get("model") == "DTAMI_C"]
    if (
        len(main_rows) != main_evidence["expected_run_count"]
        or {row.get("source_transition_cohort") for row in main_rows}
        != {"dtami-main"}
        or {row.get("source_tree_sha256") for row in main_rows}
        != {gate["from_source_tree_sha256"]}
        or main_evidence["source_tree_sha256"]
        != gate["from_source_tree_sha256"]
    ):
        raise ArtifactError("DTAMI-C main rows lost their verified evidence binding")

    reliability_rows = [
        row
        for row in beta_rows
        if row.get("source_transition_cohort") == SOURCE_TRANSITION_BETA_COHORT
    ]
    reliability_expected = sum(
        integer(
            reference.get("cells"),
            "source_transition_gate.reliability_launch_records.cells",
            minimum=1,
        )
        for reference in gate["reliability_launch_records"]
    )
    if (
        len(reliability_rows) != reliability_expected
        or {row.get("source_tree_sha256") for row in reliability_rows}
        != {gate["to_source_tree_sha256"]}
    ):
        raise ArtifactError("DTAMI-C reliability rows lost their verified evidence binding")

    main = {
        "canonical_model": "DTAMI_C",
        "display_label": "DTAMI-C",
        "evidence_id": "dtami-main",
        "source_role": "main_experiment_source",
        "source_tree_sha256": gate["from_source_tree_sha256"],
        "model_sha256": gate["pre_guard_model_sha256"],
        "run_count": len(main_rows),
        "datasets": sorted({str(row["dataset"]) for row in main_rows}),
        "seeds": sorted({int(row["seed"]) for row in main_rows}),
    }
    reliability = {
        "canonical_model": "DTAMI_C",
        "display_label": "DTAMI-C",
        "evidence_id": SOURCE_TRANSITION_BETA_COHORT,
        "source_role": "reliability_experiment_source",
        "source_tree_sha256": gate["to_source_tree_sha256"],
        "model_sha256": gate["corrected_model_sha256"],
        "run_count": len(reliability_rows),
        "artifact_row_count": len(beta_rows),
        "all_artifact_rows_verified": len(reliability_rows) == len(beta_rows),
        "datasets": sorted({str(row["dataset"]) for row in reliability_rows}),
        "seeds": sorted({int(row["seed"]) for row in reliability_rows}),
        "betas": sorted({float(row["beta"]) for row in reliability_rows}),
    }
    return {
        "canonical_model": "DTAMI_C",
        "display_label": "DTAMI-C",
        "verified_by_strict_aggregation": True,
        "transition_id": gate["transition_id"],
        "main_results": main,
        "beta_sensitivity": reliability,
    }


def validate_reconciliation(payload: dict[str, Any]) -> str:
    if payload.get("ready_for_publication") is not True:
        raise ArtifactError("Matrix reconciliation is not publication-ready")
    issues = payload.get("issues")
    if not isinstance(issues, list):
        raise ArtifactError("Matrix reconciliation issues must be a list")
    if any(not isinstance(item, dict) for item in issues):
        raise ArtifactError("Matrix reconciliation contains a malformed issue")
    if any(item.get("blocking") is True for item in issues):
        raise ArtifactError("Matrix reconciliation contains a blocking issue")
    expected = integer(
        payload.get("expected_run_count"), "reconciliation.expected_run_count", minimum=1
    )
    eligible = integer(
        payload.get("eligible_expected_run_count"),
        "reconciliation.eligible_expected_run_count",
        minimum=0,
    )
    observed = integer(
        payload.get("observed_final_run_count"),
        "reconciliation.observed_final_run_count",
        minimum=0,
    )
    if eligible != expected or observed != expected:
        raise ArtifactError("Final run counts do not equal the frozen expected matrix")
    models = payload.get("expected_models")
    if (
        not isinstance(models, list)
        or not models
        or len(models) != len(set(models))
        or any(not isinstance(model, str) or not model for model in models)
    ):
        raise ArtifactError("Reconciliation expected_models is invalid")
    return nonempty_string(
        payload.get("publication_campaign"), "reconciliation.publication_campaign"
    )


def parse_metadata_object(value: Any, location: str) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            parsed = json.loads(
                value,
                parse_constant=_reject_constant,
                object_pairs_hook=_unique_object,
            )
        except json.JSONDecodeError as exc:
            raise ArtifactError(f"Invalid metadata JSON at {location}") from exc
    else:
        parsed = value
    if not isinstance(parsed, dict) or not parsed:
        raise ArtifactError(f"Missing metadata object at {location}")
    _reject_nonfinite(parsed, location)
    return parsed


def validate_evidence_row(
    row: dict[str, Any],
    location: str,
    *,
    allow_snapshot_attested_missing_clean_source: bool = False,
) -> None:
    for field in SHA256_FIELDS:
        if not is_sha256(row.get(field)):
            raise ArtifactError(f"Missing SHA-256 evidence at {location}.{field}")
    learned = row.get("is_training") is True
    if learned and not is_sha256(row.get("checkpoint_sha256")):
        raise ArtifactError(f"Missing checkpoint hash at {location}")
    if not learned and row.get("checkpoint_sha256") not in (None, ""):
        if not is_sha256(row.get("checkpoint_sha256")):
            raise ArtifactError(f"Invalid optional checkpoint hash at {location}")
    dirty = row.get("source_working_tree_dirty")
    if dirty is not False and not (
        allow_snapshot_attested_missing_clean_source and dirty in (None, "")
    ):
        raise ArtifactError(f"Source is not recorded clean at {location}")
    if row.get("seed_source") not in {"config", "metadata"}:
        raise ArtifactError(f"Seed is not explicit at {location}")
    seed = integer(row.get("seed"), f"{location}.seed", minimum=0)
    if integer(row.get("metadata_seed"), f"{location}.metadata_seed", minimum=0) != seed:
        raise ArtifactError(f"Metadata seed disagrees at {location}")
    if row.get("metadata_config_sha256") != row.get("config_sha256"):
        raise ArtifactError(f"Configuration hashes disagree at {location}")
    if integer(row.get("metric_file_count"), f"{location}.metric_file_count") != 1:
        raise ArtifactError(f"Metric file count is not one at {location}")
    for field in (
        "campaign_id",
        "dataset_manifest_path",
        "launch_record_path",
        "config_path",
        "metric_path",
        "metadata_path",
    ):
        portable_path(row.get(field), f"{location}.{field}")
    if learned:
        portable_path(row.get("checkpoint_path"), f"{location}.checkpoint_path")
        if (
            row.get("checkpoint_reload_required") is not True
            or row.get("checkpoint_reload_status") != "succeeded"
            or row.get("checkpoint_reload_succeeded") is not True
            or row.get("checkpoint_reload_strict") is not True
            or row.get("checkpoint_reload_format")
            not in {"pytorch_model.bin", "sharded"}
            or not row.get("checkpoint_reload_source")
            or row.get("checkpoint_reload_missing_keys") not in ([], "")
            or row.get("checkpoint_reload_unexpected_keys") not in ([], "")
        ):
            raise ArtifactError(f"Strict checkpoint reload evidence is invalid at {location}")
    parse_metadata_object(row.get("hardware"), f"{location}.hardware")
    parse_metadata_object(row.get("software"), f"{location}.software")


def validate_metric_row(row: dict[str, Any], location: str) -> None:
    for metric in ACCURACY_METRICS:
        finite_number(row.get(metric), f"{location}.{metric}", minimum=0.0)
    inference_time = finite_number(
        row.get("inference_ms_per_sample"),
        f"{location}.inference_ms_per_sample",
        minimum=0.0,
    )
    inference_peak = finite_number(
        row.get("inference_peak_allocated_memory"),
        f"{location}.inference_peak_allocated_memory",
        minimum=0.0,
    )
    combined_peak = finite_number(
        row.get("peak_allocated_memory"),
        f"{location}.peak_allocated_memory",
        minimum=0.0,
    )
    if row.get("peak_allocated_memory_unit") != "bytes":
        raise ArtifactError(f"Peak-memory unit is not bytes at {location}")
    total_parameters = integer(
        row.get("total_parameters"), f"{location}.total_parameters", minimum=0
    )
    trainable_parameters = integer(
        row.get("trainable_parameters"),
        f"{location}.trainable_parameters",
        minimum=0,
    )
    if trainable_parameters > total_parameters:
        raise ArtifactError(f"Trainable parameters exceed total parameters at {location}")
    if not isinstance(row.get("is_training"), bool):
        raise ArtifactError(f"Missing Boolean is_training at {location}")
    phase_peaks = [inference_peak]
    if row["is_training"]:
        training_time = finite_number(
            row.get("training_ms_per_iteration"),
            f"{location}.training_ms_per_iteration",
            minimum=0.0,
        )
        training_peak = finite_number(
            row.get("training_peak_allocated_memory"),
            f"{location}.training_peak_allocated_memory",
            minimum=0.0,
        )
        if training_time <= 0.0 or training_peak <= 0.0:
            raise ArtifactError(f"Learned training cost must be positive at {location}")
        phase_peaks.append(training_peak)
    elif (
        row.get("training_ms_per_iteration") not in (None, "")
        or row.get("training_peak_allocated_memory") not in (None, "")
    ):
        raise ArtifactError(
            f"Deterministic training cost must be explicitly not applicable at {location}"
        )
    if inference_time <= 0.0 or inference_peak <= 0.0:
        raise ArtifactError(f"Inference cost must be positive at {location}")
    if combined_peak != max(phase_peaks):
        raise ArtifactError(
            f"Combined peak memory disagrees with phase peaks at {location}"
        )


def uniform_value(rows: list[dict[str, Any]], field: str, location: str) -> Any:
    values = {compact_json(row.get(field)) for row in rows}
    if len(values) != 1:
        raise ArtifactError(f"Inconsistent {field} across {location}")
    return rows[0].get(field)


def validate_final_rows(
    runs: list[dict[str, Any]],
    reconciliation: dict[str, Any],
    campaign: str,
    source_transition_gate: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    final_rows = [row for row in runs if row.get("campaign") == campaign]
    if len(final_rows) != reconciliation["expected_run_count"]:
        raise ArtifactError("Final rows do not match the reconciled expected count")
    identities: set[tuple[str, str, int]] = set()
    for index, row in enumerate(final_rows):
        location = f"runs.final[{index}]"
        if not isinstance(row, dict):
            raise ArtifactError(f"{location} is not an object")
        if (
            row.get("run_status") != "complete"
            or row.get("status") != "ok"
            or row.get("integrity_status") != "ok"
            or row.get("integrity_issues") not in ([], "")
        ):
            raise ArtifactError(f"Final row is not complete and valid at {location}")
        dataset = nonempty_string(row.get("dataset"), f"{location}.dataset")
        model = nonempty_string(row.get("model"), f"{location}.model")
        seed = integer(row.get("seed"), f"{location}.seed", minimum=0)
        identity = (dataset, model, seed)
        if identity in identities:
            raise ArtifactError(f"Duplicate final identity {identity!r}")
        identities.add(identity)
        validate_evidence_row(
            row,
            location,
            allow_snapshot_attested_missing_clean_source=(
                source_transition_gate is not None
                and row.get("source_transition_cohort")
                in SOURCE_TRANSITION_ACTIVE_COHORTS
            ),
        )
        validate_metric_row(row, location)

    expected_models = list(reconciliation["expected_models"])
    observed_models = sorted({str(row["model"]) for row in final_rows})
    if sorted(expected_models) != observed_models:
        raise ArtifactError("Final model panel disagrees with reconciliation")
    datasets = sorted({str(row["dataset"]) for row in final_rows})
    if not datasets:
        raise ArtifactError("Final panel has no datasets")
    cells = {(str(row["dataset"]), str(row["model"])) for row in final_rows}
    missing_cells = [
        (dataset, model)
        for dataset in datasets
        for model in expected_models
        if (dataset, model) not in cells
    ]
    if missing_cells:
        raise ArtifactError(f"Final panel has missing cells: {missing_cells}")

    uniform_fields = [
        "dependency_lock_sha256",
        "campaign_config_sha256",
        "hardware",
        "software",
    ]
    if source_transition_gate is None:
        uniform_fields.insert(0, "source_tree_sha256")
    for field in uniform_fields:
        uniform_value(final_rows, field, "final rows")
    for dataset in datasets:
        dataset_rows = [row for row in final_rows if row["dataset"] == dataset]
        for field in DATASET_SHA256_FIELDS:
            uniform_value(dataset_rows, field, f"final dataset {dataset}")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in final_rows:
        grouped[(str(row["dataset"]), str(row["model"]))].append(row)
    for (dataset, model), group in grouped.items():
        for field in ("is_training", "total_parameters", "trainable_parameters"):
            uniform_value(group, field, f"final cell {dataset}/{model}")
    return sorted(final_rows, key=lambda row: (row["dataset"], row["model"], row["seed"]))


def estimate(values: Iterable[float]) -> dict[str, Any]:
    finite_values = [float(value) for value in values]
    if not finite_values or any(not math.isfinite(value) for value in finite_values):
        raise ArtifactError("Cannot estimate an empty or non-finite sample")
    n = len(finite_values)
    mean = statistics.fmean(finite_values)
    std = statistics.stdev(finite_values) if n > 1 else 0.0
    half_width = (
        T_CRITICAL_95.get(n - 1, 1.96) * std / math.sqrt(n) if n > 1 else None
    )
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_half_width": half_width,
        "ci95_interval": (
            [mean - half_width, mean + half_width] if half_width is not None else None
        ),
    }


def grouped_estimates(
    rows: list[dict[str, Any]], metrics: Sequence[str]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["dataset"]), str(row["model"]))].append(row)
    results: list[dict[str, Any]] = []
    for (dataset, model), group in sorted(groups.items()):
        result: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "seeds": sorted(integer(row["seed"], "seed") for row in group),
            "n": len(group),
        }
        for metric in metrics:
            result[metric] = estimate(
                finite_number(row.get(metric), f"{dataset}.{model}.{metric}")
                for row in group
            )
        results.append(result)
    return results


def close_number(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)


def validate_final_summary(
    summary_rows: list[dict[str, Any]], final_estimates: list[dict[str, Any]], campaign: str
) -> None:
    final_summary = [row for row in summary_rows if row.get("campaign") == campaign]
    indexed: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in final_summary:
        if not isinstance(row, dict):
            raise ArtifactError("summary.json contains a non-object summary row")
        indexed[(str(row.get("dataset")), str(row.get("model")))].append(row)
    expected_keys = {(row["dataset"], row["model"]) for row in final_estimates}
    if set(indexed) != expected_keys or any(len(group) != 1 for group in indexed.values()):
        raise ArtifactError("Final summary cells disagree with the final run inventory")
    for result in final_estimates:
        key = (result["dataset"], result["model"])
        summary = indexed[key][0]
        if summary.get("runs") != result["n"] or summary.get("seeds") != result["seeds"]:
            raise ArtifactError(f"Summary run/seed count disagrees for {key!r}")
        for metric in ACCURACY_METRICS:
            computed = result[metric]
            for source_field, computed_field in (
                (f"{metric}_runs", "n"),
                (f"{metric}_mean", "mean"),
                (f"{metric}_std", "std"),
                (f"{metric}_ci95", "ci95_half_width"),
            ):
                source = summary.get(source_field)
                expected = computed[computed_field]
                if computed_field == "n":
                    equal = source == expected
                elif source is None or expected is None:
                    equal = source is None and expected is None
                else:
                    equal = close_number(source, expected)
                if not equal:
                    raise ArtifactError(
                        f"Summary field {source_field} disagrees for {key!r}"
                    )


def midranks(values: Mapping[str, float]) -> dict[str, float]:
    """Rank ascending values with exact-equality ties receiving their midrank."""
    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    ranks: dict[str, float] = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = ((index + 1) + end) / 2.0
        for model, _value in ordered[index:end]:
            ranks[model] = rank
        index = end
    return ranks


def build_average_ranks(forecasting_rows: list[dict[str, Any]]) -> dict[str, Any]:
    datasets = sorted({row["dataset"] for row in forecasting_rows})
    models = sorted({row["model"] for row in forecasting_rows})
    indexed = {(row["dataset"], row["model"]): row for row in forecasting_rows}
    missing = [
        (dataset, model)
        for dataset in datasets
        for model in models
        if (dataset, model) not in indexed
    ]
    if missing:
        raise ArtifactError(f"Average-rank panel is incomplete: {missing}")
    per_dataset: list[dict[str, Any]] = []
    totals = {model: {metric: [] for metric in ACCURACY_METRICS} for model in models}
    for dataset in datasets:
        metric_ranks: dict[str, dict[str, float]] = {}
        for metric in ACCURACY_METRICS:
            values = {
                model: float(indexed[(dataset, model)][metric]["mean"])
                for model in models
            }
            metric_ranks[metric] = midranks(values)
            for model in models:
                totals[model][metric].append(metric_ranks[metric][model])
        per_dataset.append(
            {
                "dataset": dataset,
                "ranks": {
                    model: {metric: metric_ranks[metric][model] for metric in ACCURACY_METRICS}
                    for model in models
                },
            }
        )
    rows: list[dict[str, Any]] = []
    for model in models:
        mse_rank = statistics.fmean(totals[model]["MSE"])
        mae_rank = statistics.fmean(totals[model]["MAE"])
        rows.append(
            {
                "model": model,
                "dataset_count": len(datasets),
                "MSE_average_rank": mse_rank,
                "MAE_average_rank": mae_rank,
                "overall_average_rank": statistics.fmean((mse_rank, mae_rank)),
            }
        )
    rows.sort(key=lambda row: (row["overall_average_rank"], row["model"]))
    return {
        "schema_version": 1,
        "policy": {
            "direction": "lower metric values receive better (smaller) ranks",
            "ties": "exactly equal full-precision means receive the midrank of occupied positions",
            "missing_cells": "refuse generation; no imputation or available-case ranking",
            "dataset_weighting": "equal weight per dataset",
            "metric_weighting": (
                "overall rank is the equal-weight mean of MSE and MAE average ranks"
            ),
        },
        "datasets": datasets,
        "models": models,
        "per_dataset": per_dataset,
        "rows": rows,
    }


def expected_beta_run_kind(beta: float) -> str:
    matches = [
        run_kind
        for run_kind, declared_beta in SOURCE_TRANSITION_RELIABILITY_RUN_KINDS.items()
        if declared_beta == beta
    ]
    if len(matches) != 1:
        raise ArtifactError(
            f"Beta {beta} has no unique frozen final reliability run kind"
        )
    return matches[0]


def validate_human_activity_trigger(row: dict[str, Any], location: str) -> None:
    if row.get("reliability_trigger_required") is not True:
        raise ArtifactError(f"HumanActivity trigger is not marked required at {location}")
    if row.get("reliability_trigger_verified") is not True:
        raise ArtifactError(
            f"HumanActivity trigger was not freshly verified by strict aggregation at {location}"
        )
    if row.get("reliability_trigger_outcome") != "run":
        raise ArtifactError(f"HumanActivity trigger outcome is not run at {location}")
    portable_path(
        row.get("reliability_trigger_record_path"),
        f"{location}.reliability_trigger_record_path",
    )
    for field in (
        "reliability_trigger_record_sha256",
        "reliability_trigger_predeclaration_sha256",
    ):
        if not is_sha256(row.get(field)):
            raise ArtifactError(f"Missing HumanActivity trigger hash at {location}.{field}")


def validate_reliability_reconciliation(
    reconciliation: dict[str, Any], beta_rows: list[dict[str, Any]]
) -> None:
    gate = reconciliation.get("reliability_gate")
    if not isinstance(gate, dict) or gate.get("ready") is not True:
        raise ArtifactError("Strict reconciliation reliability gate is missing or unready")
    if gate.get("issues") != []:
        raise ArtifactError("Strict reconciliation reliability gate retains issues")

    required = gate.get("required_USHCN_sweep")
    if not isinstance(required, dict):
        raise ArtifactError("USHCN reliability reconciliation is missing")
    ushcn_rows = [row for row in beta_rows if row["dataset"] == "USHCN"]
    ushcn_betas = sorted({float(row["beta"]) for row in ushcn_rows})
    ushcn_seeds = sorted({int(row["seed"]) for row in ushcn_rows})
    try:
        recorded_betas = [float(value) for value in required.get("betas", [])]
        recorded_seeds = [int(value) for value in required.get("seeds", [])]
    except (TypeError, ValueError) as exc:
        raise ArtifactError("USHCN reliability policy has invalid betas or seeds") from exc
    if (
        required.get("policy") != "unconditional"
        or required.get("dataset") != "USHCN"
        or required.get("model") != "DTAMI_C"
        or required.get("trigger_required") is not False
        or required.get("complete") is not True
        or recorded_betas != list(EXPECTED_BETAS)
        or recorded_betas != ushcn_betas
        or recorded_seeds != ushcn_seeds
        or required.get("expected_run_count") != len(ushcn_rows)
        or required.get("observed_run_count") != len(ushcn_rows)
    ):
        raise ArtifactError("USHCN beta rows disagree with strict reliability reconciliation")

    optional = gate.get("HumanActivity_optional_sweep")
    if not isinstance(optional, dict):
        raise ArtifactError("HumanActivity reliability reconciliation is missing")
    human_rows = [row for row in beta_rows if row["dataset"] == "HumanActivity"]
    if not human_rows:
        if (
            optional.get("rows_present") is not False
            or optional.get("observed_run_count") != 0
            or optional.get("all_freshly_verified") is not False
            or optional.get("status") != "absent"
            or any(
                optional.get(field) is not None
                for field in (
                    "record_path",
                    "record_sha256",
                    "predeclaration_sha256",
                    "outcome",
                )
            )
        ):
            raise ArtifactError(
                "Absent HumanActivity beta rows disagree with strict reconciliation"
            )
        return

    reference = human_rows[0]
    expected_signature = {
        "record_path": reference["reliability_trigger_record_path"],
        "record_sha256": reference["reliability_trigger_record_sha256"],
        "predeclaration_sha256": reference[
            "reliability_trigger_predeclaration_sha256"
        ],
        "outcome": "run",
    }
    if (
        optional.get("rows_present") is not True
        or optional.get("observed_run_count") != len(human_rows)
        or optional.get("all_freshly_verified") is not True
        or optional.get("status") != "verified"
        or any(optional.get(field) != value for field, value in expected_signature.items())
    ):
        raise ArtifactError(
            "HumanActivity trigger rows disagree with strict reliability reconciliation"
        )


def validate_beta_rows(
    runs: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
    reconciliation: dict[str, Any],
    source_transition_gate: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    beta_rows = [
        row
        for row in runs
        if row.get("campaign") == "reliability" and row.get("model") == "DTAMI_C"
    ]
    datasets = sorted({str(row.get("dataset")) for row in beta_rows})
    for required in REQUIRED_BETA_DATASETS:
        if required not in datasets:
            raise ArtifactError(f"Required audited beta sweep is missing for {required}")
    unexpected = set(datasets) - ALLOWED_BETA_DATASETS
    if unexpected:
        raise ArtifactError(f"Unexpected beta-sweep datasets: {sorted(unexpected)}")
    final_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in final_rows:
        if row["model"] == "DTAMI_C":
            final_by_dataset[str(row["dataset"])].append(row)
    identities: set[tuple[str, float, int]] = set()
    for index, row in enumerate(beta_rows):
        location = f"runs.beta[{index}]"
        if (
            row.get("run_status") != "complete"
            or row.get("status") != "ok"
            or row.get("integrity_status") != "ok"
            or row.get("integrity_issues") not in ([], "")
        ):
            raise ArtifactError(f"Beta row is not complete and valid at {location}")
        dataset = nonempty_string(row.get("dataset"), f"{location}.dataset")
        beta = finite_number(row.get("beta"), f"{location}.beta", minimum=0.0)
        if beta not in EXPECTED_BETAS:
            raise ArtifactError(f"Unexpected beta {beta} at {location}")
        if row.get("run_kind") != expected_beta_run_kind(beta):
            raise ArtifactError(f"Run kind does not encode beta at {location}")
        seed = integer(row.get("seed"), f"{location}.seed", minimum=0)
        identity = (dataset, beta, seed)
        if identity in identities:
            raise ArtifactError(f"Duplicate beta-sweep identity {identity!r}")
        identities.add(identity)
        validate_evidence_row(
            row,
            location,
            allow_snapshot_attested_missing_clean_source=(
                source_transition_gate is not None
                and row.get("source_transition_cohort")
                == SOURCE_TRANSITION_BETA_COHORT
            ),
        )
        for metric in BETA_DIAGNOSTIC_METRICS:
            finite_number(
                row.get(metric),
                f"{location}.{metric}",
                minimum=0.0,
            )
        validate_metric_row(row, location)
        if dataset == "HumanActivity":
            validate_human_activity_trigger(row, location)
        elif dataset == "USHCN":
            if (
                row.get("reliability_trigger_required") is not False
                or row.get("reliability_trigger_verified") is not False
                or any(
                    row.get(field)
                    for field in (
                        "reliability_trigger_record_path",
                        "reliability_trigger_record_sha256",
                        "reliability_trigger_predeclaration_sha256",
                        "reliability_trigger_outcome",
                    )
                )
            ):
                raise ArtifactError(f"USHCN beta row carries trigger evidence at {location}")
        if dataset not in final_by_dataset:
            raise ArtifactError(f"Beta dataset {dataset} has no final DTAMI-C cell")
        reference = final_by_dataset[dataset][0]
        comparison_fields = (
            "dependency_lock_sha256",
            "hardware",
            "software",
            *DATASET_SHA256_FIELDS,
        )
        recovered_source_attested = (
            source_transition_gate is not None
            and dataset == "USHCN"
            and row.get("source_transition_cohort")
            == SOURCE_TRANSITION_BETA_COHORT
        )
        if not recovered_source_attested:
            comparison_fields = ("source_tree_sha256", *comparison_fields)
        for field in comparison_fields:
            if compact_json(row.get(field)) != compact_json(reference.get(field)):
                raise ArtifactError(
                    f"Beta evidence field {field} disagrees with the final run for {dataset}"
                )

    expected_beta_set = set(EXPECTED_BETAS)
    for dataset in datasets:
        dataset_rows = [row for row in beta_rows if row["dataset"] == dataset]
        observed_betas = {float(row["beta"]) for row in dataset_rows}
        if observed_betas != expected_beta_set:
            raise ArtifactError(f"Incomplete beta coefficient set for {dataset}")
        final_seeds = {int(row["seed"]) for row in final_by_dataset[dataset]}
        for beta in EXPECTED_BETAS:
            group = [row for row in dataset_rows if float(row["beta"]) == beta]
            seeds = {int(row["seed"]) for row in group}
            if seeds != final_seeds:
                raise ArtifactError(
                    f"Beta {beta} seed set for {dataset} differs from final DTAMI-C"
                )
            uniform_value(group, "campaign_id", f"{dataset} beta={beta}")
            uniform_value(group, "campaign_config_sha256", f"{dataset} beta={beta}")
            uniform_value(group, "launch_record_path", f"{dataset} beta={beta}")
        if dataset == "HumanActivity":
            for field in (
                "reliability_trigger_record_path",
                "reliability_trigger_record_sha256",
                "reliability_trigger_predeclaration_sha256",
                "reliability_trigger_outcome",
                "reliability_trigger_verified",
            ):
                uniform_value(dataset_rows, field, "HumanActivity beta sweep")
    validate_reliability_reconciliation(reconciliation, beta_rows)
    return sorted(beta_rows, key=lambda row: (row["dataset"], float(row["beta"]), row["seed"]))


def build_beta_sensitivity(beta_rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in beta_rows:
        groups[(str(row["dataset"]), float(row["beta"]))].append(row)
    rows: list[dict[str, Any]] = []
    for (dataset, beta), group in sorted(groups.items()):
        trigger = None
        if dataset == "HumanActivity":
            trigger = {
                "verified_by_strict_aggregation": True,
                "record_path": group[0]["reliability_trigger_record_path"],
                "record_sha256": group[0]["reliability_trigger_record_sha256"],
                "predeclaration_sha256": group[0][
                    "reliability_trigger_predeclaration_sha256"
                ],
                "outcome": "run",
            }
        rows.append(
            {
                "dataset": dataset,
                "beta": beta,
                "seeds": sorted(int(row["seed"]) for row in group),
                "n": len(group),
                "MSE": estimate(float(row["MSE"]) for row in group),
                "basis_orthogonality_error": estimate(
                    float(row["basis_orthogonality_error"]) for row in group
                ),
                "normalized_composition_defect": estimate(
                    float(row["normalized_composition_defect"]) for row in group
                ),
                "MAE": estimate(float(row["MAE"]) for row in group),
                "campaign_id": group[0]["campaign_id"],
                "campaign_config_sha256": group[0]["campaign_config_sha256"],
                "human_activity_trigger": trigger,
            }
        )
    return {
        "schema_version": 2,
        "policy": {
            "campaign": "reliability",
            "model": "DTAMI_C",
            "required_datasets": list(REQUIRED_BETA_DATASETS),
            "optional_dataset": (
                "HumanActivity is included only when every row carries a uniform frozen "
                "trigger record that strict aggregation freshly verified with outcome=run"
            ),
            "reported_metrics": [
                *ACCURACY_METRICS,
                *BETA_DIAGNOSTIC_METRICS,
            ],
            "diagnostics": {
                "basis_orthogonality_error": "Frobenius norm of U^T U - I",
                "normalized_composition_defect": "relative Frobenius defect of T(0.37)T(0.61) versus T(0.98)",
            },
            "expected_betas": list(EXPECTED_BETAS),
            "seed_policy": (
                "each coefficient must use exactly the final DTAMI-C seed set for that dataset"
            ),
            "estimator": (
                "arithmetic mean, sample standard deviation, and Student-t 95% CI "
                "(singleton CI unavailable)"
            ),
        },
        "rows": rows,
    }


def not_applicable(reason: str) -> dict[str, Any]:
    return {
        "applicable": False,
        "reason": reason,
        "n": 0,
        "mean": None,
        "std": None,
        "ci95_half_width": None,
        "ci95_interval": None,
    }


def build_accuracy_cost(final_rows: list[dict[str, Any]], campaign: str) -> dict[str, Any]:
    rows = grouped_estimates(final_rows, (*ACCURACY_METRICS, *COST_METRICS))
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in final_rows:
        grouped[(str(row["dataset"]), str(row["model"]))].append(row)
    for result in rows:
        group = grouped[(result["dataset"], result["model"])]
        learned = group[0]["is_training"]
        result["total_parameters"] = int(group[0]["total_parameters"])
        result["trainable_parameters"] = int(group[0]["trainable_parameters"])
        if learned:
            result["training_ms_per_iteration"] = {
                "applicable": True,
                **estimate(float(row["training_ms_per_iteration"]) for row in group),
            }
            result["training_peak_allocated_memory"] = {
                "applicable": True,
                **estimate(
                    float(row["training_peak_allocated_memory"]) for row in group
                ),
            }
        else:
            reason = "deterministic model; no training phase"
            result["training_ms_per_iteration"] = not_applicable(reason)
            result["training_peak_allocated_memory"] = not_applicable(reason)
    return {
        "schema_version": 2,
        "campaign": campaign,
        "units": {
            "MSE": "dataset target units squared",
            "MAE": "dataset target units",
            "training_ms_per_iteration": "milliseconds per training iteration",
            "inference_ms_per_sample": "milliseconds per sample",
            "training_peak_allocated_memory": "bytes",
            "inference_peak_allocated_memory": "bytes",
            "peak_allocated_memory": "bytes",
            "total_parameters": "parameters",
            "trainable_parameters": "parameters",
        },
        "estimator": (
            "arithmetic mean, sample standard deviation, and Student-t 95% CI "
            "(singleton CI unavailable)"
        ),
        "rows": rows,
    }


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def plain_model_name(
    model: str, model_provenance: dict[str, Any] | None = None
) -> str:
    names = {
        "DTAMI_C": "DTAMI-C",
        "GRU_D": "GRU-D",
        "Latent_ODE": "Latent ODE",
        "LastObservation": "Last observation",
        "tPatchGNN": "t-PatchGNN",
    }
    if model == "DTAMI_C" and model_provenance is not None:
        if (
            not isinstance(model_provenance, dict)
            or model_provenance.get("canonical_model") != "DTAMI_C"
            or not isinstance(model_provenance.get("display_label"), str)
            or not model_provenance["display_label"]
        ):
            raise ArtifactError("DTAMI-C display provenance is invalid")
        return model_provenance["display_label"]
    return names.get(model, model.replace("_", " "))


def display_model(
    model: str, model_provenance: dict[str, Any] | None = None
) -> str:
    return latex_escape(plain_model_name(model, model_provenance))


def format_number(value: float, decimals: int = 4) -> str:
    value = float(value)
    absolute = abs(value)
    if value != 0.0 and (absolute < 10 ** (-decimals) or absolute >= 10000):
        return f"{value:.3e}"
    return f"{value:.{decimals}f}"


def mean_std(cell: dict[str, Any], decimals: int = 4) -> str:
    return f"{format_number(cell['mean'], decimals)} $\\pm$ {format_number(cell['std'], decimals)}"


def latex_table(
    *,
    caption: str,
    label: str,
    columns: str,
    header: str,
    rows: list[str],
    wide: bool = False,
    font_size: str = "small",
    tabcolsep: str | None = None,
) -> str:
    environment = "table*" if wide else "table"
    body = "\n".join(rows)
    spacing = (
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
        if tabcolsep is not None
        else ""
    )
    return (
        "% Generated from the frozen strict aggregate bundle; do not edit.\n"
        f"\\begin{{{environment}}}[t]\n"
        "\\centering\n"
        f"\\{font_size}\n"
        f"{spacing}"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{columns}}}\n"
        "\\toprule\n"
        f"{header} " + r"\\" + "\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\end{{{environment}}}\n"
    )


def render_forecasting(payload: dict[str, Any]) -> str:
    rows = [
        f"{latex_escape(row['dataset'])} & {display_model(row['model'], payload.get('model_provenance'))} & "
        f"{mean_std(row['MSE'])} & {format_ci(row['MSE'])} & "
        f"{mean_std(row['MAE'])} & {format_ci(row['MAE'])} & {row['n']} \\\\"
        for row in payload["rows"]
    ]
    return latex_table(
        caption=(
            "Final forecasting accuracy (mean $\\pm$ sample SD and Student-$t$ "
            "95\\% confidence interval across explicit seeds)."
        ),
        label="tab:asoc-forecasting",
        columns="llrrrrr",
        header="Dataset & Model & MSE & MSE 95\\% CI & MAE & MAE 95\\% CI & $n$",
        rows=rows,
        wide=True,
        font_size="scriptsize",
        tabcolsep="3pt",
    )


def format_ci(cell: dict[str, Any], decimals: int = 4) -> str:
    interval = cell["ci95_interval"]
    if interval is None:
        return "N/A"
    return (
        f"[{format_number(interval[0], decimals)}, "
        f"{format_number(interval[1], decimals)}]"
    )


def mean_std_ci_stack(cell: dict[str, Any], decimals: int = 4) -> str:
    return (
        r"\shortstack{" + mean_std(cell, decimals) + r"\\"
        r"{\scriptsize 95\% CI " + format_ci(cell, decimals) + "}}"
    )


def two_line_label_stack(value: str) -> str:
    """Align a label with the first line of a two-line metric cell."""
    return r"\shortstack{" + value + r"\\{\scriptsize \strut}}"


def render_ranks(payload: dict[str, Any]) -> str:
    rows = [
        f"{display_model(row['model'], payload.get('model_provenance'))} & {format_number(row['MSE_average_rank'], 2)} & "
        f"{format_number(row['MAE_average_rank'], 2)} & "
        f"{format_number(row['overall_average_rank'], 2)} \\\\"
        for row in payload["rows"]
    ]
    return latex_table(
        caption=(
            "Average ranks across datasets (lower is better; exact ties receive "
            "midranks; missing cells are forbidden)."
        ),
        label="tab:asoc-ranks",
        columns="lrrr",
        header="Model & MSE rank & MAE rank & Overall",
        rows=rows,
    )


def render_accuracy_cost(payload: dict[str, Any]) -> str:
    rows = []
    for row in payload["rows"]:
        inference_memory_mib = {
            "mean": row["inference_peak_allocated_memory"]["mean"]
            / (1024.0 * 1024.0),
            "std": row["inference_peak_allocated_memory"]["std"]
            / (1024.0 * 1024.0),
        }
        training = row["training_ms_per_iteration"]
        training_text = mean_std(training, 3) if training["applicable"] else "N/A"
        training_memory = row["training_peak_allocated_memory"]
        training_memory_text = "N/A"
        if training_memory["applicable"]:
            training_memory_text = mean_std(
                {
                    "mean": training_memory["mean"] / (1024.0 * 1024.0),
                    "std": training_memory["std"] / (1024.0 * 1024.0),
                },
                2,
            )
        parameters = (
            f"{row['total_parameters']}/{row['trainable_parameters']}"
        )
        rows.append(
            f"{latex_escape(row['dataset'])} & {display_model(row['model'], payload.get('model_provenance'))} & "
            f"{mean_std(row['MSE'])} & {mean_std(row['MAE'])} & "
            f"{training_text} & "
            f"{mean_std(row['inference_ms_per_sample'], 3)} & "
            f"{training_memory_text} & "
            f"{mean_std(inference_memory_mib, 2)} & {parameters} \\\\"
        )
    return latex_table(
        caption=(
            "Accuracy--cost summary (mean $\\pm$ sample SD; training is milliseconds "
            "per iteration, inference is milliseconds per sample, phase peak CUDA "
            "allocated memory is MiB, and parameters are total/trainable)."
        ),
        label="tab:asoc-accuracy-cost",
        columns="llrrrrrrr",
        header=(
            "Dataset & Model & MSE & MAE & Training & Inference & Train peak & "
            "Infer. peak & Parameters"
        ),
        rows=rows,
        wide=True,
    )


def format_parameter_count(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}k"
    return str(value)


def render_efficiency_figure(payload: dict[str, Any]) -> dict[str, bytes]:
    model_provenance = payload.get("model_provenance")
    learned = [
        row
        for row in payload["rows"]
        if row["training_ms_per_iteration"]["applicable"]
    ]
    if not learned:
        raise ArtifactError("Efficiency figure has no learned-model rows")
    datasets = sorted({str(row["dataset"]) for row in learned})
    models = sorted({str(row["model"]) for row in learned})
    memories = [
        float(row["training_peak_allocated_memory"]["mean"])
        for row in learned
    ]
    if min(memories) <= 0.0:
        raise ArtifactError(
            "Training peak memory must be positive for the efficiency figure"
        )

    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    if len(datasets) == 3:
        columns = 2
        row_count = 2
    else:
        columns = min(3, len(datasets))
        row_count = math.ceil(len(datasets) / columns)
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "dtami-c-asoc-efficiency-v1",
    }
    with matplotlib.rc_context(style):
        figure, grid = plt.subplots(
            row_count,
            columns,
            figsize=(5.2 * columns, 4.4 * row_count),
            squeeze=False,
            layout="constrained",
        )
        axes = list(grid.flat)
        palette = tuple(plt.get_cmap("tab10").colors)
        colors = {
            model: palette[index % len(palette)]
            for index, model in enumerate(models)
        }
        bubble_scale = 700.0 / max(memories)
        for dataset_index, dataset in enumerate(datasets):
            axis = axes[dataset_index]
            subset = sorted(
                (row for row in learned if row["dataset"] == dataset),
                key=lambda row: str(row["model"]),
            )
            for row in subset:
                model = str(row["model"])
                training_time = float(row["training_ms_per_iteration"]["mean"])
                mse = float(row["MSE"]["mean"])
                memory = float(row["training_peak_allocated_memory"]["mean"])
                if training_time <= 0.0:
                    raise ArtifactError(
                        f"Training time must be positive for {dataset}/{model}"
                    )
                half_width = row["MSE"]["ci95_half_width"]
                if half_width is not None:
                    axis.errorbar(
                        training_time,
                        mse,
                        yerr=float(half_width),
                        fmt="none",
                        ecolor=colors[model],
                        elinewidth=1.0,
                        capsize=2.5,
                        zorder=2,
                    )
                axis.scatter(
                    [training_time],
                    [mse],
                    s=[memory * bubble_scale],
                    c=[colors[model]],
                    alpha=0.72,
                    edgecolors="black",
                    linewidths=0.55,
                    zorder=3,
                )
            axis.set_title(dataset)
            axis.set_xscale("log")
            axis.set_xlabel("Training time (ms/iteration, log scale)")
            axis.set_ylabel("Test MSE")
            axis.grid(True, which="both", alpha=0.22, linewidth=0.6)
            axis.set_axisbelow(True)
        next_unused_axis = len(datasets)
        if len(datasets) == 3:
            parameter_axis = axes[next_unused_axis]
            parameter_axis.axis("off")
            parameter_axis.set_title("Trainable parameters", pad=12)
            parameter_lookup = {
                (str(row["model"]), str(row["dataset"])): int(
                    row["trainable_parameters"]
                )
                for row in learned
            }
            parameter_table = parameter_axis.table(
                cellText=[
                    [
                        format_parameter_count(parameter_lookup[(model, dataset)])
                        if (model, dataset) in parameter_lookup
                        else "N/A"
                        for dataset in datasets
                    ]
                    for model in models
                ],
                colLabels=datasets,
                rowLabels=[
                    plain_model_name(model, model_provenance) for model in models
                ],
                cellLoc="center",
                colLoc="center",
                rowLoc="right",
                loc="center",
                bbox=[0.23, 0.05, 0.74, 0.84],
            )
            parameter_table.auto_set_font_size(False)
            parameter_table.set_fontsize(8.5)
            for column_index in range(len(datasets)):
                parameter_table[(0, column_index)].get_text().set_weight("bold")
            for row_index, model in enumerate(models, start=1):
                row_label = parameter_table[(row_index, -1)]
                row_label.get_text().set_color(colors[model])
                row_label.get_text().set_weight("bold")
                row_label.set_facecolor((*colors[model], 0.10))
            next_unused_axis += 1
        for axis in axes[next_unused_axis:]:
            axis.set_visible(False)

        representatives = sorted(
            set((min(memories), statistics.median(memories), max(memories)))
        )
        handles = [
            axes[0].scatter(
                [],
                [],
                s=value * bubble_scale,
                facecolor="0.7",
                edgecolor="black",
                linewidth=0.5,
                alpha=0.72,
            )
            for value in representatives
        ]
        axes[0].legend(
            handles,
            [f"{value / (1024 ** 2):.1f}" for value in representatives],
            title="Training peak\nallocated (MiB)",
            loc="best",
            frameon=True,
            fontsize=8,
            title_fontsize=8,
        )
        figure_title = "Accuracy–efficiency trade-off (audited main runs)"
        metadata_title = "ASOC accuracy-efficiency trade-off"
        figure.suptitle(figure_title, fontsize=13)
        metadata = {
            "pdf": {
                "Creator": "DTAMI-C audited artifact generator",
                "Producer": "Matplotlib",
                "Title": metadata_title,
                "CreationDate": None,
                "ModDate": None,
            },
            "png": {
                "Software": "DTAMI-C audited artifact generator",
                "Title": metadata_title,
            },
            "svg": {
                "Creator": "DTAMI-C audited artifact generator",
                "Title": metadata_title,
                "Date": None,
            },
        }
        outputs: dict[str, bytes] = {}
        try:
            for output_format in ("pdf", "png", "svg"):
                stream = io.BytesIO()
                figure.savefig(
                    stream,
                    format=output_format,
                    dpi=220 if output_format == "png" else None,
                    bbox_inches="tight",
                    facecolor="white",
                    metadata=metadata[output_format],
                )
                outputs[f"efficiency_tradeoff.{output_format}"] = stream.getvalue()
        finally:
            plt.close(figure)
    return outputs


def render_beta(payload: dict[str, Any]) -> str:
    rows = [
        f"{two_line_label_stack(latex_escape(row['dataset']))} & "
        f"{two_line_label_stack(format_number(row['beta'], 1))} & "
        f"{mean_std_ci_stack(row['MSE'])} & "
        f"{mean_std_ci_stack(row['MAE'])} & "
        f"{mean_std_ci_stack(row['basis_orthogonality_error'])} & "
        f"{mean_std_ci_stack(row['normalized_composition_defect'])} & "
        f"{two_line_label_stack(str(row['n']))} \\\\"
        for row in payload["rows"]
    ]
    return latex_table(
        caption=(
            "Audited DTAMI-C Parseval-coefficient sensitivity (mean $\\pm$ sample "
            "SD and Student-$t$ 95\\% confidence interval across explicit seeds)."
        ),
        label="tab:asoc-beta",
        columns="lrrrrrr",
        header=(
            "Dataset & $\\beta$ & MSE & MAE & Basis error & "
            "Composition defect & $n$"
        ),
        rows=rows,
        wide=True,
        font_size="scriptsize",
        tabcolsep="2pt",
    )


def publication_failure_payload(source: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    issues = sorted(
        source["issues"],
        key=lambda item: (
            not bool(item.get("blocking")),
            str(item.get("code", "")),
            str(item.get("dataset", "")),
            str(item.get("model", "")),
            str(item.get("seed", "")),
        ),
    )
    return {
        "schema_version": 1,
        "source_file": "failure_inventory.json",
        "source_sha256": source_sha256,
        "ready_for_publication": True,
        "blocking_count": 0,
        "issue_count": len(issues),
        "counts_by_code": source["counts_by_code"],
        "issues": issues,
    }


def render_failures(payload: dict[str, Any]) -> str:
    blocking_counts: Counter[str] = Counter()
    nonblocking_counts: Counter[str] = Counter()
    for item in payload["issues"]:
        target = blocking_counts if item["blocking"] else nonblocking_counts
        target[str(item["code"])] += 1
    codes = sorted(set(blocking_counts) | set(nonblocking_counts))
    rows = [
        f"{latex_escape(code)} & {blocking_counts[code]} & {nonblocking_counts[code]} \\\\"
        for code in codes
    ]
    if not rows:
        rows = ["None & 0 & 0 \\\\"]
    return latex_table(
        caption="Audited failure inventory retained in the frozen result bundle.",
        label="tab:asoc-failures",
        columns="lrr",
        header="Issue code & Blocking & Non-blocking",
        rows=rows,
    )


def json_document(payload: dict[str, Any]) -> bytes:
    try:
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"Cannot serialize publication artifact: {exc}") from exc
    return text.encode("utf-8")


def load_and_validate_bundle(bundle_dir: Path) -> dict[str, Any]:
    files = {name: bundle_dir / name for name in REQUIRED_BUNDLE_FILES}
    for name, path in files.items():
        if not path.is_file() or path.is_symlink():
            raise ArtifactError(f"Required regular bundle file is missing: {name}")

    summary_payload = read_json(files["summary.json"])
    reconciliation = read_json(files["matrix_reconciliation.json"])
    failure_inventory = read_json(files["failure_inventory.json"])
    if summary_payload.get("reconciliation") != reconciliation:
        raise ArtifactError("The two matrix reconciliation records disagree")
    campaign = validate_reconciliation(reconciliation)
    validate_failure_inventory(failure_inventory)
    if failure_inventory.get("ready_for_publication") != reconciliation.get(
        "ready_for_publication"
    ):
        raise ArtifactError("Readiness flags disagree across gate files")

    schema = summary_payload.get("schema")
    if not isinstance(schema, dict) or schema.get("version") != 3:
        raise ArtifactError("Unsupported or missing aggregate schema version")
    run_fields = schema.get("run_fields")
    if (
        not isinstance(run_fields, list)
        or len(run_fields) != len(set(run_fields))
        or any(not isinstance(field, str) or not field for field in run_fields)
    ):
        raise ArtifactError("summary.json run_fields schema is invalid")
    runs = summary_payload.get("runs")
    summary_rows = summary_payload.get("summary")
    if not isinstance(runs, list) or any(not isinstance(row, dict) for row in runs):
        raise ArtifactError("summary.json runs must be a list of objects")
    if not isinstance(summary_rows, list) or any(
        not isinstance(row, dict) for row in summary_rows
    ):
        raise ArtifactError("summary.json summary must be a list of objects")
    provenance = summary_payload.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("include_preflight") is not False:
        raise ArtifactError("Strict publication bundle must exclude preflight summaries")

    run_csv_fields, run_csv_rows = read_csv(files["runs.csv"])
    validate_csv_copy(
        name="runs.csv",
        fields=run_csv_fields,
        csv_rows=run_csv_rows,
        json_rows=runs,
        expected_fields=run_fields,
    )
    summary_csv_fields, summary_csv_rows = read_csv(files["summary.csv"])
    validate_csv_copy(
        name="summary.csv",
        fields=summary_csv_fields,
        csv_rows=summary_csv_rows,
        json_rows=summary_rows,
    )

    run_counts = summary_payload.get("run_counts")
    if not isinstance(run_counts, dict) or run_counts.get("discovered") != len(runs):
        raise ArtifactError("Aggregate discovered-run count is inconsistent")
    source_transition_gate = validate_source_transition_gate(reconciliation, runs)
    final_rows = validate_final_rows(
        runs, reconciliation, campaign, source_transition_gate
    )
    publication_eligible = sum(
        row.get("run_status") == "complete"
        and row.get("status") == "ok"
        and row.get("integrity_status") == "ok"
        and row.get("campaign") == campaign
        for row in runs
    )
    if run_counts.get("publication_eligible") != publication_eligible:
        raise ArtifactError("Aggregate publication-eligible count is inconsistent")

    forecasting_rows = grouped_estimates(final_rows, ACCURACY_METRICS)
    validate_final_summary(summary_rows, forecasting_rows, campaign)
    beta_rows = validate_beta_rows(
        runs, final_rows, reconciliation, source_transition_gate
    )
    return {
        "files": files,
        "summary": summary_payload,
        "reconciliation": reconciliation,
        "failure_inventory": failure_inventory,
        "campaign": campaign,
        "source_transition_gate": source_transition_gate,
        "final_rows": final_rows,
        "forecasting_rows": forecasting_rows,
        "beta_rows": beta_rows,
    }


def render_artifacts(validated: dict[str, Any]) -> dict[str, bytes]:
    input_hashes = {
        name: sha256_file(path) for name, path in sorted(validated["files"].items())
    }
    model_provenance_bundle = build_dtami_c_model_provenance(
        validated["source_transition_gate"],
        validated["final_rows"],
        validated["beta_rows"],
    )
    main_provenance = (
        None if model_provenance_bundle is None else model_provenance_bundle["main_results"]
    )
    beta_provenance = (
        None if model_provenance_bundle is None else model_provenance_bundle["beta_sensitivity"]
    )
    forecasting = {
        "schema_version": 1,
        "campaign": validated["campaign"],
        "model_provenance": main_provenance,
        "estimator": {
            "center": "arithmetic mean",
            "spread": "sample standard deviation (ddof=1; singleton SD=0)",
            "n": "number of explicit run seeds; no imputation",
            "confidence_interval": (
                "two-sided 95% Student-t interval with df=n-1; tabulated critical "
                "values through df=30 and 1.96 thereafter; singleton CI unavailable"
            ),
        },
        "rows": validated["forecasting_rows"],
    }
    ranks = build_average_ranks(validated["forecasting_rows"])
    ranks["model_provenance"] = main_provenance
    accuracy_cost = build_accuracy_cost(validated["final_rows"], validated["campaign"])
    accuracy_cost["model_provenance"] = main_provenance
    beta = build_beta_sensitivity(validated["beta_rows"])
    beta["model_provenance"] = beta_provenance
    failures = publication_failure_payload(
        validated["failure_inventory"], input_hashes["failure_inventory.json"]
    )

    artifacts: dict[str, bytes] = {
        "forecasting_metrics.json": json_document(forecasting),
        "forecasting_metrics.tex": render_forecasting(forecasting).encode("utf-8"),
        "average_ranks.json": json_document(ranks),
        "average_ranks.tex": render_ranks(ranks).encode("utf-8"),
        "accuracy_cost.json": json_document(accuracy_cost),
        "accuracy_cost.tex": render_accuracy_cost(accuracy_cost).encode("utf-8"),
        "beta_sensitivity.json": json_document(beta),
        "beta_sensitivity.tex": render_beta(beta).encode("utf-8"),
        "failure_inventory.json": json_document(failures),
        "failure_inventory.tex": render_failures(failures).encode("utf-8"),
    }
    artifacts.update(render_efficiency_figure(accuracy_cost))
    manifest = {
        "schema_version": 1,
        "generator": "asoc/generate_publication_artifacts.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "source_bundle": {
            "required_files": list(REQUIRED_BUNDLE_FILES),
            "sha256": input_hashes,
        },
        "policies": {
            "publication_campaign": validated["campaign"],
            "average_rank": ranks["policy"],
            "expected_betas": list(EXPECTED_BETAS),
            "required_beta_datasets": list(REQUIRED_BETA_DATASETS),
            "model_provenance": model_provenance_bundle,
            "source_transition": (
                None
                if validated["source_transition_gate"] is None
                else {
                    "verified_by_strict_aggregation": True,
                    "transition_id": validated["source_transition_gate"][
                        "transition_id"
                    ],
                    "record_path": validated["source_transition_gate"]["record_path"],
                    "record_sha256": validated["source_transition_gate"][
                        "record_sha256"
                    ],
                    "payload_sha256": validated["source_transition_gate"][
                        "payload_sha256"
                    ],
                    "original_source_tree_sha256": validated["source_transition_gate"][
                        "original_source_tree_sha256"
                    ],
                    "from_source_tree_sha256": validated["source_transition_gate"][
                        "from_source_tree_sha256"
                    ],
                    "to_source_tree_sha256": validated["source_transition_gate"][
                        "to_source_tree_sha256"
                    ],
                    "pre_guard_model_sha256": validated["source_transition_gate"][
                        "pre_guard_model_sha256"
                    ],
                    "corrected_model_sha256": validated["source_transition_gate"][
                        "corrected_model_sha256"
                    ],
                    "post_recovery_source_manifest": validated[
                        "source_transition_gate"
                    ]["post_fix_source_manifest"],
                    "post_recovery_source_snapshot": validated[
                        "source_transition_gate"
                    ]["post_fix_source_snapshot"],
                    "recovery_plan": validated["source_transition_gate"][
                        "recovery_plan"
                    ],
                    "allowed_nonuniform_fields": ["source_tree_sha256"],
                    "active_cohort_counts": {
                        item["id"]: item["expected_run_count"]
                        for item in validated["source_transition_gate"]["active_cohorts"]
                    },
                    "superseded_cohort_counts": {
                        item["id"]: item["expected_run_count"]
                        for item in validated["source_transition_gate"][
                            "superseded_cohorts"
                        ]
                    },
                    "reliability_run_count": 20,
                }
            ),
        },
        "artifacts": {
            name: {"sha256": sha256_bytes(content), "bytes": len(content)}
            for name, content in sorted(artifacts.items())
        },
    }
    artifacts["publication_manifest.json"] = json_document(manifest)
    if set(artifacts) != set(OUTPUT_FILES):
        raise AssertionError("Internal output-file declaration is stale")
    return artifacts


def write_artifacts(output_dir: Path, artifacts: dict[str, bytes]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    allowed = set(OUTPUT_FILES) | {"README.md"}
    unexpected = sorted(
        path.name
        for path in output_dir.iterdir()
        if path.name not in allowed or path.is_symlink() or not path.is_file()
    )
    if unexpected:
        raise ArtifactError(
            f"Output directory contains unexpected entries; refusing stale mix: {unexpected}"
        )
    for name in sorted(artifacts):
        destination = output_dir / name
        temporary = output_dir / f".{name}.tmp"
        try:
            temporary.write_bytes(artifacts[name])
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()


def generate(bundle_dir: Path, output_dir: Path) -> tuple[str, ...]:
    try:
        if bundle_dir.resolve() == output_dir.resolve():
            raise ArtifactError("Bundle and publication output directories must differ")
    except OSError as exc:
        raise ArtifactError(f"Cannot resolve input/output paths: {exc}") from exc
    validated = load_and_validate_bundle(bundle_dir)
    artifacts = render_artifacts(validated)
    write_artifacts(output_dir, artifacts)
    return tuple(sorted(artifacts))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        written = generate(args.bundle_dir, args.output_dir)
    except ArtifactError as exc:
        print(f"publication artifact error: {exc}", file=sys.stderr)
        return 2
    print(
        f"Wrote {len(written)} deterministic publication artifacts to {args.output_dir}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

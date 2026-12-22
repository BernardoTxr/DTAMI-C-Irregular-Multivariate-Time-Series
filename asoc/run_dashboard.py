#!/usr/bin/env python3
"""Serve a small, read-only dashboard for ASOC campaign launch records.

The dashboard has no third-party dependencies and never starts, stops, or
modifies an experiment.  It derives the expected final and reliability
matrices from the frozen campaign files, summarizes atomic launch records, and
reads the active cell's run metadata for a more useful live status.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS_DIR = REPO_ROOT / "storage" / "asoc_launch_records"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "storage" / "results"
DEFAULT_CAMPAIGN_CONFIG = REPO_ROOT / "asoc" / "real_data_campaign.json"
DEFAULT_EXPERIMENT_MATRIX = REPO_ROOT / "asoc" / "experiment_matrix.json"
DEFAULT_WORKFLOW_STATUS = REPO_ROOT / "storage" / "asoc_campaign_status.json"

CELL_STATUSES = {"planned", "running", "completed", "failed", "interrupted"}
RECORD_STATUSES = {"running", "completed", "failed", "interrupted"}
WORKFLOW_STATUSES = {
    "not-started",
    "planned",
    "running",
    "completed",
    "failed",
    "interrupted",
}
MAX_JSON_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class DashboardPaths:
    repo_root: Path
    records_dir: Path
    results_root: Path
    campaign_config: Path
    experiment_matrix: Path
    workflow_status: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_text(value: Any, *, limit: int = 240) -> str | None:
    if value is None:
        return None
    text = str(value).replace("\x00", "").strip()
    if not text:
        return None
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _finite_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(float(value)) else None


def _read_json_object(path: Path, *, max_bytes: int = MAX_JSON_BYTES) -> dict[str, Any]:
    stat = path.stat()
    if stat.st_size > max_bytes:
        raise ValueError(f"file is larger than {max_bytes} bytes")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("top-level JSON value is not an object")
    return value


def _record_paths(records_dir: Path) -> list[Path]:
    """Return direct, non-symlink JSON children only."""
    if not records_dir.is_dir():
        return []
    return sorted(
        (
            path
            for path in records_dir.iterdir()
            if path.suffix == ".json" and path.is_file() and not path.is_symlink()
        ),
        key=lambda path: path.name,
    )


def _timestamp(value: Any) -> str | None:
    text = _safe_text(value, limit=80)
    if text is None:
        return None
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return text


def _mtime_timestamp(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def _relative_age_seconds(timestamp: str | None) -> int | None:
    if timestamp is None:
        return None
    try:
        moment = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return max(0, int((datetime.now(timezone.utc) - moment).total_seconds()))


def _status(value: Any, allowed: set[str], default: str = "unknown") -> str:
    text = _safe_text(value, limit=40)
    return text if text in allowed else default


def _contained_path(root: Path, candidate: Path) -> Path | None:
    try:
        resolved_root = root.resolve()
        resolved = candidate.resolve()
        resolved.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError):
        return None
    return resolved


def _live_metadata(
    cell: Mapping[str, Any], *, repo_root: Path, results_root: Path
) -> dict[str, Any] | None:
    """Read a curated view of the newest metadata under one cell's result root."""
    artifact_text = cell.get("artifact_root")
    if not isinstance(artifact_text, str) or not artifact_text:
        return None
    artifact_path = Path(artifact_text)
    if artifact_path.is_absolute():
        candidate = artifact_path
    else:
        candidate = repo_root / artifact_path
    artifact_root = _contained_path(results_root, candidate)
    if artifact_root is None or not artifact_root.is_dir():
        return None

    metadata_paths = []
    try:
        for path in artifact_root.rglob("run_metadata.json"):
            if path.is_symlink() or not path.is_file():
                continue
            if _contained_path(artifact_root, path) is not None:
                metadata_paths.append(path)
    except OSError:
        return None
    if not metadata_paths:
        return None
    try:
        newest = max(metadata_paths, key=lambda path: path.stat().st_mtime_ns)
        metadata = _read_json_object(newest)
        updated_at = _mtime_timestamp(newest)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None

    checkpoint = metadata.get("checkpoint_reload")
    checkpoint_status = (
        _safe_text(checkpoint.get("status"), limit=40)
        if isinstance(checkpoint, dict)
        else None
    )
    return {
        "run_status": _safe_text(metadata.get("run_status"), limit=80),
        "updated_at": updated_at,
        "age_seconds": _relative_age_seconds(updated_at),
        "stopping_epoch": _finite_number(metadata.get("stopping_epoch")),
        "validation_events": _finite_number(metadata.get("validation_events")),
        "latest_validation_loss": _finite_number(
            metadata.get("latest_validation_loss")
        ),
        "best_validation_loss": _finite_number(
            metadata.get("best_validation_loss")
        ),
        "trainable_parameters": _finite_number(
            metadata.get("trainable_parameters")
        ),
        "checkpoint_reload_status": checkpoint_status,
        "failure_type": _safe_text(metadata.get("failure_type"), limit=100),
    }


def _verification_details(cell: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    metrics: dict[str, Any] = {}
    errors: list[str] = []
    verification = cell.get("verification")
    if not isinstance(verification, dict):
        launch_error = _safe_text(cell.get("launch_error"), limit=160)
        if launch_error:
            errors.append(launch_error)
        return metrics, errors

    raw_errors = verification.get("errors")
    if isinstance(raw_errors, list):
        for raw_error in raw_errors[:4]:
            error = _safe_text(raw_error, limit=300)
            if error:
                errors.append(error)
    runs = verification.get("runs")
    if isinstance(runs, list):
        for run in runs:
            if not isinstance(run, dict) or not isinstance(run.get("metrics"), dict):
                continue
            for name in ("MSE", "MAE"):
                number = _finite_number(run["metrics"].get(name))
                if number is not None:
                    metrics[name] = number
            if metrics:
                break
    return metrics, errors


def _event_from_cell(
    cell: Mapping[str, Any],
    *,
    record: Mapping[str, Any],
    record_name: str,
    record_updated_at: str,
    repo_root: Path,
    results_root: Path,
) -> dict[str, Any]:
    status = _status(cell.get("status"), CELL_STATUSES)
    live = None
    if status == "running":
        live = _live_metadata(cell, repo_root=repo_root, results_root=results_root)
    metrics, errors = _verification_details(cell)
    if live and isinstance(live.get("run_status"), str):
        if live["run_status"].startswith("failed"):
            failure_type = live.get("failure_type") or live["run_status"]
            errors.insert(0, f"live runtime status: {failure_type}")
    started_at = _timestamp(cell.get("started_at"))
    completed_at = _timestamp(cell.get("completed_at"))
    activity_at = (
        (live or {}).get("updated_at")
        or completed_at
        or started_at
        or record_updated_at
    )
    return {
        "campaign_id": _safe_text(record.get("campaign_id"), limit=100),
        "run_kind": _safe_text(record.get("run_kind"), limit=100),
        "record": record_name,
        "model": _safe_text(cell.get("model"), limit=100),
        "dataset": _safe_text(cell.get("dataset"), limit=100),
        "seed": cell.get("seed") if isinstance(cell.get("seed"), int) else None,
        "role": _safe_text(cell.get("role"), limit=120),
        "status": status,
        "started_at": started_at,
        "completed_at": completed_at,
        "activity_at": activity_at,
        "age_seconds": _relative_age_seconds(activity_at),
        "exit_code": (
            cell.get("exit_code") if isinstance(cell.get("exit_code"), int) else None
        ),
        "metrics": metrics,
        "errors": errors,
        "live": live,
    }


def _counts(events: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts = {name: 0 for name in (*sorted(CELL_STATUSES), "unknown")}
    for event in events:
        status = str(event.get("status", "unknown"))
        counts[status if status in counts else "unknown"] += 1
    return counts


def _progress(counts: Mapping[str, int]) -> dict[str, Any]:
    total = sum(counts.values())
    terminal = sum(counts.get(name, 0) for name in ("completed", "failed", "interrupted"))
    return {
        "total": total,
        **counts,
        "terminal": terminal,
        "terminal_percent": round(100.0 * terminal / total, 1) if total else 0.0,
        "success_percent": (
            round(100.0 * counts.get("completed", 0) / total, 1) if total else 0.0
        ),
    }


def _summarize_record(
    record: Mapping[str, Any],
    *,
    path: Path,
    repo_root: Path,
    results_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    record_updated_at = _mtime_timestamp(path)
    cells = record.get("cells") if isinstance(record.get("cells"), list) else []
    events = [
        _event_from_cell(
            cell,
            record=record,
            record_name=path.name,
            record_updated_at=record_updated_at,
            repo_root=repo_root,
            results_root=results_root,
        )
        for cell in cells
        if isinstance(cell, dict)
    ]
    counts = _counts(events)
    latest = sorted(
        events, key=lambda event: str(event.get("activity_at") or ""), reverse=True
    )[:8]
    failures = [
        event
        for event in events
        if event["status"] in {"failed", "interrupted"}
        or str((event.get("live") or {}).get("run_status", "")).startswith("failed")
    ]
    return (
        {
            "record": path.name,
            "campaign": _safe_text(record.get("campaign"), limit=160),
            "campaign_id": _safe_text(record.get("campaign_id"), limit=100),
            "run_kind": _safe_text(record.get("run_kind"), limit=100),
            "status": _status(record.get("status"), RECORD_STATUSES),
            "started_at": _timestamp(record.get("started_at")),
            "completed_at": _timestamp(record.get("completed_at")),
            "updated_at": record_updated_at,
            "age_seconds": _relative_age_seconds(record_updated_at),
            "progress": _progress(counts),
            "latest_runs": latest,
            "failure_count": len(failures),
        },
        events,
    )


def _selection_values(value: Any) -> list[str]:
    values: list[str] = []
    if isinstance(value, str) and value:
        values.append(value)
    elif isinstance(value, list):
        for item in value:
            values.extend(_selection_values(item))
    elif isinstance(value, dict):
        for item in value.values():
            values.extend(_selection_values(item))
    return values


def _unique(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _expected_final_keys(config: Mapping[str, Any]) -> tuple[set[tuple[str, str, int]], dict[str, Any]]:
    issues: list[str] = []
    groups = config.get("model_groups")
    models_config = config.get("models")
    datasets_config = config.get("datasets")
    seeds = config.get("seeds")
    if not isinstance(groups, dict):
        groups = {}
        issues.append("campaign model_groups is missing")
    if not isinstance(models_config, dict):
        models_config = {}
        issues.append("campaign models is missing")
    if not isinstance(datasets_config, dict) or not datasets_config:
        datasets_config = {}
        issues.append("campaign datasets is missing")
    if not isinstance(seeds, list) or not seeds or any(not isinstance(seed, int) for seed in seeds):
        seeds = []
        issues.append("campaign seeds is missing or invalid")

    names: list[str] = []
    for group_name, group_value in groups.items():
        normalized = str(group_name).lower()
        if "candidate" in normalized or "preflight" in normalized:
            continue
        if isinstance(group_value, list):
            names.extend(item for item in group_value if isinstance(item, str) and item)

    candidate_groups = groups.get("candidates")
    selection_policy = config.get("candidate_selection_policy")
    current_selection = (
        selection_policy.get("current_selection")
        if isinstance(selection_policy, dict)
        else None
    )
    if isinstance(candidate_groups, dict) and any(
        isinstance(value, list) and value
        for key, value in candidate_groups.items()
        if key != "selection_status"
    ):
        selected = _selection_values(current_selection)
        if not selected:
            issues.append("fixed-pair feasibility attestation is not frozen")
        names.extend(selected)

    names = _unique(names)
    keys: set[tuple[str, str, int]] = set()
    for model_name in names:
        model = models_config.get(model_name)
        if not isinstance(model, dict) or not isinstance(model.get("train"), bool):
            issues.append(f"model {model_name!r} has no valid train flag")
            continue
        model_seeds = seeds if model["train"] else seeds[:1]
        for dataset_name in datasets_config:
            for seed in model_seeds:
                keys.add((model_name, str(dataset_name), seed))
    return keys, {
        "definition_complete": not issues,
        "models": names,
        "datasets": list(datasets_config),
        "seeds": seeds,
        "issues": issues,
    }


def _beta_token(value: Any) -> str | None:
    number = _finite_number(value)
    if number is None:
        return None
    return format(float(number), ".12g")


def _run_beta(record: Mapping[str, Any]) -> str | None:
    overrides = record.get("config_overrides")
    if isinstance(overrides, dict):
        beta = overrides.get("dtami_c_beta")
        if isinstance(beta, dict):
            token = _beta_token(beta.get("resolved"))
            if token is not None:
                return token
    run_kind = _safe_text(record.get("run_kind"), limit=100)
    marker = "beta_"
    if run_kind and marker in run_kind:
        raw = run_kind.rsplit(marker, 1)[1].replace("p", ".")
        try:
            return _beta_token(float(raw))
        except ValueError:
            return None
    return None


def _expected_reliability_keys(
    matrix: Mapping[str, Any],
) -> tuple[set[tuple[str, str, str, int]], dict[str, Any]]:
    issues: list[str] = []
    policy = matrix.get("reliability_policy")
    required = policy.get("required_sweep") if isinstance(policy, dict) else None
    if not isinstance(required, dict):
        return set(), {
            "definition_complete": False,
            "issues": ["required reliability sweep is not configured"],
        }
    model = required.get("model")
    dataset = required.get("dataset")
    betas = required.get("betas")
    seeds = required.get("seeds")
    if not isinstance(model, str) or not model:
        issues.append("required reliability model is invalid")
    if not isinstance(dataset, str) or not dataset:
        issues.append("required reliability dataset is invalid")
    if not isinstance(betas, list) or not betas:
        issues.append("required reliability betas are invalid")
        betas = []
    if not isinstance(seeds, list) or not seeds or any(not isinstance(seed, int) for seed in seeds):
        issues.append("required reliability seeds are invalid")
        seeds = []
    beta_tokens = [_beta_token(beta) for beta in betas]
    if any(token is None for token in beta_tokens):
        issues.append("required reliability betas contain a non-finite value")
    keys = {
        (model, dataset, token, seed)
        for token in beta_tokens
        if isinstance(model, str)
        and isinstance(dataset, str)
        and token is not None
        for seed in seeds
    }
    return keys, {
        "definition_complete": not issues,
        "model": model,
        "dataset": dataset,
        "betas": [token for token in beta_tokens if token is not None],
        "seeds": seeds,
        "issues": issues,
    }


def _latest_by_key(
    pairs: Iterable[tuple[tuple[Any, ...], dict[str, Any]]]
) -> tuple[dict[tuple[Any, ...], dict[str, Any]], int]:
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    duplicates = 0
    for key, event in pairs:
        if key in latest:
            duplicates += 1
            previous = latest[key]
            if str(previous.get("activity_at") or "") > str(event.get("activity_at") or ""):
                continue
        latest[key] = event
    return latest, duplicates


def _coverage(
    expected: set[tuple[Any, ...]],
    observed: Mapping[tuple[Any, ...], Mapping[str, Any]],
    *,
    definition: Mapping[str, Any],
    duplicates: int,
) -> dict[str, Any]:
    relevant = {key: event for key, event in observed.items() if key in expected}
    counts = _counts(relevant.values())
    missing = len(expected - set(relevant))
    unexpected = len(set(observed) - expected)
    counts["planned"] += missing
    progress = _progress(counts)
    progress.update(
        {
            "expected": len(expected),
            "observed": len(relevant),
            "missing": missing,
            "unexpected": unexpected,
            "duplicate_attempts": duplicates,
            "definition_complete": bool(definition.get("definition_complete")),
            "definition": dict(definition),
            "complete": bool(definition.get("definition_complete"))
            and bool(expected)
            and counts["completed"] == len(expected)
            and counts["failed"] == 0
            and counts["interrupted"] == 0,
        }
    )
    return progress


def _workflow_summary(path: Path, warnings: list[dict[str, str]]) -> dict[str, Any]:
    if not path.exists():
        return {"present": False, "status": "not-started", "steps": []}
    if path.is_symlink() or not path.is_file():
        warnings.append({"source": path.name, "message": "workflow status is not a regular file"})
        return {"present": False, "status": "not-started", "steps": []}
    try:
        value = _read_json_object(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        warnings.append({"source": path.name, "message": f"could not read workflow status: {error}"})
        return {"present": False, "status": "not-started", "steps": []}
    steps = []
    raw_steps = value.get("steps")
    if isinstance(raw_steps, list):
        for raw_step in raw_steps:
            if not isinstance(raw_step, dict):
                continue
            steps.append(
                {
                    "id": _safe_text(raw_step.get("id"), limit=80),
                    "label": _safe_text(raw_step.get("label"), limit=160),
                    "status": _status(
                        raw_step.get("status"), WORKFLOW_STATUSES, default="unknown"
                    ),
                    "started_at": _timestamp(raw_step.get("started_at")),
                    "completed_at": _timestamp(raw_step.get("completed_at")),
                    "exit_code": (
                        raw_step.get("exit_code")
                        if isinstance(raw_step.get("exit_code"), int)
                        else None
                    ),
                }
            )
    return {
        "present": True,
        "workflow": _safe_text(value.get("workflow"), limit=120),
        "status": _status(value.get("status"), WORKFLOW_STATUSES),
        "started_at": _timestamp(value.get("started_at")),
        "updated_at": _timestamp(value.get("updated_at")),
        "completed_at": _timestamp(value.get("completed_at")),
        "active_step": _safe_text(value.get("active_step"), limit=80),
        "steps": steps,
    }


def build_snapshot(paths: DashboardPaths, *, refresh_seconds: float = 5.0) -> dict[str, Any]:
    """Build one JSON-safe, read-only view of campaign progress."""
    warnings: list[dict[str, str]] = []
    campaigns: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for path in _record_paths(paths.records_dir):
        try:
            record = _read_json_object(path)
            summary, record_events = _summarize_record(
                record,
                path=path,
                repo_root=paths.repo_root,
                results_root=paths.results_root,
            )
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            warnings.append({"source": path.name, "message": f"ignored invalid launch record: {error}"})
            continue
        campaigns.append(summary)
        events.extend(record_events)
        records.append((record, summary))

    campaigns.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    events.sort(key=lambda item: str(item.get("activity_at") or ""), reverse=True)

    try:
        config = _read_json_object(paths.campaign_config)
        final_expected, final_definition = _expected_final_keys(config)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        final_expected = set()
        final_definition = {"definition_complete": False, "issues": [str(error)]}
        warnings.append({"source": paths.campaign_config.name, "message": f"could not derive final matrix: {error}"})

    try:
        matrix = _read_json_object(paths.experiment_matrix)
        reliability_expected, reliability_definition = _expected_reliability_keys(matrix)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        reliability_expected = set()
        reliability_definition = {"definition_complete": False, "issues": [str(error)]}
        warnings.append({"source": paths.experiment_matrix.name, "message": f"could not derive reliability matrix: {error}"})

    final_pairs = []
    for event in events:
        run_kind = str(event.get("run_kind") or "").lower()
        if not run_kind.startswith("final"):
            continue
        model, dataset, seed = event.get("model"), event.get("dataset"), event.get("seed")
        if isinstance(model, str) and isinstance(dataset, str) and isinstance(seed, int):
            final_pairs.append(((model, dataset, seed), event))
    final_observed, final_duplicates = _latest_by_key(final_pairs)

    reliability_pairs = []
    beta_by_record = {summary["record"]: _run_beta(record) for record, summary in records}
    for event in events:
        run_kind = str(event.get("run_kind") or "").lower()
        if "reliability" not in run_kind:
            continue
        beta = beta_by_record.get(event.get("record"))
        model, dataset, seed = event.get("model"), event.get("dataset"), event.get("seed")
        if (
            isinstance(model, str)
            and isinstance(dataset, str)
            and isinstance(seed, int)
            and beta is not None
        ):
            reliability_pairs.append(((model, dataset, beta, seed), event))
    reliability_observed, reliability_duplicates = _latest_by_key(reliability_pairs)

    event_counts = _counts(events)
    record_counts = {name: 0 for name in (*sorted(RECORD_STATUSES), "unknown")}
    for campaign in campaigns:
        status = campaign["status"]
        record_counts[status if status in record_counts else "unknown"] += 1

    failures = [
        event
        for event in events
        if event["status"] in {"failed", "interrupted"}
        or str((event.get("live") or {}).get("run_status", "")).startswith("failed")
    ]
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "refresh_seconds": refresh_seconds,
        "workflow": _workflow_summary(paths.workflow_status, warnings),
        "expected_campaign": {
            "main_final": _coverage(
                final_expected,
                final_observed,
                definition=final_definition,
                duplicates=final_duplicates,
            ),
            "required_reliability": _coverage(
                reliability_expected,
                reliability_observed,
                definition=reliability_definition,
                duplicates=reliability_duplicates,
            ),
        },
        "discovered": {
            "launch_records": len(campaigns),
            "record_statuses": record_counts,
            "cells": _progress(event_counts),
            "failure_count": len(failures),
        },
        "campaigns": campaigns,
        "latest_runs": events[:20],
        "failures": failures[:50],
        "warnings": warnings,
    }


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DTAMI-C run dashboard</title>
  <link rel="stylesheet" href="/style.css">
</head>
<body>
  <main>
    <header>
      <div><p class="eyebrow">READ-ONLY MONITOR</p><h1>DTAMI-C campaign</h1></div>
      <div id="connection" class="connection">Connecting…</div>
    </header>
    <section id="overview" class="overview" aria-live="polite"></section>
    <section><div class="section-title"><h2>Workflow</h2><span id="workflow-summary"></span></div><div id="workflow"></div></section>
    <section><div class="section-title"><h2>Launch records</h2><span>Newest first</span></div><div id="campaigns" class="campaigns"></div></section>
    <section><div class="section-title"><h2>Latest runs</h2><span id="latest-count"></span></div><div class="table-wrap"><table><thead><tr><th>Status</th><th>Model</th><th>Dataset</th><th>Seed</th><th>Stage</th><th>Metric</th><th>Last activity</th></tr></thead><tbody id="latest"></tbody></table></div></section>
    <section id="failure-section"><div class="section-title"><h2>Failures</h2><span id="failure-count"></span></div><div id="failures"></div></section>
    <section id="warning-section"><div class="section-title"><h2>Warnings</h2></div><div id="warnings"></div></section>
    <footer>This page can only read summarized campaign state. It cannot launch, stop, or modify runs.</footer>
  </main>
  <script src="/app.js" defer></script>
</body>
</html>
"""


STYLE_CSS = """:root{color-scheme:dark;--bg:#0a0d12;--panel:#121821;--panel2:#18212d;--line:#2a3748;--text:#ecf2f8;--muted:#94a3b8;--blue:#62a8ff;--green:#4ade80;--yellow:#fbbf24;--red:#fb7185;--violet:#c084fc;font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 85% -15%,#173151 0,transparent 34%),var(--bg);color:var(--text)}main{width:min(1200px,calc(100% - 28px));margin:0 auto;padding:30px 0 42px}header,.section-title,.campaign-head,.run-line{display:flex;align-items:center;justify-content:space-between;gap:16px}header{margin-bottom:22px}.eyebrow{margin:0 0 5px;color:var(--blue);font-size:.72rem;font-weight:800;letter-spacing:.16em}h1{margin:0;font-size:clamp(1.65rem,4vw,2.4rem);letter-spacing:-.04em}h2{font-size:1.05rem;margin:0}.connection{font-size:.82rem;color:var(--muted);padding:8px 12px;background:var(--panel);border:1px solid var(--line);border-radius:999px}.connection.ok{color:var(--green)}.connection.bad{color:var(--red)}section{margin-top:25px}.overview{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.card,.campaign,.message,.step{background:linear-gradient(145deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:14px}.card{padding:16px;min-height:145px}.card-label{color:var(--muted);font-size:.74rem;font-weight:750;letter-spacing:.08em;text-transform:uppercase}.big{font-size:1.75rem;font-weight:780;margin:8px 0 2px;letter-spacing:-.04em}.detail,.section-title span,.minor{color:var(--muted);font-size:.79rem;line-height:1.45}.bar{height:7px;margin:15px 0 10px;border-radius:999px;background:#263142;overflow:hidden}.bar>span{display:block;height:100%;background:linear-gradient(90deg,var(--blue),var(--violet));border-radius:inherit}.bar.complete>span{background:var(--green)}.bar.failed>span{background:var(--red)}.pill{display:inline-flex;align-items:center;gap:5px;border:1px solid var(--line);border-radius:999px;padding:4px 8px;font-size:.72rem;font-weight:750;text-transform:uppercase}.pill.completed{color:var(--green)}.pill.running{color:var(--blue)}.pill.failed,.pill.interrupted{color:var(--red)}.pill.planned{color:var(--yellow)}.pill.unknown{color:var(--muted)}.section-title{margin-bottom:10px}.campaigns{display:grid;gap:10px}.campaign{padding:14px 16px}.campaign-head{align-items:flex-start}.campaign h3{font-size:.94rem;margin:0 0 4px}.campaign-grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;margin-top:13px}.stat{background:#0d131b;border:1px solid #222e3d;border-radius:9px;padding:8px}.stat b{display:block;font-size:1rem}.stat span{font-size:.69rem;color:var(--muted);text-transform:uppercase}.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:14px;background:var(--panel)}table{width:100%;border-collapse:collapse;min-width:760px}th,td{text-align:left;padding:11px 13px;border-bottom:1px solid var(--line);font-size:.79rem}th{color:var(--muted);font-size:.68rem;letter-spacing:.07em;text-transform:uppercase}tbody tr:last-child td{border-bottom:0}.stage{max-width:220px;color:var(--muted)}.messages{display:grid;gap:8px}.message{padding:12px 14px;font-size:.8rem}.message.error{border-color:#713143}.message.warning{border-color:#705621}.message strong{display:block;margin-bottom:3px}.steps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.step{padding:12px}.step .pill{margin-top:8px}footer{color:var(--muted);font-size:.75rem;text-align:center;margin-top:30px}.empty{padding:18px;color:var(--muted);border:1px dashed var(--line);border-radius:12px;text-align:center}@media(max-width:900px){.overview{grid-template-columns:repeat(2,minmax(0,1fr))}.campaign-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.steps{grid-template-columns:1fr}}@media(max-width:520px){main{width:min(100% - 18px,1200px);padding-top:18px}header{align-items:flex-start;flex-direction:column}.overview{grid-template-columns:1fr}.campaign-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.campaign-head{flex-direction:column;gap:8px}}
"""


APP_JS = r"""const $=id=>document.getElementById(id);const esc=v=>String(v??'').replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));const pct=v=>Math.max(0,Math.min(100,Number(v)||0));const fmtAge=s=>{if(s==null)return '—';if(s<60)return `${s}s ago`;if(s<3600)return `${Math.floor(s/60)}m ago`;if(s<86400)return `${Math.floor(s/3600)}h ago`;return `${Math.floor(s/86400)}d ago`};const pill=s=>`<span class="pill ${esc(s)}">${esc(s)}</span>`;const n=v=>Number(v||0).toLocaleString();
function coverageCard(label,c){const issues=(c.definition?.issues||[]).join('; ');const state=c.complete?'complete':(c.failed||c.interrupted)?'failed':'';const headline=c.definition_complete?`${n(c.completed)} / ${n(c.expected)}`:'Definition incomplete';return `<article class="card"><div class="card-label">${esc(label)}</div><div class="big">${headline}</div><div class="detail">successful cells · ${n(c.running)} running · ${n(c.failed)} failed · ${n(c.missing)} not started</div><div class="bar ${state}"><span style="width:${pct(c.success_percent)}%"></span></div><div class="minor">${issues?esc(issues):`${c.success_percent}% successful · ${n(c.duplicate_attempts)} duplicate attempts`}</div></article>`}
function renderOverview(d){const discovered=d.discovered;const wf=d.workflow;$('overview').innerHTML=coverageCard('Main final panel',d.expected_campaign.main_final)+coverageCard('Required USHCN beta sweep',d.expected_campaign.required_reliability)+`<article class="card"><div class="card-label">Discovered records</div><div class="big">${n(discovered.launch_records)}</div><div class="detail">${n(discovered.cells.completed)} completed cells · ${n(discovered.cells.running)} running</div><div class="bar"><span style="width:${pct(discovered.cells.terminal_percent)}%"></span></div><div class="minor">${n(discovered.failure_count)} failures across records currently on disk</div></article>`+`<article class="card"><div class="card-label">Complete-campaign launcher</div><div class="big">${esc(wf.status)}</div><div class="detail">${wf.active_step?`active: ${esc(wf.active_step)}`:(wf.present?'no active step':'status file not created yet')}</div><div class="bar ${wf.status==='completed'?'complete':wf.status==='failed'?'failed':''}"><span style="width:${wf.status==='completed'?100:wf.status==='running'?50:0}%"></span></div><div class="minor">${wf.updated_at?`updated ${fmtAge(Math.max(0,Math.floor((Date.now()-Date.parse(wf.updated_at))/1000)))}`:'The dashboard still works from launch records.'}</div></article>`}
function renderWorkflow(w){$('workflow-summary').textContent=w.present?(w.workflow||'complete campaign'):'Awaiting launcher';if(!w.steps?.length){$('workflow').innerHTML='<div class="empty">No workflow status has been written. Expected-matrix coverage above remains authoritative.</div>';return}$('workflow').innerHTML=`<div class="steps">${w.steps.map(s=>`<article class="step"><strong>${esc(s.label||s.id||'step')}</strong><div>${pill(s.status)}</div><div class="minor">${s.exit_code==null?'':`exit ${s.exit_code} · `}${s.completed_at?'finished':s.started_at?'started':'waiting'}</div></article>`).join('')}</div>`}
function renderCampaigns(items){if(!items.length){$('campaigns').innerHTML='<div class="empty">No launch records yet.</div>';return}$('campaigns').innerHTML=items.map(c=>{const p=c.progress;return `<article class="campaign"><div class="campaign-head"><div><h3>${esc(c.run_kind||'unnamed run')} · ${esc(c.campaign_id||'unknown id')}</h3><div class="minor">${esc(c.record)} · updated ${fmtAge(c.age_seconds)}</div></div>${pill(c.status)}</div><div class="campaign-grid"><div class="stat"><b>${n(p.completed)}</b><span>completed</span></div><div class="stat"><b>${n(p.running)}</b><span>running</span></div><div class="stat"><b>${n(p.planned)}</b><span>planned</span></div><div class="stat"><b>${n(p.failed)}</b><span>failed</span></div><div class="stat"><b>${n(p.interrupted)}</b><span>interrupted</span></div><div class="stat"><b>${p.terminal_percent}%</b><span>terminal</span></div></div></article>`}).join('')}
function stage(e){const l=e.live||{};let s=l.run_status||e.status;if(l.stopping_epoch!=null)s+=` · epoch ${l.stopping_epoch}`;if(l.latest_validation_loss!=null)s+=` · val ${Number(l.latest_validation_loss).toPrecision(4)}`;return s}function metric(e){const m=e.metrics||{};if(m.MSE!=null)return `MSE ${Number(m.MSE).toPrecision(4)}`;if(m.MAE!=null)return `MAE ${Number(m.MAE).toPrecision(4)}`;return '—'}
function renderLatest(items){$('latest-count').textContent=`showing ${items.length}`;if(!items.length){$('latest').innerHTML='<tr><td colspan="7" class="minor">No run cells discovered.</td></tr>';return}$('latest').innerHTML=items.map(e=>`<tr><td>${pill(e.status)}</td><td>${esc(e.model||'—')}</td><td>${esc(e.dataset||'—')}</td><td>${esc(e.seed??'—')}</td><td class="stage">${esc(stage(e))}</td><td>${esc(metric(e))}</td><td>${fmtAge(e.age_seconds)}</td></tr>`).join('')}
function renderFailures(items){$('failure-count').textContent=`${items.length} shown`;$('failure-section').style.display=items.length?'block':'none';$('failures').innerHTML=`<div class="messages">${items.map(e=>`<article class="message error"><strong>${esc(e.model)} · ${esc(e.dataset)} · seed ${esc(e.seed??'—')}</strong>${esc((e.errors||[]).join(' · ')||`status: ${e.status}`)}</article>`).join('')}</div>`}
function renderWarnings(items){$('warning-section').style.display=items.length?'block':'none';$('warnings').innerHTML=`<div class="messages">${items.map(w=>`<article class="message warning"><strong>${esc(w.source)}</strong>${esc(w.message)}</article>`).join('')}</div>`}
let timer;async function refresh(){clearTimeout(timer);try{const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw new Error(`HTTP ${response.status}`);const d=await response.json();renderOverview(d);renderWorkflow(d.workflow);renderCampaigns(d.campaigns);renderLatest(d.latest_runs);renderFailures(d.failures);renderWarnings(d.warnings);$('connection').className='connection ok';$('connection').textContent=`Live · refreshed ${new Date(d.generated_at).toLocaleTimeString()}`;timer=setTimeout(refresh,Math.max(1,Number(d.refresh_seconds)||5)*1000)}catch(error){$('connection').className='connection bad';$('connection').textContent=`Disconnected · ${error.message}`;timer=setTimeout(refresh,5000)}}refresh();
"""


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        paths: DashboardPaths,
        refresh_seconds: float,
    ) -> None:
        super().__init__(server_address, DashboardHandler)
        self.paths = paths
        self.refresh_seconds = refresh_seconds


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardHTTPServer

    def _send(self, status: HTTPStatus, content_type: str, payload: bytes) -> None:
        self.send_response(status.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _json(self, status: HTTPStatus, value: Mapping[str, Any]) -> None:
        payload = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", payload)

    def _route(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", INDEX_HTML.encode())
        elif path == "/style.css":
            self._send(HTTPStatus.OK, "text/css; charset=utf-8", STYLE_CSS.encode())
        elif path == "/app.js":
            self._send(
                HTTPStatus.OK,
                "application/javascript; charset=utf-8",
                APP_JS.encode(),
            )
        elif path == "/healthz":
            self._json(HTTPStatus.OK, {"status": "ok", "generated_at": utc_now()})
        elif path == "/api/status":
            try:
                snapshot = build_snapshot(
                    self.server.paths,
                    refresh_seconds=self.server.refresh_seconds,
                )
            except Exception as error:  # defensive boundary for a long-lived monitor
                self._json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"status": "error", "message": type(error).__name__},
                )
                return
            self._json(HTTPStatus.OK, snapshot)
        else:
            self._json(HTTPStatus.NOT_FOUND, {"status": "not-found"})

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        self._route()

    def do_HEAD(self) -> None:  # noqa: N802 - stdlib handler API
        self._route()

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"status": "read-only"})

    def log_message(self, message: str, *args: object) -> None:
        print(
            f"[{self.log_date_time_string()}] {self.address_string()} " + message % args,
            file=sys.stderr,
        )


def bounded_port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def refresh_interval(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or not 1 <= seconds <= 3600:
        raise argparse.ArgumentTypeError("refresh interval must be between 1 and 3600 seconds")
    return seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("ASOC_DASHBOARD_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port",
        type=bounded_port,
        default=bounded_port(os.environ.get("ASOC_DASHBOARD_PORT", "8765")),
    )
    parser.add_argument(
        "--refresh-seconds",
        type=refresh_interval,
        default=refresh_interval(os.environ.get("ASOC_DASHBOARD_REFRESH", "5")),
    )
    parser.add_argument("--records-dir", type=Path, default=DEFAULT_RECORDS_DIR)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--campaign-config", type=Path, default=DEFAULT_CAMPAIGN_CONFIG)
    parser.add_argument("--experiment-matrix", type=Path, default=DEFAULT_EXPERIMENT_MATRIX)
    parser.add_argument("--workflow-status", type=Path, default=DEFAULT_WORKFLOW_STATUS)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Print one JSON snapshot instead of starting the HTTP server.",
    )
    return parser.parse_args()


def _absolute(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> int:
    args = parse_args()
    paths = DashboardPaths(
        repo_root=REPO_ROOT,
        records_dir=_absolute(args.records_dir),
        results_root=_absolute(args.results_root),
        campaign_config=_absolute(args.campaign_config),
        experiment_matrix=_absolute(args.experiment_matrix),
        workflow_status=_absolute(args.workflow_status),
    )
    if args.once:
        print(
            json.dumps(
                build_snapshot(paths, refresh_seconds=args.refresh_seconds),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 0

    server = DashboardHTTPServer((args.host, args.port), paths, args.refresh_seconds)
    bound_host, bound_port = server.server_address[:2]
    print(f"DTAMI-C dashboard: http://{bound_host}:{bound_port}", flush=True)
    print("Read-only; press Ctrl-C to stop the dashboard (experiments are unaffected).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Launch the auditable ASOC real-data baseline/preflight matrix.

Dry-run mode prints commands and does not touch datasets or write launch records.
Candidate configurations are retained for preflight; they are not an empirical
selection. Every final dry-run or launch requires the same audited, frozen
selection record used by strict aggregation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

try:
    from asoc.dataset_manifest import validate_dataset_manifest
except ModuleNotFoundError:  # direct execution: python asoc/run_real_data.py
    from dataset_manifest import validate_dataset_manifest

try:
    from asoc.continuation_plan import (
        ContinuationPlanError,
        verify_plan as verify_continuation_plan,
    )
except ModuleNotFoundError:  # direct execution: python asoc/run_real_data.py
    from continuation_plan import ContinuationPlanError, verify_plan as verify_continuation_plan

try:
    from asoc.environment_gate import (
        EnvironmentGateError,
        probe_target_cuda,
        validate_final_environment,
    )
except ModuleNotFoundError:  # direct execution: python asoc/run_real_data.py
    from environment_gate import (  # type: ignore[no-redef]
        EnvironmentGateError,
        probe_target_cuda,
        validate_final_environment,
    )

try:
    from asoc.selection_gate import (
        GateError as SelectionGateError,
        reject_test_metric_fields,
        resolve_portable,
        validate_evidence as validate_selection_evidence,
        verify_record as verify_selection_record,
    )
except ModuleNotFoundError:  # direct execution: python asoc/run_real_data.py
    from selection_gate import (  # type: ignore[no-redef]
        GateError as SelectionGateError,
        reject_test_metric_fields,
        resolve_portable,
        validate_evidence as validate_selection_evidence,
        verify_record as verify_selection_record,
    )

try:
    from asoc.reliability_gate import (
        GateError as ReliabilityGateError,
        verify_trigger as verify_reliability_trigger,
    )
except ModuleNotFoundError:  # direct execution: python asoc/run_real_data.py
    from reliability_gate import (  # type: ignore[no-redef]
        GateError as ReliabilityGateError,
        verify_trigger as verify_reliability_trigger,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "asoc" / "real_data_campaign.json"
DEFAULT_RECORD_DIR = REPO_ROOT / "storage" / "asoc_launch_records"
DEFAULT_SELECTION_RECORD = REPO_ROOT / "asoc" / "selection_record.json"
DEFAULT_SELECTION_EVIDENCE_DIR = (
    REPO_ROOT / "storage" / "asoc_selection_evidence"
)
DEFAULT_HUMAN_ACTIVITY_TRIGGER_RECORD = (
    REPO_ROOT / "asoc" / "human_activity_beta_trigger.json"
)
DEFAULT_DATASET_MANIFEST_DIR = (
    REPO_ROOT / "storage" / "asoc_dataset_manifests"
)
DATASET_PROVENANCE_FIELDS = (
    "dataset_manifest_path",
    "dataset_manifest_sha256",
    "dataset_raw_tree_sha256",
    "dataset_processed_tree_sha256",
    "dataset_loader_sha256",
    "split_sha256",
)
RUN_KIND_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SOURCE_EXTENSIONS = {
    ".cfg",
    ".cff",
    ".csv",
    ".ini",
    ".json",
    ".lock",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
SOURCE_FILENAMES = {".gitignore", ".python-version", "LICENSE", "NOTICE"}
SOURCE_EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "cache",
    "caches",
    "configs",
    "logs",
    "storage",
    "venv",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def nonnegative_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite non-negative number")
    return parsed


def resolve_python_executable(value: str | os.PathLike[str]) -> str:
    """Resolve ``--python`` once without dereferencing virtualenv symlinks."""
    value_text = os.fspath(value)
    if not value_text.strip():
        raise ValueError("--python must name an executable")
    expanded = os.path.expanduser(value_text)
    if os.path.isabs(expanded):
        candidate = os.path.abspath(expanded)
    elif os.sep in expanded or (os.altsep and os.altsep in expanded):
        candidate = os.path.abspath(expanded)
    else:
        discovered = shutil.which(expanded)
        if discovered is None:
            raise ValueError(f"--python executable was not found: {value_text!r}")
        candidate = os.path.abspath(discovered)
    path = Path(candidate)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"--python is not an executable file: {candidate}")
    return candidate


def final_execution_probe(
    config: dict[str, Any],
    *,
    run_kind: str,
    python_executable: str,
    dry_run: bool,
) -> dict[str, Any] | None:
    """Probe only actual final launches; dry and non-final runs stay GPU-free."""
    if dry_run or not run_kind.lower().startswith("final"):
        return None
    final_policy = config.get("final_execution")
    if (
        not isinstance(final_policy, dict)
        or final_policy.get("require_cuda") is not True
    ):
        raise ValueError("final_execution.require_cuda must be true")
    return probe_target_cuda(python_executable)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--group",
        choices=("mandatory", "candidates", "comparators", "proposed", "all"),
        default="mandatory",
    )
    parser.add_argument("--models", nargs="+", help="Optional subset of the group")
    parser.add_argument("--datasets", nargs="+", help="Optional dataset subset")
    parser.add_argument("--run-kind", default=os.environ.get("ASOC_RUN_KIND"))
    parser.add_argument(
        "--iterations",
        type=positive_int,
        default=(
            positive_int(os.environ["ASOC_ITR"])
            if "ASOC_ITR" in os.environ
            else None
        ),
    )
    parser.add_argument(
        "--train-epochs",
        type=positive_int,
        default=(
            positive_int(os.environ["ASOC_TRAIN_EPOCHS"])
            if "ASOC_TRAIN_EPOCHS" in os.environ
            else None
        ),
    )
    parser.add_argument(
        "--python", default=os.environ.get("ASOC_PYTHON", sys.executable)
    )
    parser.add_argument(
        "--dtami-c-beta",
        type=nonnegative_finite_float,
        help="Override the configured DTAMI-C beta for this audited campaign",
    )
    parser.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    parser.add_argument(
        "--selection-record", type=Path, default=DEFAULT_SELECTION_RECORD
    )
    parser.add_argument(
        "--selection-evidence-dir",
        type=Path,
        default=DEFAULT_SELECTION_EVIDENCE_DIR,
    )
    parser.add_argument(
        "--human-activity-trigger-record",
        type=Path,
        default=DEFAULT_HUMAN_ACTIVITY_TRIGGER_RECORD,
    )
    parser.add_argument(
        "--dataset-manifest-dir",
        type=Path,
        default=DEFAULT_DATASET_MANIFEST_DIR,
    )
    parser.add_argument(
        "--continuation-plan",
        type=Path,
        help="Frozen plan required for a failure-specific final candidate subset.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def candidate_names(config: dict[str, Any]) -> list[str]:
    groups = config["model_groups"]["candidates"]
    return [*groups["graph_or_patch"], *groups["continuous_time"]]


def current_selection(config: dict[str, Any]) -> list[str]:
    """Return and validate the frozen graph/patch and continuous-time pair."""
    selection = config["candidate_selection_policy"]["current_selection"]
    expected_keys = {"graph_or_patch", "continuous_time"}
    if not isinstance(selection, dict) or set(selection) != expected_keys:
        raise ValueError(
            "current_selection must contain exactly graph_or_patch and "
            "continuous_time"
        )

    groups = config["model_groups"]["candidates"]
    selected = []
    for category in ("graph_or_patch", "continuous_time"):
        model_name = selection[category]
        if model_name not in groups[category]:
            raise ValueError(
                f"current_selection.{category} must name a configured {category} "
                "candidate"
            )
        selected.append(model_name)
    return selected


def verified_final_selection(
    config: dict[str, Any],
    *,
    config_path: Path,
    record_path: Path,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[str], dict[str, Any]]:
    """Verify the frozen record and bind it to this exact campaign config."""
    try:
        record = verify_selection_record(record_path, repo_root)
    except SelectionGateError as error:
        raise ValueError(f"frozen selection record required: {error}") from error

    campaign_reference = record.get("source_configs", {}).get("campaign", {})
    try:
        referenced_config = resolve_portable(
            campaign_reference["path"], repo_root
        ).resolve()
    except (KeyError, SelectionGateError) as error:
        raise ValueError("selection record has no valid campaign reference") from error
    if referenced_config != config_path.resolve():
        raise ValueError(
            "selection record was frozen against a different campaign config"
        )

    configured_record = config.get("candidate_selection_policy", {}).get(
        "selection_record"
    )
    try:
        configured_path = resolve_portable(configured_record, repo_root).resolve()
    except SelectionGateError as error:
        raise ValueError(
            "candidate_selection_policy.selection_record is invalid"
        ) from error
    if configured_path != record_path.resolve():
        raise ValueError(
            "--selection-record does not match the campaign selection_record"
        )

    selected = current_selection(config)
    record_pair = record.get("selection", {})
    record_selected = [
        record_pair.get("graph_or_patch"),
        record_pair.get("continuous_time"),
    ]
    if selected != record_selected:
        raise ValueError(
            "candidate_selection_policy.current_selection and frozen selection "
            "record disagree"
        )
    return selected, record


def restrict_final_candidates(
    config: dict[str, Any],
    models: list[str],
    *,
    explicit_subset: bool,
    frozen_selection: list[str] | None = None,
    authorized_subset: list[str] | None = None,
) -> list[str]:
    """Restrict final candidates to all or an explicit subset of the frozen pair."""
    candidate_set = set(candidate_names(config))
    requested = [name for name in models if name in candidate_set]
    if not requested:
        return models

    if frozen_selection is None:
        raise ValueError("a verified frozen selection record is required")
    selected = current_selection(config)
    if selected != frozen_selection:
        raise ValueError(
            "candidate_selection_policy.current_selection and frozen selection "
            "record disagree"
        )
    if explicit_subset:
        if set(requested) == set(selected):
            final_candidates = requested
        elif (
            authorized_subset is not None
            and requested == authorized_subset
            and set(requested).issubset(selected)
        ):
            final_candidates = requested
        else:
            raise ValueError(
                "a partial final candidate subset requires its exact verified "
                "continuation plan"
            )
    else:
        final_candidates = selected
    return [name for name in models if name not in candidate_set] + final_candidates


def selected_names(config: dict[str, Any], args: argparse.Namespace) -> list[str]:
    mandatory = list(config["model_groups"]["mandatory"])
    candidates = candidate_names(config)
    proposed = list(config["model_groups"].get("proposed", []))
    comparators = [*mandatory, *candidates]
    available = {
        "mandatory": mandatory,
        "candidates": candidates,
        "comparators": comparators,
        "proposed": proposed,
        "all": [*comparators, *proposed],
    }[args.group]
    if not args.models:
        return available
    unknown = sorted(set(args.models) - set(available))
    if unknown:
        raise ValueError(
            f"models outside group {args.group!r}: {', '.join(unknown)}"
        )
    return [name for name in available if name in args.models]


def selected_datasets(
    config: dict[str, Any], args: argparse.Namespace
) -> list[str]:
    available = list(config["datasets"])
    if not args.datasets:
        return available
    unknown = sorted(set(args.datasets) - set(available))
    if unknown:
        raise ValueError(f"unknown datasets: {', '.join(unknown)}")
    return [name for name in available if name in args.datasets]


def append_arguments(command: list[str], arguments: dict[str, Any]) -> None:
    for name, value in arguments.items():
        if value is None:
            continue
        command.append(f"--{name}")
        if isinstance(value, list):
            command.extend(str(item) for item in value)
        else:
            command.append(str(int(value)) if isinstance(value, bool) else str(value))


def resolve_campaign_config(
    source_config: dict[str, Any], *, dtami_c_beta: float | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply finite, recorded campaign overrides without mutating the source."""
    resolved = copy.deepcopy(source_config)
    overrides: dict[str, Any] = {}
    if dtami_c_beta is None:
        return resolved, overrides

    try:
        common_args = resolved["models"]["DTAMI_C"]["common_args"]
        original = common_args["dtami_c_beta"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "--dtami-c-beta requires models.DTAMI_C.common_args.dtami_c_beta"
        ) from error
    common_args["dtami_c_beta"] = dtami_c_beta
    overrides["dtami_c_beta"] = {
        "path": "models.DTAMI_C.common_args.dtami_c_beta",
        "original": original,
        "resolved": dtami_c_beta,
        "source": "--dtami-c-beta",
    }
    return resolved, overrides


def resolved_config_sha256(config: dict[str, Any]) -> str:
    """Hash a canonical representation of the effective campaign config."""
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_command(
    *,
    python: str,
    config: dict[str, Any],
    model_name: str,
    dataset_name: str,
    run_kind: str,
    campaign_id: str,
    seed: int,
    train_epochs: int,
) -> list[str]:
    defaults = config["defaults"]
    dataset = config["datasets"][dataset_name]
    model = config["models"][model_name]
    is_training = int(model["train"])
    command = [python, "main.py"]
    append_arguments(
        command,
        {
            "is_training": is_training,
            "load_checkpoints_test": 1 if is_training else 0,
            "task_name": "short_term_forecast",
            "use_multi_gpu": defaults["use_multi_gpu"],
            "dataset_root_path": dataset["dataset_root_path"],
            "model_id": (
                f"{model_name}_asoc_{run_kind}_{campaign_id}_seed{seed}"
            ),
            "model_name": model_name,
            "dataset_name": dataset_name,
            "dataset_id": dataset_name,
            "features": defaults["features"],
            "missing_rate": defaults["missing_rate"],
            "collate_fn": dataset["collate_fn"],
            "seq_len": dataset["context_length"],
            "pred_len": dataset["prediction_length"],
            "enc_in": dataset["variables"],
            "dec_in": dataset["variables"],
            "c_out": dataset["variables"],
            "train_epochs": train_epochs,
            "patience": defaults["patience"],
            "val_interval": defaults["validation_interval"],
            "seed": seed,
            "itr": 1,
            "batch_size": dataset["batch_size"],
        },
    )
    model_arguments = {
        **model.get("common_args", {}),
        **model.get("dataset_args", {}).get(dataset_name, {}),
    }
    append_arguments(command, model_arguments)
    return command


def git_state() -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "working_tree_dirty": bool(status.stdout.strip()),
    }


def source_tree_fingerprint(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Hash public source/config contents without relying on Git history."""
    included: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in SOURCE_EXCLUDED_PARTS for part in relative.parts):
            continue
        if relative.parts[:2] == ("asoc", "results"):
            continue
        if path.name not in SOURCE_FILENAMES and path.suffix not in SOURCE_EXTENSIONS:
            continue
        included.append(relative)

    digest = hashlib.sha256()
    for relative in sorted(included, key=lambda item: item.as_posix()):
        content_digest = hashlib.sha256((root / relative).read_bytes()).digest()
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(content_digest)
        digest.update(b"\n")

    return {
        "sha256": digest.hexdigest(),
        "file_count": len(included),
        "algorithm": "SHA-256 over sorted POSIX path, NUL, SHA-256(file), LF",
        "scope": "public source/config files",
        "excluded": [
            ".git",
            "storage",
            "logs",
            "configs (runtime-generated)",
            "caches and virtual environments",
            "asoc/results",
        ],
    }


def save_record(path: Path, record: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def selected_seeds(config: dict[str, Any], iterations: int) -> list[int]:
    """Resolve an iteration count to the predeclared seed prefix."""
    seeds = config.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("config.seeds must be a non-empty list of unique integers")
    if iterations > len(seeds):
        raise ValueError(
            f"requested {iterations} iterations but only {len(seeds)} seeds are frozen"
        )
    return seeds[:iterations]


def result_root_for_cell(
    config: dict[str, Any],
    *,
    model_name: str,
    dataset_name: str,
    run_kind: str,
    campaign_id: str,
    seed: int,
    results_root: Path | None = None,
) -> Path:
    """Return the directory above timestamped output folders for one cell."""
    dataset = config["datasets"][dataset_name]
    model_id = f"{model_name}_asoc_{run_kind}_{campaign_id}_seed{seed}"
    root = results_root or (REPO_ROOT / "storage" / "results")
    return (
        root
        / dataset_name
        / dataset_name
        / model_name
        / model_id
        / f"{dataset['context_length']}_{dataset['prediction_length']}"
    )


def _portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _run_signature(run_dir: Path) -> tuple[tuple[str, int, int], ...]:
    entries = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        entries.append(
            (path.relative_to(run_dir).as_posix(), stat.st_size, stat.st_mtime_ns)
        )
    return tuple(entries)


def snapshot_run_directories(root: Path) -> dict[Path, tuple]:
    """Snapshot auditable run directories without reading large checkpoints."""
    if not root.is_dir():
        return {}
    return {
        config_path.parent: _run_signature(config_path.parent)
        for config_path in sorted(root.rglob("configs.yaml"))
    }


def changed_run_directories(
    root: Path, before: dict[Path, tuple]
) -> list[Path]:
    after = snapshot_run_directories(root)
    return sorted(
        run_dir
        for run_dir, signature in after.items()
        if before.get(run_dir) != signature
    )


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_repo_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve(strict=True).relative_to(
            repo_root.resolve(strict=True)
        ).as_posix()
    except (OSError, ValueError) as error:
        raise ValueError(f"artifact must exist inside the repository: {path}") from error


def selection_record_provenance(
    record_path: Path,
    record: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Return the immutable selection reference stamped into final runs."""
    integrity = record.get("integrity", {})
    pair = record.get("selection", {})
    return {
        "path": _portable_repo_path(record_path, repo_root),
        "sha256": _sha256_file(record_path),
        "payload_sha256": integrity.get("payload_sha256"),
        "selection": {
            "graph_or_patch": pair.get("graph_or_patch"),
            "continuous_time": pair.get("continuous_time"),
        },
    }


def reliability_trigger_provenance(
    record_path: Path,
    record: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Return the verified Human Activity trigger reference for a run."""
    return {
        "required": True,
        "reason": "HumanActivity DTAMI-C beta/reliability run",
        "verified": True,
        "record_path": _portable_repo_path(record_path, repo_root),
        "record_sha256": _sha256_file(record_path),
        "predeclaration_sha256": record.get("integrity", {}).get(
            "predeclaration_sha256"
        ),
        "outcome": (record.get("decision") or {}).get("outcome"),
    }


def reliability_trigger_required(
    *, dataset_name: str, run_kind: str, dtami_c_beta: float | None
) -> bool:
    """Identify the optional Human Activity reliability/beta campaign."""
    lowered = run_kind.lower()
    return dataset_name == "HumanActivity" and (
        dtami_c_beta is not None or "reliability" in lowered or "beta" in lowered
    )


def no_reliability_trigger(*, dataset_name: str, run_kind: str) -> dict[str, Any]:
    """Make the absence of a trigger requirement explicit and auditable."""
    is_reliability = "reliability" in run_kind.lower() or "beta" in run_kind.lower()
    reason = (
        "not_required_for_USHCN"
        if dataset_name == "USHCN" and is_reliability
        else "not_a_HumanActivity_reliability_or_beta_run"
    )
    return {
        "required": False,
        "reason": reason,
        "verified": False,
        "record_path": None,
        "record_sha256": None,
        "predeclaration_sha256": None,
        "outcome": None,
    }


def reliability_trigger_metadata(gate: dict[str, Any]) -> dict[str, Any]:
    """Flatten the trigger attestation into per-run publication provenance."""
    return {
        "reliability_trigger_required": gate["required"],
        "reliability_trigger_record_path": gate["record_path"],
        "reliability_trigger_record_sha256": gate["record_sha256"],
        "reliability_trigger_predeclaration_sha256": gate[
            "predeclaration_sha256"
        ],
        "reliability_trigger_outcome": gate["outcome"],
        "reliability_trigger_verified": gate["verified"],
    }


def _candidate_category(config: dict[str, Any], model: str) -> str | None:
    groups = config["model_groups"]["candidates"]
    for category in ("graph_or_patch", "continuous_time"):
        if model in groups[category]:
            return category
    return None


def _generic_failure_reason(cell: dict[str, Any]) -> str | None:
    if cell.get("status") == "completed":
        return None
    if cell.get("status") == "interrupted":
        return "launch_interrupted"
    if cell.get("launch_error"):
        return "launch_error"
    if cell.get("exit_code") not in (0, None):
        return "process_exit_nonzero"
    return "artifact_verification_failed"


def build_candidate_selection_evidence(
    record: dict[str, Any],
    *,
    record_path: Path,
    config: dict[str, Any],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build a finalized preflight view containing no test-result fields."""
    if record.get("status") not in {"completed", "failed", "interrupted"}:
        raise ValueError("launch record must be finalized before evidence emission")
    if not record.get("completed_at"):
        raise ValueError("finalized launch record is missing completed_at")

    attempts: list[dict[str, Any]] = []
    for cell in record.get("cells", []):
        category = _candidate_category(config, cell.get("model"))
        if category is None or "started_at" not in cell:
            continue
        if cell.get("status") not in {"completed", "failed", "interrupted"}:
            raise ValueError("an attempted candidate cell has no final status")

        metadata: dict[str, Any] = {}
        metadata_reference: dict[str, str] | None = None
        verification_runs = cell.get("verification", {}).get("runs", [])
        if isinstance(verification_runs, list) and len(verification_runs) == 1:
            run_path = verification_runs[0].get("run_dir")
            if isinstance(run_path, str):
                run_dir = (repo_root / run_path).resolve()
                try:
                    run_dir.relative_to(repo_root.resolve())
                except ValueError as error:
                    raise ValueError("candidate run directory escapes repository") from error
                metadata_path = run_dir / "run_metadata.json"
                if metadata_path.is_file():
                    try:
                        loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        loaded = {}
                    if isinstance(loaded, dict):
                        metadata = loaded
                        metadata_reference = {
                            "path": _portable_repo_path(metadata_path, repo_root),
                            "sha256": _sha256_file(metadata_path),
                        }

        best_validation_loss = metadata.get("best_validation_loss")
        if not _finite_number(best_validation_loss):
            best_validation_loss = None
        checkpoint_reload = metadata.get("checkpoint_reload")
        if isinstance(checkpoint_reload, dict):
            checkpoint_reload = {
                key: checkpoint_reload.get(key)
                for key in (
                    "required",
                    "status",
                    "succeeded",
                    "strict",
                    "source",
                    "format",
                    "missing_keys",
                    "unexpected_keys",
                )
            }
        else:
            checkpoint_reload = {
                "required": True,
                "status": "not_observed",
                "succeeded": False,
                "strict": False,
                "source": None,
                "format": None,
                "missing_keys": [],
                "unexpected_keys": [],
            }

        attempts.append(
            {
                "attempt_id": (
                    f"{record['campaign_id']}:{cell['model']}:{cell['dataset']}:"
                    f"seed{cell['seed']}"
                ),
                "model": cell["model"],
                "category": category,
                "dataset": cell["dataset"],
                "seed": cell["seed"],
                "attempted": True,
                "process_exit_code": cell.get("exit_code"),
                "status": cell["status"],
                "best_validation_loss": best_validation_loss,
                "checkpoint_reload": checkpoint_reload,
                "run_metadata": metadata_reference,
                "failure_reason": _generic_failure_reason(cell),
            }
        )

    if not attempts:
        raise ValueError("candidate preflight produced no attempted candidate cells")
    evidence = {
        "schema_version": 1,
        "kind": "asoc-candidate-preflight-selection-evidence",
        "campaign_id": record["campaign_id"],
        "run_kind": record["run_kind"],
        "source_launch_record": {
            "path": _portable_repo_path(record_path, repo_root),
            "sha256": _sha256_file(record_path),
        },
        "attempts": attempts,
    }
    reject_test_metric_fields(evidence)
    return evidence


def emit_candidate_selection_evidence(
    record: dict[str, Any],
    *,
    record_path: Path,
    config: dict[str, Any],
    output_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Write exactly one test-blind feasibility file after record finalization."""
    evidence = build_candidate_selection_evidence(
        record,
        record_path=record_path,
        config=config,
        repo_root=repo_root,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"{record['campaign_id']}_{record['run_kind']}_selection_evidence.json"
    )
    if output_path.exists():
        raise ValueError(f"refusing to overwrite selection evidence: {output_path}")
    save_record(output_path, evidence)
    validate_selection_evidence(output_path, repo_root)
    return output_path


def validate_post_run_artifacts(
    run_dirs: list[Path],
    *,
    model_name: str,
    dataset_name: str,
    run_kind: str,
    campaign_id: str,
    seed: int,
    checkpoint_required: bool,
    dataset_provenance: dict[str, Any] | None = None,
    reliability_trigger_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate the artifacts needed to count a launched cell as complete."""
    expected_model_id = (
        f"{model_name}_asoc_{run_kind}_{campaign_id}_seed{seed}"
    )
    verification: dict[str, Any] = {
        "status": "failed",
        "expected_runs": 1,
        "observed_runs": len(run_dirs),
        "checkpoint_required": checkpoint_required,
        "errors": [],
        "runs": [],
    }
    if len(run_dirs) != 1:
        verification["errors"].append(
            f"expected exactly 1 changed run directory, found {len(run_dirs)}"
        )

    for run_dir in run_dirs:
        run_path = _portable_path(run_dir)
        run_errors: list[str] = []
        run_details: dict[str, Any] = {
            "run_dir": run_path,
            "errors": run_errors,
        }

        config_path = run_dir / "configs.yaml"
        try:
            run_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if not isinstance(run_config, dict):
                raise TypeError("configuration is not a mapping")
        except (OSError, TypeError, yaml.YAMLError) as error:
            run_config = {}
            run_errors.append(f"invalid configs.yaml: {error}")

        expected_config = {
            "model_name": model_name,
            "model_id": expected_model_id,
            "dataset_name": dataset_name,
            "dataset_id": dataset_name,
            "seed": seed,
            "itr": 1,
            "itr_i": 0,
        }
        for key, expected in expected_config.items():
            if run_config.get(key) != expected:
                run_errors.append(
                    f"configs.yaml {key}={run_config.get(key)!r}; expected {expected!r}"
                )
        run_details["seed"] = run_config.get("seed")

        metadata_path = run_dir / "run_metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise TypeError("metadata is not an object")
        except (json.JSONDecodeError, OSError, TypeError) as error:
            metadata = {}
            run_errors.append(f"invalid run_metadata.json: {error}")

        if run_kind.lower().startswith("final"):
            try:
                validated_environment = validate_final_environment(
                    metadata, repo_root=REPO_ROOT
                )
            except EnvironmentGateError as error:
                run_errors.append(f"final environment gate failed: {error}")
            else:
                payload = json.dumps(
                    validated_environment,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
                run_details["environment_sha256"] = hashlib.sha256(
                    payload
                ).hexdigest()

        if dataset_provenance:
            for field in DATASET_PROVENANCE_FIELDS:
                expected = dataset_provenance.get(field)
                actual = metadata.get(field)
                if actual != expected:
                    run_errors.append(
                        f"run_metadata.json {field}={actual!r}; "
                        f"expected {expected!r}"
                    )

        if reliability_trigger_gate is not None:
            for field, expected in reliability_trigger_metadata(
                reliability_trigger_gate
            ).items():
                actual = metadata.get(field)
                if actual != expected:
                    run_errors.append(
                        f"run_metadata.json {field}={actual!r}; "
                        f"expected {expected!r}"
                    )

        run_details["run_status"] = metadata.get("run_status")
        if metadata.get("run_status") != "complete":
            run_errors.append(
                f"run_status={metadata.get('run_status')!r}; expected 'complete'"
            )

        checkpoint_reload = metadata.get("checkpoint_reload")
        run_details["checkpoint_reload"] = checkpoint_reload
        if not isinstance(checkpoint_reload, dict):
            run_errors.append("checkpoint_reload metadata is missing or invalid")
        elif checkpoint_required:
            if checkpoint_reload.get("required") is not True:
                run_errors.append("checkpoint reload was not marked required")
            if checkpoint_reload.get("status") != "succeeded":
                run_errors.append("checkpoint reload did not succeed")
            if checkpoint_reload.get("succeeded") is not True:
                run_errors.append("checkpoint reload success flag is not true")
            if checkpoint_reload.get("strict") is not True:
                run_errors.append("checkpoint reload was not strict")
            if checkpoint_reload.get("missing_keys") != []:
                run_errors.append("checkpoint reload has missing keys")
            if checkpoint_reload.get("unexpected_keys") != []:
                run_errors.append("checkpoint reload has unexpected keys")

            checkpoint_format = checkpoint_reload.get("format")
            checkpoint_source = checkpoint_reload.get("source")
            if checkpoint_format == "pytorch_model.bin":
                if not isinstance(checkpoint_source, str) or not (
                    run_dir / checkpoint_source
                ).is_file():
                    run_errors.append("reloaded checkpoint file is missing")
            elif checkpoint_format == "sharded":
                shard_files = [
                    *run_dir.glob("*.index.json"),
                    *run_dir.glob("pytorch_model-*.bin"),
                    *run_dir.glob("model-*.safetensors"),
                ]
                if not shard_files:
                    run_errors.append("reloaded sharded checkpoint files are missing")
            else:
                run_errors.append(f"unknown checkpoint format {checkpoint_format!r}")
        else:
            expected_no_checkpoint = {
                "required": False,
                "status": "not_required",
                "succeeded": None,
                "strict": None,
                "source": None,
                "format": None,
                "missing_keys": [],
                "unexpected_keys": [],
            }
            if isinstance(checkpoint_reload, dict):
                for key, expected in expected_no_checkpoint.items():
                    if checkpoint_reload.get(key) != expected:
                        run_errors.append(
                            f"checkpoint_reload.{key}="
                            f"{checkpoint_reload.get(key)!r}; expected {expected!r}"
                        )

        metric_files = sorted(run_dir.glob("eval_*/metric.json"))
        run_details["metric_files"] = [
            _portable_path(metric_file) for metric_file in metric_files
        ]
        if len(metric_files) != 1:
            run_errors.append(
                f"expected exactly 1 metric.json, found {len(metric_files)}"
            )
        elif metric_files:
            try:
                metrics = json.loads(metric_files[0].read_text(encoding="utf-8"))
                if not isinstance(metrics, dict):
                    raise TypeError("metrics are not an object")
            except (json.JSONDecodeError, OSError, TypeError) as error:
                metrics = {}
                run_errors.append(f"invalid metric.json: {error}")
            run_details["metrics"] = {
                key: metrics.get(key) for key in ("MSE", "MAE")
            }
            for metric_name in ("MSE", "MAE"):
                if not _finite_number(metrics.get(metric_name)):
                    run_errors.append(
                        f"metric {metric_name} is missing or non-finite"
                    )

        verification["runs"].append(run_details)
        verification["errors"].extend(
            f"{run_path}: {error}" for error in run_errors
        )

    if not verification["errors"]:
        verification["status"] = "passed"
    return verification


def cell_completed(exit_code: int, verification: dict[str, Any]) -> bool:
    return exit_code == 0 and verification.get("status") == "passed"


def stamp_run_provenance(
    run_dirs: list[Path],
    *,
    campaign_id: str,
    launch_record: str,
    source_tree_sha256: str,
    campaign_source_config_sha256: str,
    campaign_config_sha256: str,
    campaign_config_overrides: dict[str, Any],
    seed: int,
    run_kind: str,
    dataset_provenance: dict[str, Any] | None = None,
    selection_gate: dict[str, Any] | None = None,
    reliability_trigger_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically attach orchestration provenance to discovered run metadata."""
    report: dict[str, Any] = {"status": "passed", "errors": [], "runs": []}
    for run_dir in run_dirs:
        run_path = _portable_path(run_dir)
        metadata_path = run_dir / "run_metadata.json"
        config_path = run_dir / "configs.yaml"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise TypeError("metadata is not an object")
            run_config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
            metadata.update(
                {
                    "campaign_id": campaign_id,
                    "launch_record": launch_record,
                    "source_tree_sha256": source_tree_sha256,
                    "config_sha256": run_config_sha256,
                    "campaign_source_config_sha256": (
                        campaign_source_config_sha256
                    ),
                    "campaign_config_sha256": campaign_config_sha256,
                    "campaign_config_overrides": campaign_config_overrides,
                    "seed": seed,
                    "run_kind": run_kind,
                    "dataset_provenance": dataset_provenance or {},
                    **(dataset_provenance or {}),
                    **(
                        {
                            "selection_record_path": selection_gate["path"],
                            "selection_record_sha256": selection_gate["sha256"],
                            "selection_record_payload_sha256": selection_gate[
                                "payload_sha256"
                            ],
                        }
                        if selection_gate
                        else {}
                    ),
                    **(
                        reliability_trigger_metadata(reliability_trigger_gate)
                        if reliability_trigger_gate is not None
                        else {}
                    ),
                }
            )
            temporary = metadata_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(metadata_path)
            report["runs"].append(
                {
                    "run_dir": run_path,
                    "config_sha256": run_config_sha256,
                    "status": "stamped",
                }
            )
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as error:
            report["status"] = "failed"
            report["errors"].append(f"{run_path}: {error}")
            report["runs"].append(
                {"run_dir": run_path, "status": "failed"}
            )
    return report


def main() -> int:
    args = parse_args()
    args.python = resolve_python_executable(args.python)
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config_bytes = config_path.read_bytes()
    source_config = json.loads(config_bytes)
    config, config_overrides = resolve_campaign_config(
        source_config, dtami_c_beta=args.dtami_c_beta
    )
    run_kind = args.run_kind or "preflight"
    if not RUN_KIND_PATTERN.fullmatch(run_kind):
        raise ValueError("run kind must contain only letters, digits, '.', '_' or '-'")
    campaign_id = (
        "dryrun"
        if args.dry_run
        else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )

    preflight = "preflight" in run_kind.lower()
    iterations = args.iterations or config["defaults"][
        "preflight_iterations" if preflight else "iterations"
    ]
    train_epochs = args.train_epochs or config["defaults"][
        "preflight_train_epochs" if preflight else "train_epochs"
    ]
    seeds = selected_seeds(config, iterations)
    models = selected_names(config, args)
    datasets = selected_datasets(config, args)
    trigger_record_path = (
        args.human_activity_trigger_record
        if args.human_activity_trigger_record.is_absolute()
        else REPO_ROOT / args.human_activity_trigger_record
    )
    trigger_required_datasets = {
        dataset_name
        for dataset_name in datasets
        if reliability_trigger_required(
            dataset_name=dataset_name,
            run_kind=run_kind,
            dtami_c_beta=args.dtami_c_beta,
        )
    }
    reliability_gates: dict[str, dict[str, Any]] = {}
    if trigger_required_datasets:
        configured_trigger = config.get("reliability_policy", {}).get(
            "human_activity_beta_trigger_record"
        )
        try:
            expected_trigger_path = resolve_portable(
                configured_trigger, REPO_ROOT
            ).resolve()
        except SelectionGateError as error:
            raise ValueError(
                "reliability_policy.human_activity_beta_trigger_record is invalid"
            ) from error
        if trigger_record_path.resolve() != expected_trigger_path:
            raise ValueError(
                "--human-activity-trigger-record does not match the campaign policy"
            )
        if args.dry_run:
            reliability_gates["HumanActivity"] = {
                "required": True,
                "reason": "HumanActivity DTAMI-C beta/reliability dry-run bypass",
                "verified": False,
                "record_path": _portable_path(trigger_record_path),
                "record_sha256": None,
                "predeclaration_sha256": None,
                "outcome": None,
            }
        else:
            try:
                trigger_record = verify_reliability_trigger(
                    trigger_record_path,
                    REPO_ROOT,
                    required_outcome="run",
                )
            except ReliabilityGateError as error:
                raise ValueError(
                    f"evaluated Human Activity trigger with outcome 'run' required: {error}"
                ) from error
            reliability_gates["HumanActivity"] = reliability_trigger_provenance(
                trigger_record_path, trigger_record
            )
    for dataset_name in datasets:
        reliability_gates.setdefault(
            dataset_name,
            no_reliability_trigger(
                dataset_name=dataset_name, run_kind=run_kind
            ),
        )
    selection_record_path = (
        args.selection_record
        if args.selection_record.is_absolute()
        else REPO_ROOT / args.selection_record
    )
    frozen_selection_record: dict[str, Any] | None = None
    frozen_selection: list[str] | None = None
    selection_gate: dict[str, Any] | None = None
    continuation_plan_gate: dict[str, Any] | None = None
    if args.dtami_c_beta is not None and "DTAMI_C" not in models:
        raise ValueError("--dtami-c-beta requires DTAMI_C in the selected model group")
    if run_kind.lower().startswith("final"):
        frozen_selection, frozen_selection_record = verified_final_selection(
            config,
            config_path=config_path,
            record_path=selection_record_path,
        )
        selection_gate = selection_record_provenance(
            selection_record_path, frozen_selection_record
        )
        candidate_set = set(candidate_names(config))
        requested_candidates = [
            model for model in models if model in candidate_set
        ]
        if (
            args.models is not None
            and requested_candidates
            and set(requested_candidates) != set(frozen_selection)
        ):
            if args.continuation_plan is None:
                raise ValueError(
                    "a partial final candidate subset requires --continuation-plan"
                )
            plan_path = (
                args.continuation_plan
                if args.continuation_plan.is_absolute()
                else REPO_ROOT / args.continuation_plan
            )
            try:
                continuation_plan_gate = verify_continuation_plan(
                    plan_path,
                    repo_root=REPO_ROOT,
                    requested_models=requested_candidates,
                    requested_datasets=datasets,
                    requested_seeds=seeds,
                )
            except ContinuationPlanError as error:
                raise ValueError(f"invalid continuation plan: {error}") from error
        models = restrict_final_candidates(
            config,
            models,
            explicit_subset=args.models is not None,
            frozen_selection=frozen_selection,
            authorized_subset=(
                continuation_plan_gate["allowed_final_candidate_subset"]
                if continuation_plan_gate
                else None
            ),
        )

    cells = []
    for model_name in models:
        if model_name not in config["models"]:
            raise ValueError(f"missing model configuration: {model_name}")
        model = config["models"][model_name]
        model_seeds = seeds if model["train"] else seeds[:1]
        for dataset_name in datasets:
            for seed in model_seeds:
                command = build_command(
                    python=args.python,
                    config=config,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    run_kind=run_kind,
                    campaign_id=campaign_id,
                    seed=seed,
                    train_epochs=train_epochs,
                )
                artifact_root = result_root_for_cell(
                    config,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    run_kind=run_kind,
                    campaign_id=campaign_id,
                    seed=seed,
                )
                cells.append(
                    {
                        "model": model_name,
                        "dataset": dataset_name,
                        "seed": seed,
                        "role": model["role"],
                        "checkpoint_required": bool(model["train"]),
                        "environment": {"PYTHONHASHSEED": str(seed)},
                        "artifact_root": _portable_path(artifact_root),
                        "command": command,
                        "command_shell": (
                            f"PYTHONHASHSEED={shlex.quote(str(seed))} "
                            f"{shlex.join(command)}"
                        ),
                        "status": "planned",
                        "reliability_trigger_gate": reliability_gates[dataset_name],
                    }
                )

    if args.dry_run:
        if selection_gate:
            selected_pair = selection_gate["selection"]
            print(
                "Final dry-run verified frozen selection record "
                f"{selection_gate['path']} ({selected_pair['graph_or_patch']} + "
                f"{selected_pair['continuous_time']}); an actual launch will "
                "re-verify it before dataset access.",
                file=sys.stderr,
            )
        if continuation_plan_gate:
            print(
                "Final subset dry-run verified continuation plan "
                f"{continuation_plan_gate['path']} carrying "
                f"{continuation_plan_gate['retained_cells']} prior cells.",
                file=sys.stderr,
            )
        if trigger_required_datasets:
            print(
                "Human Activity reliability/beta dry-run bypassed trigger "
                "verification; every actual launch re-verifies an evaluated "
                "trigger with outcome 'run'.",
                file=sys.stderr,
            )
        for cell in cells:
            print(cell["command_shell"])
        return 0

    target_cuda_probe = final_execution_probe(
        config,
        run_kind=run_kind,
        python_executable=args.python,
        dry_run=False,
    )

    manifest_dir = (
        args.dataset_manifest_dir
        if args.dataset_manifest_dir.is_absolute()
        else REPO_ROOT / args.dataset_manifest_dir
    )
    dataset_provenance = {
        dataset_name: validate_dataset_manifest(
            manifest_dir / f"{dataset_name}.json",
            config,
            dataset_name,
            repo_root=REPO_ROOT,
        )
        for dataset_name in datasets
    }
    for cell in cells:
        cell["dataset_provenance"] = dataset_provenance[cell["dataset"]]

    record_dir = (
        args.record_dir
        if args.record_dir.is_absolute()
        else REPO_ROOT / args.record_dir
    )
    record_dir.mkdir(parents=True, exist_ok=True)
    record_path = record_dir / f"{campaign_id}_{run_kind}.json"
    source_tree = source_tree_fingerprint()
    source_config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    campaign_config_sha256 = resolved_config_sha256(config)
    record = {
        "schema_version": 2,
        "campaign": config["campaign"],
        "campaign_id": campaign_id,
        "run_kind": run_kind,
        "started_at": utc_now(),
        "completed_at": None,
        "status": "running",
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": campaign_config_sha256,
        "source_config_sha256": source_config_sha256,
        "resolved_config_sha256": campaign_config_sha256,
        "config_hash_algorithm": (
            "source: SHA-256 of file bytes; resolved: SHA-256 of canonical JSON"
        ),
        "config_overrides": config_overrides,
        "source_tree_sha256": source_tree["sha256"],
        "source_tree": source_tree,
        "git": git_state(),
        "dataset_provenance": dataset_provenance,
        "selection_gate": selection_gate,
        "continuation_plan": continuation_plan_gate,
        "reliability_trigger_gates": reliability_gates,
        "target_python_executable": args.python,
        "target_cuda_probe": target_cuda_probe,
        "controls": {
            "group": args.group,
            "models": models,
            "datasets": datasets,
            "iterations": iterations,
            "seeds": seeds,
            "train_epochs": train_epochs,
            "python_executable": args.python,
            "final_cuda_required": run_kind.lower().startswith("final"),
        },
        "cells": cells,
    }
    save_record(record_path, record)

    interrupted = False
    for cell in cells:
        artifact_root = REPO_ROOT / cell["artifact_root"]
        before = snapshot_run_directories(artifact_root)
        cell["status"] = "running"
        cell["started_at"] = utc_now()
        save_record(record_path, record)
        try:
            completed = subprocess.run(
                cell["command"],
                cwd=REPO_ROOT,
                check=False,
                env={**os.environ, **cell["environment"]},
            )
            cell["exit_code"] = completed.returncode
            changed_runs = changed_run_directories(artifact_root, before)
            provenance_stamp = stamp_run_provenance(
                changed_runs,
                campaign_id=campaign_id,
                launch_record=_portable_path(record_path),
                source_tree_sha256=source_tree["sha256"],
                campaign_source_config_sha256=source_config_sha256,
                campaign_config_sha256=campaign_config_sha256,
                campaign_config_overrides=config_overrides,
                seed=cell["seed"],
                run_kind=run_kind,
                dataset_provenance=cell["dataset_provenance"],
                selection_gate=selection_gate,
                reliability_trigger_gate=cell["reliability_trigger_gate"],
            )
            verification = validate_post_run_artifacts(
                changed_runs,
                model_name=cell["model"],
                dataset_name=cell["dataset"],
                run_kind=run_kind,
                campaign_id=campaign_id,
                seed=cell["seed"],
                checkpoint_required=cell["checkpoint_required"],
                dataset_provenance=cell["dataset_provenance"],
                reliability_trigger_gate=cell["reliability_trigger_gate"],
            )
            verification["provenance_stamp"] = provenance_stamp
            if provenance_stamp["status"] != "passed":
                verification["status"] = "failed"
                verification["errors"].extend(provenance_stamp["errors"])
            verification["process_exit_code"] = completed.returncode
            if completed.returncode != 0:
                verification["status"] = "failed"
                verification["errors"].insert(
                    0, f"process exited with code {completed.returncode}"
                )
            cell["verification"] = verification
            cell["status"] = (
                "completed"
                if cell_completed(completed.returncode, verification)
                else "failed"
            )
        except KeyboardInterrupt:
            cell["exit_code"] = None
            cell["status"] = "interrupted"
            cell["verification"] = {
                "status": "not_completed",
                "process_exit_code": None,
                "errors": ["launch interrupted before verification"],
                "runs": [],
            }
            interrupted = True
        except OSError as error:
            cell["exit_code"] = None
            cell["status"] = "failed"
            cell["launch_error"] = type(error).__name__
            cell["verification"] = {
                "status": "failed",
                "process_exit_code": None,
                "errors": [f"process launch failed: {error}"],
                "runs": [],
            }
        finally:
            cell["completed_at"] = utc_now()
            save_record(record_path, record)
        if interrupted:
            break

    failures = [cell for cell in cells if cell["status"] != "completed"]
    record["completed_at"] = utc_now()
    record["status"] = "interrupted" if interrupted else (
        "failed" if failures else "completed"
    )
    save_record(record_path, record)
    evidence_path = None
    if preflight and any(
        _candidate_category(config, cell["model"]) is not None for cell in cells
    ):
        evidence_dir = (
            args.selection_evidence_dir
            if args.selection_evidence_dir.is_absolute()
            else REPO_ROOT / args.selection_evidence_dir
        )
        configured_evidence_dir = config.get(
            "candidate_selection_policy", {}
        ).get("selection_evidence_directory")
        try:
            expected_evidence_dir = resolve_portable(
                configured_evidence_dir, REPO_ROOT
            ).resolve()
        except SelectionGateError as error:
            raise ValueError(
                "fixed-pair feasibility evidence directory is invalid"
            ) from error
        if evidence_dir.resolve() != expected_evidence_dir:
            raise ValueError(
                "--selection-evidence-dir does not match the campaign policy"
            )
        evidence_path = emit_candidate_selection_evidence(
            record,
            record_path=record_path,
            config=config,
            output_dir=evidence_dir,
        )
    print(f"Launch record: {record_path.relative_to(REPO_ROOT)}")
    if evidence_path is not None:
        print(f"Selection-safe evidence: {evidence_path.relative_to(REPO_ROOT)}")
    return 130 if interrupted else (1 if failures else 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error

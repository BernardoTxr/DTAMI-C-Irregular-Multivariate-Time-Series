#!/usr/bin/env python3
"""Continue the failed ASOC campaign without rerunning unaffected comparators."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from asoc.continuation_plan import (
        EXPECTED_DATASETS,
        EXPECTED_SEEDS,
        SUPERSEDED_MODEL,
        ContinuationPlanError,
        verify_plan,
    )
    from asoc.run_complete_campaign import (
        CampaignAlreadyRunning,
        campaign_lock,
        utc_now,
        write_status,
    )
    from asoc.run_real_data import (
        SOURCE_EXCLUDED_PARTS,
        SOURCE_EXTENSIONS,
        SOURCE_FILENAMES,
        source_tree_fingerprint,
    )
except ModuleNotFoundError:  # direct script execution
    from continuation_plan import (
        EXPECTED_DATASETS,
        EXPECTED_SEEDS,
        SUPERSEDED_MODEL,
        ContinuationPlanError,
        verify_plan,
    )
    from run_complete_campaign import (
        CampaignAlreadyRunning,
        campaign_lock,
        utc_now,
        write_status,
    )
    from run_real_data import (
        SOURCE_EXCLUDED_PARTS,
        SOURCE_EXTENSIONS,
        SOURCE_FILENAMES,
        source_tree_fingerprint,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = REPO_ROOT / "asoc" / "continuation_plan.json"
DEFAULT_STATUS = REPO_ROOT / "storage" / "asoc_campaign_status.json"
DEFAULT_LOCK = REPO_ROOT / "storage" / "asoc_campaign.lock"
DEFAULT_RECORD = REPO_ROOT / "storage" / "asoc_continuation_record.json"
DEFAULT_LAUNCH_RECORDS = REPO_ROOT / "storage" / "asoc_launch_records"
PUBLICATION_ITERATIONS = "5"
PUBLICATION_TRAIN_EPOCHS = "300"
RETAINED_CELLS = 93
NEW_CELLS = 50
PUBLICATION_CELLS = 143
REQUIRED_BETA_RUN_KINDS = {
    0.0: "final_reliability_beta_0",
    0.1: "final_reliability_beta_0p1",
    0.5: "final_reliability_beta_0p5",
    1.0: "final_reliability_beta_1p0",
}
CONTINUATION_ATTEMPT_STATUSES = frozenset(
    {"running", "failed", "interrupted", "completed"}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK)
    parser.add_argument(
        "--continuation-record", type=Path, default=DEFAULT_RECORD
    )
    parser.add_argument(
        "--launch-records-dir", type=Path, default=DEFAULT_LAUNCH_RECORDS
    )
    parser.add_argument(
        "--python",
        default=os.environ.get("ASOC_PYTHON", sys.executable),
        help="Python executable forwarded to every audited launcher.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the frozen plan and preview exactly 15 + 15 + 20 commands.",
    )
    return parser.parse_args()


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def declared_steps(python: str, plan_path: Path) -> tuple[dict[str, Any], ...]:
    return (
        {
            "id": "latent_ode_repair",
            "label": "Latent-ODE post-fix rerun (15 cells)",
            "command": [
                python,
                "asoc/run_real_data.py",
                "--group",
                "candidates",
                "--models",
                "Latent_ODE",
                "--datasets",
                "P12",
                "HumanActivity",
                "USHCN",
                "--run-kind",
                "final",
                "--iterations",
                PUBLICATION_ITERATIONS,
                "--train-epochs",
                PUBLICATION_TRAIN_EPOCHS,
                "--python",
                python,
                "--continuation-plan",
                str(plan_path),
            ],
            "expected_cells": 15,
            "expected_launch_records": 1,
        },
        {
            "id": "dtami_c",
            "label": "DTAMI-C main campaign (15 cells)",
            "command": ["bash", "scripts/asoc/run_main.sh"],
            "expected_cells": 15,
            "expected_launch_records": 1,
        },
        {
            "id": "ushcn_beta",
            "label": "Required USHCN beta sweep (20 cells)",
            "command": ["bash", "scripts/asoc/beta_sweep.sh", "USHCN"],
            "expected_cells": 20,
            "expected_launch_records": 4,
        },
    )


def child_environment(*, python: str, dry_run: bool) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "ASOC_PYTHON": python,
            "ASOC_ITR": PUBLICATION_ITERATIONS,
            "ASOC_TRAIN_EPOCHS": PUBLICATION_TRAIN_EPOCHS,
            "DTAMI_C_ITR": PUBLICATION_ITERATIONS,
            "DTAMI_C_TRAIN_EPOCHS": PUBLICATION_TRAIN_EPOCHS,
            "ASOC_RUN_KIND": "continuation_preview" if dry_run else "final",
            "DTAMI_C_RUN_KIND": (
                "continuation_preview_reliability"
                if dry_run
                else "final_reliability"
            ),
        }
    )
    return environment


def initial_status(
    steps: tuple[dict[str, Any], ...],
    plan_gate: dict[str, Any],
    source_tree: dict[str, Any],
) -> dict[str, Any]:
    now = utc_now()
    return {
        "schema_version": 2,
        "workflow": "continuation-campaign",
        "status": "running",
        "started_at": now,
        "updated_at": now,
        "completed_at": None,
        "active_step": None,
        "retained_final_cells": RETAINED_CELLS,
        "new_campaign_cells": NEW_CELLS,
        "effective_publication_cells": PUBLICATION_CELLS,
        "prior_failed_campaign": {
            "path": plan_gate["prior_launch_record_path"],
            "sha256": plan_gate["prior_launch_record_sha256"],
            "source_tree_sha256": plan_gate["prior_source_tree_sha256"],
        },
        "continuation_plan": plan_gate,
        "continuation_source_tree": source_tree,
        "steps": [
            {
                "id": step["id"],
                "label": step["label"],
                "expected_cells": step["expected_cells"],
                "status": "planned",
                "started_at": None,
                "completed_at": None,
                "exit_code": None,
                "launch_records": [],
            }
            for step in steps
        ],
    }


def launch_record_paths(root: Path) -> set[Path]:
    if not root.is_dir():
        return set()
    return {
        path.resolve()
        for path in root.iterdir()
        if path.is_file() and not path.is_symlink() and path.suffix == ".json"
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _cell_identity(cell: Any) -> tuple[str, str, int]:
    if not isinstance(cell, dict):
        raise ValueError("new launch record contains a malformed cell")
    dataset = cell.get("dataset")
    model = cell.get("model")
    seed = cell.get("seed")
    if (
        not isinstance(dataset, str)
        or not isinstance(model, str)
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ValueError("new launch record contains an invalid cell identity")
    return dataset, model, seed


def _cell_completed_and_verified(cell: dict[str, Any]) -> bool:
    verification = cell.get("verification")
    return (
        cell.get("status") == "completed"
        and cell.get("exit_code") == 0
        and isinstance(verification, dict)
        and verification.get("status") == "passed"
    )


def _expected_step_identities(
    *, model: str, datasets: tuple[str, ...]
) -> set[tuple[str, str, int]]:
    return {
        (dataset, model, seed)
        for dataset in datasets
        for seed in EXPECTED_SEEDS
    }


def validate_new_launch_records(
    paths: set[Path],
    *,
    step: dict[str, Any],
    source_sha256: str,
    plan_gate: dict[str, Any],
) -> list[dict[str, Any]]:
    if len(paths) != step["expected_launch_records"]:
        raise ValueError(
            f"{step['id']} created {len(paths)} launch records; expected "
            f"{step['expected_launch_records']}"
        )
    step_id = step["id"]
    if step_id == "latent_ode_repair":
        expected_model = SUPERSEDED_MODEL
        expected_datasets = EXPECTED_DATASETS
        expected_group = "candidates"
    elif step_id == "dtami_c":
        expected_model = "DTAMI_C"
        expected_datasets = EXPECTED_DATASETS
        expected_group = "proposed"
    elif step_id == "ushcn_beta":
        expected_model = "DTAMI_C"
        expected_datasets = ("USHCN",)
        expected_group = "proposed"
    else:
        raise ValueError(f"unknown continuation step: {step_id!r}")

    expected_cells = (
        step["expected_cells"]
        if step_id != "ushcn_beta"
        else step["expected_cells"] // step["expected_launch_records"]
    )
    expected_identities = _expected_step_identities(
        model=expected_model,
        datasets=expected_datasets,
    )
    if len(expected_identities) != expected_cells:
        raise ValueError(f"{step_id} declared an inconsistent cell count")

    verified = []
    observed_betas: set[float] = set()
    for path in sorted(paths):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"new launch record is not a regular file: {path}")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"new launch record is invalid: {path}") from error
        if not isinstance(record, dict):
            raise ValueError(f"new launch record is not an object: {path}")

        cells = record.get("cells")
        controls = record.get("controls")
        common_invalid = (
            record.get("schema_version") != 2
            or record.get("status") != "completed"
            or record.get("source_tree_sha256") != source_sha256
            or not isinstance(record.get("campaign_id"), str)
            or not record.get("campaign_id")
            or not isinstance(cells, list)
            or len(cells) != expected_cells
            or not isinstance(controls, dict)
            or controls.get("group") != expected_group
            or controls.get("models") != [expected_model]
            or tuple(controls.get("datasets", [])) != expected_datasets
            or controls.get("iterations") != int(PUBLICATION_ITERATIONS)
            or tuple(controls.get("seeds", [])) != EXPECTED_SEEDS
            or controls.get("train_epochs") != int(PUBLICATION_TRAIN_EPOCHS)
        )
        if common_invalid:
            raise ValueError(f"new launch record failed validation: {_portable(path)}")

        indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
        for cell in cells:
            identity = _cell_identity(cell)
            if identity in indexed:
                raise ValueError(
                    f"new launch record has duplicate identities: {_portable(path)}"
                )
            indexed[identity] = cell
            if not _cell_completed_and_verified(cell):
                raise ValueError(
                    f"new launch record has an unverified cell: {_portable(path)}"
                )
        if set(indexed) != expected_identities:
            raise ValueError(
                f"new launch record identities changed: {_portable(path)}"
            )

        if step_id == "ushcn_beta":
            overrides = record.get("config_overrides")
            beta_override = (
                overrides.get("dtami_c_beta")
                if isinstance(overrides, dict)
                else None
            )
            beta = (
                beta_override.get("resolved")
                if isinstance(beta_override, dict)
                else None
            )
            if isinstance(beta, bool) or not isinstance(beta, (int, float)):
                raise ValueError(
                    f"USHCN beta launch record has no valid beta: {_portable(path)}"
                )
            normalized_beta = float(beta)
            expected_run_kind = REQUIRED_BETA_RUN_KINDS.get(normalized_beta)
            if (
                expected_run_kind is None
                or record.get("run_kind") != expected_run_kind
                or normalized_beta in observed_betas
            ):
                raise ValueError(
                    f"USHCN beta launch record changed: {_portable(path)}"
                )
            observed_betas.add(normalized_beta)
        elif record.get("run_kind") != "final":
            raise ValueError(
                f"new final launch record has wrong run_kind: {_portable(path)}"
            )

        if (
            step_id == "latent_ode_repair"
            and record.get("continuation_plan") != plan_gate
        ):
            raise ValueError(
                f"Latent-ODE launch record lacks plan provenance: {_portable(path)}"
            )

        verified.append(
            {
                "path": _portable(path),
                "sha256": sha256_file(path),
                "campaign_id": record.get("campaign_id"),
                "run_kind": record.get("run_kind"),
                "source_tree_sha256": record.get("source_tree_sha256"),
                "cells": len(cells),
            }
        )
    if step_id == "ushcn_beta" and observed_betas != set(REQUIRED_BETA_RUN_KINDS):
        raise ValueError(
            "USHCN beta launch records do not contain exactly 0, 0.1, 0.5, and 1.0"
        )
    return verified


def source_file_manifest(root: Path = REPO_ROOT) -> dict[str, Any]:
    files = []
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
        files.append(
            {
                "path": relative.as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    files.sort(key=lambda item: item["path"])
    fingerprint = source_tree_fingerprint(root)
    return {
        "schema_version": 1,
        "source_tree_sha256": fingerprint["sha256"],
        "file_count": fingerprint["file_count"],
        "files": files,
    }


def write_json_atomic(
    path: Path,
    payload: dict[str, Any],
    *,
    overwrite: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    serialized = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    if overwrite:
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(path)
        return

    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite audit record: {path}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise FileExistsError(
                f"refusing to overwrite audit record: {path}"
            ) from error
    finally:
        temporary.unlink(missing_ok=True)


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    normalized = dict(payload)
    normalized.pop("integrity", None)
    encoded = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_source_manifest(source_tree: dict[str, Any]) -> dict[str, Any]:
    manifest = source_file_manifest()
    if manifest["source_tree_sha256"] != source_tree["sha256"]:
        raise ValueError("source changed while its manifest was being computed")
    path = (
        REPO_ROOT
        / "storage"
        / "source_snapshots"
        / f"post_fix_{source_tree['sha256'][:12]}.json"
    )
    expected = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    if not path.exists() and not path.is_symlink():
        try:
            write_json_atomic(path, manifest, overwrite=False)
        except FileExistsError:
            # Another writer may have atomically installed the same manifest.
            pass
    if path.is_symlink() or not path.is_file():
        raise FileExistsError(
            f"source manifest path is not a regular file: {path}"
        )
    try:
        observed = path.read_bytes()
    except OSError as error:
        raise FileExistsError(
            f"source manifest could not be verified: {path}"
        ) from error
    if observed != expected:
        raise FileExistsError(
            f"refusing to overwrite differing source manifest: {path}"
        )
    return {
        "path": _portable(path),
        "sha256": sha256_file(path),
        "source_tree_sha256": source_tree["sha256"],
        "file_count": source_tree["file_count"],
    }


def build_continuation_record(
    *,
    plan_gate: dict[str, Any],
    source_tree: dict[str, Any],
    source_manifest: dict[str, Any],
    step_states: list[dict[str, Any]],
) -> dict[str, Any]:
    by_id = {state["id"]: state for state in step_states}
    old_launch = {
        "path": plan_gate["prior_launch_record_path"],
        "sha256": plan_gate["prior_launch_record_sha256"],
        "source_tree_sha256": plan_gate["prior_source_tree_sha256"],
    }
    latent_launch = by_id["latent_ode_repair"]["launch_records"]
    dtami_launch = by_id["dtami_c"]["launch_records"]
    beta_launches = by_id["ushcn_beta"]["launch_records"]
    payload = {
        "schema_version": 1,
        "status": "completed",
        "transition_id": "latent-ode-posterior-scale-floor-v1",
        "reason": (
            "Supersede all pre-fix Latent-ODE cells after the exact-zero "
            "posterior-scale correction while retaining unaffected comparators."
        ),
        "completed_at": utc_now(),
        "continuation_plan": plan_gate,
        "source_transition": {
            "from_source_tree_sha256": plan_gate["prior_source_tree_sha256"],
            "to_source_tree_sha256": source_tree["sha256"],
            "allowed_nonuniform_fields": ["source_tree_sha256"],
            "post_fix_source_manifest": source_manifest,
        },
        "active_cohorts": [
            {
                "id": "retained-comparators",
                "role": "retained",
                "models": [
                    "LastObservation",
                    "GRU_D",
                    "mTAN",
                    "Warpformer",
                    "HyperIMTS",
                    "APN",
                    "tPatchGNN",
                ],
                "launch_records": [old_launch],
                "source_tree_sha256": plan_gate["prior_source_tree_sha256"],
                "expected_run_count": 93,
            },
            {
                "id": "latent-post-fix",
                "role": "replacement",
                "models": ["Latent_ODE"],
                "launch_records": latent_launch,
                "source_tree_sha256": source_tree["sha256"],
                "expected_run_count": 15,
            },
            {
                "id": "dtami-main",
                "role": "new",
                "models": ["DTAMI_C"],
                "launch_records": dtami_launch,
                "source_tree_sha256": source_tree["sha256"],
                "expected_run_count": 15,
            },
        ],
        "superseded_cohorts": [
            {
                "id": "latent-pre-fix",
                "models": ["Latent_ODE"],
                "launch_records": [old_launch],
                "source_tree_sha256": plan_gate["prior_source_tree_sha256"],
                "expected_run_count": 15,
                "replaced_by": "latent-post-fix",
            }
        ],
        "reliability_launch_records": beta_launches,
    }
    payload["integrity"] = {
        "canonicalization": "UTF-8 JSON, sorted keys, compact separators",
        "payload_sha256": canonical_payload_sha256(payload),
    }
    return payload


def preview(
    args: argparse.Namespace,
    steps: tuple[dict[str, Any], ...],
) -> int:
    environment = child_environment(python=args.python, dry_run=True)
    counts = []
    for step in steps:
        completed = subprocess.run(
            [*step["command"], "--dry-run"],
            cwd=REPO_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.stderr:
            print(completed.stderr, file=sys.stderr, end="")
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.returncode != 0:
            return completed.returncode
        observed = len(
            [line for line in completed.stdout.splitlines() if line.strip()]
        )
        if observed != step["expected_cells"]:
            print(
                f"{step['id']} preview emitted {observed}; expected "
                f"{step['expected_cells']}",
                file=sys.stderr,
            )
            return 1
        counts.append(observed)
    print("Continuation preview verified 15 + 15 + 20 = 50 new commands.")
    return 0


def mark_running_step_terminal(
    status: dict[str, Any],
    terminal_status: str,
    *,
    error: BaseException | None = None,
) -> None:
    now = utc_now()
    for state in status["steps"]:
        if state.get("status") != "running":
            continue
        state["status"] = terminal_status
        state["completed_at"] = state.get("completed_at") or now
        if error is not None:
            state["failure_type"] = type(error).__name__
            state["failure_message"] = str(error)
    status["active_step"] = None


def existing_continuation_attempt(path: Path) -> str | None:
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        return "unverifiable"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return "unverifiable"
    if not isinstance(payload, dict):
        return "unverifiable"
    if payload.get("workflow") != "continuation-campaign":
        return None
    attempt_status = payload.get("status")
    if attempt_status in CONTINUATION_ATTEMPT_STATUSES:
        return attempt_status
    return "unverifiable"


def run_campaign(
    args: argparse.Namespace,
    steps: tuple[dict[str, Any], ...],
    plan_gate: dict[str, Any],
) -> int:
    status_path = _repo_path(args.status_file)
    continuation_record_path = _repo_path(args.continuation_record)
    if continuation_record_path.exists() or continuation_record_path.is_symlink():
        print(
            "refusing to overwrite existing continuation record: "
            f"{continuation_record_path}; create a new audited recovery plan "
            "if further work is required",
            file=sys.stderr,
        )
        return 1
    prior_attempt = existing_continuation_attempt(status_path)
    if prior_attempt is not None:
        print(
            "refusing to rerun existing continuation attempt "
            f"({prior_attempt}); a new audited recovery plan is required",
            file=sys.stderr,
        )
        return 1

    source_tree = source_tree_fingerprint()
    status = initial_status(steps, plan_gate, source_tree)
    write_status(status_path, status)
    environment = child_environment(python=args.python, dry_run=False)
    records_root = _repo_path(args.launch_records_dir)

    try:
        source_manifest = write_source_manifest(source_tree)
        for index, step in enumerate(steps):
            if source_tree_fingerprint()["sha256"] != source_tree["sha256"]:
                raise RuntimeError("source tree changed during continuation")
            state = status["steps"][index]
            state["status"] = "running"
            state["started_at"] = utc_now()
            status["active_step"] = step["id"]
            write_status(status_path, status)
            before = launch_record_paths(records_root)
            completed = subprocess.run(
                step["command"], cwd=REPO_ROOT, env=environment, check=False
            )
            after = launch_record_paths(records_root)
            state["exit_code"] = completed.returncode
            state["completed_at"] = utc_now()
            if completed.returncode != 0:
                state["status"] = "failed"
                status["active_step"] = None
                status["status"] = "failed"
                status["completed_at"] = utc_now()
                write_status(status_path, status)
                return completed.returncode
            state["launch_records"] = validate_new_launch_records(
                after - before,
                step=step,
                source_sha256=source_tree["sha256"],
                plan_gate=plan_gate,
            )
            state["status"] = "completed"
            status["active_step"] = None
            write_status(status_path, status)
        if source_tree_fingerprint()["sha256"] != source_tree["sha256"]:
            raise RuntimeError("source tree changed during continuation")
        record = build_continuation_record(
            plan_gate=plan_gate,
            source_tree=source_tree,
            source_manifest=source_manifest,
            step_states=status["steps"],
        )
        write_json_atomic(
            continuation_record_path,
            record,
            overwrite=False,
        )
    except KeyboardInterrupt as error:
        mark_running_step_terminal(
            status,
            "interrupted",
            error=error,
        )
        status["status"] = "interrupted"
        status["completed_at"] = utc_now()
        write_status(status_path, status)
        return 130
    except Exception as error:
        mark_running_step_terminal(
            status,
            "failed",
            error=error,
        )
        status["status"] = "failed"
        status["completed_at"] = utc_now()
        status["failure_type"] = type(error).__name__
        status["failure_message"] = str(error)
        write_status(status_path, status)
        print(f"continuation failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    status["status"] = "completed"
    status["active_step"] = None
    status["completed_at"] = utc_now()
    status["continuation_record"] = {
        "path": _portable(continuation_record_path),
        "sha256": sha256_file(continuation_record_path),
        "payload_sha256": record["integrity"]["payload_sha256"],
    }
    write_status(status_path, status)
    return 0


def main() -> int:
    args = parse_args()
    plan_path = _repo_path(args.plan)
    try:
        plan_gate = verify_plan(plan_path, repo_root=REPO_ROOT)
    except ContinuationPlanError as error:
        print(f"invalid continuation plan: {error}", file=sys.stderr)
        return 2
    steps = declared_steps(args.python, plan_path)
    if args.dry_run:
        return preview(args, steps)
    try:
        with campaign_lock(_repo_path(args.lock_file)):
            return run_campaign(args, steps, plan_gate)
    except CampaignAlreadyRunning as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

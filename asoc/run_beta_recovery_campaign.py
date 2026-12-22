#!/usr/bin/env python3
"""Run the immutable 20-cell USHCN beta recovery campaign exactly once."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from asoc.beta_recovery_plan import (
        BetaRecoveryPlanError,
        EXPECTED_BETAS,
        EXPECTED_SEEDS,
        PRE_FIX_SOURCE_SHA256,
        RECOVERY_ID,
        corrected_model_sha256,
        verify_plan,
    )
    from asoc.continuation_plan import source_snapshot_fingerprint
    from asoc.run_complete_campaign import (
        CampaignAlreadyRunning,
        campaign_lock,
        utc_now,
        write_status,
    )
    from asoc.run_continuation_campaign import (
        canonical_payload_sha256,
        launch_record_paths,
        source_file_manifest,
        write_json_atomic,
    )
    from asoc.run_real_data import source_tree_fingerprint
except ModuleNotFoundError:  # direct script execution
    from beta_recovery_plan import (  # type: ignore[no-redef]
        BetaRecoveryPlanError,
        EXPECTED_BETAS,
        EXPECTED_SEEDS,
        PRE_FIX_SOURCE_SHA256,
        RECOVERY_ID,
        corrected_model_sha256,
        verify_plan,
    )
    from continuation_plan import source_snapshot_fingerprint  # type: ignore[no-redef]
    from run_complete_campaign import (  # type: ignore[no-redef]
        CampaignAlreadyRunning,
        campaign_lock,
        utc_now,
        write_status,
    )
    from run_continuation_campaign import (  # type: ignore[no-redef]
        canonical_payload_sha256,
        launch_record_paths,
        source_file_manifest,
        write_json_atomic,
    )
    from run_real_data import source_tree_fingerprint  # type: ignore[no-redef]


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = REPO_ROOT / "asoc" / "beta_recovery_plan.json"
DEFAULT_STATUS = REPO_ROOT / "storage" / "asoc_beta_recovery_status.json"
DEFAULT_LOCK = REPO_ROOT / "storage" / "asoc_campaign.lock"
DEFAULT_RECORD = REPO_ROOT / "storage" / "asoc_beta_recovery_record.json"
DEFAULT_LAUNCH_RECORDS = REPO_ROOT / "storage" / "asoc_launch_records"
PUBLICATION_ITERATIONS = "5"
PUBLICATION_TRAIN_EPOCHS = "300"
RETAINED_MAIN_CELLS = 123
SUPERSEDED_RELIABILITY_CELLS = 5
NEW_RELIABILITY_CELLS = 20
PUBLICATION_CELLS = 143
RECOVERY_ATTEMPT_STATUSES = frozenset(
    {"running", "failed", "interrupted", "completed"}
)
REQUIRED_RUN_KINDS = {
    0.0: "final_reliability_beta_0",
    0.1: "final_reliability_beta_0p1",
    0.5: "final_reliability_beta_0p5",
    1.0: "final_reliability_beta_1p0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--recovery-record", type=Path, default=DEFAULT_RECORD)
    parser.add_argument(
        "--launch-records-dir",
        type=Path,
        default=DEFAULT_LAUNCH_RECORDS,
    )
    parser.add_argument(
        "--python",
        default=os.environ.get("ASOC_PYTHON", sys.executable),
        help="Python executable forwarded to the audited beta launcher.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the frozen evidence and preview exactly 4 x 5 = 20 commands.",
    )
    return parser.parse_args()


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _portable(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def declared_step() -> dict[str, Any]:
    return {
        "id": "ushcn_beta_recovery",
        "label": "Corrected-source USHCN beta sweep (20 cells)",
        "command": ["bash", "scripts/asoc/beta_sweep.sh", "USHCN"],
        "expected_cells": NEW_RELIABILITY_CELLS,
        "expected_launch_records": len(EXPECTED_BETAS),
    }


def child_environment(*, python: str, dry_run: bool) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "ASOC_PYTHON": python,
            "ASOC_ITR": PUBLICATION_ITERATIONS,
            "ASOC_TRAIN_EPOCHS": PUBLICATION_TRAIN_EPOCHS,
            "DTAMI_C_ITR": PUBLICATION_ITERATIONS,
            "DTAMI_C_TRAIN_EPOCHS": PUBLICATION_TRAIN_EPOCHS,
            "ASOC_RUN_KIND": (
                "beta_recovery_preview" if dry_run else "final"
            ),
            "DTAMI_C_RUN_KIND": (
                "beta_recovery_preview_reliability"
                if dry_run
                else "final_reliability"
            ),
        }
    )
    return environment


def preview(args: argparse.Namespace, step: dict[str, Any]) -> int:
    completed = subprocess.run(
        [*step["command"], "--dry-run"],
        cwd=REPO_ROOT,
        env=child_environment(python=args.python, dry_run=True),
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
    observed = len([line for line in completed.stdout.splitlines() if line.strip()])
    if observed != NEW_RELIABILITY_CELLS:
        print(
            f"beta recovery preview emitted {observed}; "
            f"expected {NEW_RELIABILITY_CELLS}",
            file=sys.stderr,
        )
        return 1
    print("Beta recovery preview verified 4 x 5 = 20 new commands.")
    return 0


def initial_status(
    *,
    plan_gate: dict[str, Any],
    source_tree: dict[str, Any],
    model_sha256: str,
    step: dict[str, Any],
) -> dict[str, Any]:
    now = utc_now()
    return {
        "schema_version": 1,
        "workflow": "beta-recovery-campaign",
        "recovery_id": RECOVERY_ID,
        "status": "running",
        "started_at": now,
        "updated_at": now,
        "completed_at": None,
        "active_step": None,
        "recovery_plan": plan_gate,
        "pre_fix_source_tree_sha256": PRE_FIX_SOURCE_SHA256,
        "recovery_source_tree": source_tree,
        "corrected_model_sha256": model_sha256,
        "retained_main_cells": RETAINED_MAIN_CELLS,
        "superseded_reliability_cells": SUPERSEDED_RELIABILITY_CELLS,
        "new_reliability_cells": NEW_RELIABILITY_CELLS,
        "effective_publication_cells": PUBLICATION_CELLS,
        "steps": [
            {
                "id": step["id"],
                "label": step["label"],
                "expected_cells": step["expected_cells"],
                "expected_launch_records": step["expected_launch_records"],
                "status": "planned",
                "started_at": None,
                "completed_at": None,
                "exit_code": None,
                "launch_records": [],
                "observed_launch_records": [],
            }
        ],
    }


def existing_recovery_attempt(path: Path) -> str | None:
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
    if payload.get("workflow") != "beta-recovery-campaign":
        return "unverifiable"
    attempt_status = payload.get("status")
    if attempt_status in RECOVERY_ATTEMPT_STATUSES:
        return str(attempt_status)
    return "unverifiable"


def _cell_identity(cell: Any) -> tuple[str, str, int]:
    if not isinstance(cell, dict):
        raise ValueError("new beta launch contains a malformed cell")
    dataset = cell.get("dataset")
    model = cell.get("model")
    seed = cell.get("seed")
    if (
        not isinstance(dataset, str)
        or not isinstance(model, str)
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ValueError("new beta launch contains an invalid cell identity")
    return dataset, model, seed


def _cell_completed(cell: dict[str, Any]) -> bool:
    verification = cell.get("verification")
    return (
        cell.get("status") == "completed"
        and cell.get("exit_code") == 0
        and isinstance(verification, dict)
        and verification.get("status") == "passed"
    )


def _beta_from_record(record: dict[str, Any]) -> float:
    overrides = record.get("config_overrides")
    override = (
        overrides.get("dtami_c_beta")
        if isinstance(overrides, dict)
        else None
    )
    value = override.get("resolved") if isinstance(override, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("new beta launch has no valid dtami_c_beta override")
    return float(value)


def validate_new_launch_records(
    paths: set[Path],
    *,
    source_sha256: str,
) -> list[dict[str, Any]]:
    if len(paths) != len(REQUIRED_RUN_KINDS):
        raise ValueError(
            f"beta recovery created {len(paths)} launch records; "
            f"expected {len(REQUIRED_RUN_KINDS)}"
        )
    expected_identities = {
        ("USHCN", "DTAMI_C", seed) for seed in EXPECTED_SEEDS
    }
    observed_betas: set[float] = set()
    observed_run_kinds: set[str] = set()
    verified: list[dict[str, Any]] = []

    for path in sorted(paths):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"new beta launch is not a regular file: {path}")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"new beta launch is invalid: {path}") from error
        if not isinstance(record, dict):
            raise ValueError(f"new beta launch is not an object: {path}")
        beta = _beta_from_record(record)
        expected_run_kind = REQUIRED_RUN_KINDS.get(beta)
        controls = record.get("controls")
        cells = record.get("cells")
        if (
            expected_run_kind is None
            or beta in observed_betas
            or expected_run_kind in observed_run_kinds
            or record.get("schema_version") != 2
            or record.get("status") != "completed"
            or record.get("run_kind") != expected_run_kind
            or record.get("source_tree_sha256") != source_sha256
            or not isinstance(record.get("campaign_id"), str)
            or not record.get("campaign_id")
            or not isinstance(controls, dict)
            or controls.get("group") != "proposed"
            or controls.get("models") != ["DTAMI_C"]
            or controls.get("datasets") != ["USHCN"]
            or controls.get("iterations") != int(PUBLICATION_ITERATIONS)
            or tuple(controls.get("seeds", [])) != EXPECTED_SEEDS
            or controls.get("train_epochs") != int(PUBLICATION_TRAIN_EPOCHS)
            or not isinstance(cells, list)
            or len(cells) != len(EXPECTED_SEEDS)
        ):
            raise ValueError(f"new beta launch failed validation: {_portable(path)}")

        indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
        for cell in cells:
            identity = _cell_identity(cell)
            if identity in indexed or not _cell_completed(cell):
                raise ValueError(
                    f"new beta launch has a duplicate or failed cell: {_portable(path)}"
                )
            indexed[identity] = cell
        if set(indexed) != expected_identities:
            raise ValueError(
                f"new beta launch identities changed: {_portable(path)}"
            )

        observed_betas.add(beta)
        observed_run_kinds.add(expected_run_kind)
        verified.append(
            {
                "path": _portable(path),
                "sha256": sha256_file(path),
                "campaign_id": record["campaign_id"],
                "run_kind": expected_run_kind,
                "source_tree_sha256": source_sha256,
                "beta": beta,
                "cells": len(cells),
            }
        )

    if (
        observed_betas != set(EXPECTED_BETAS)
        or observed_run_kinds != set(REQUIRED_RUN_KINDS.values())
    ):
        raise ValueError("new beta launch panel is incomplete")
    return sorted(verified, key=lambda item: item["beta"])


def inventory_launch_records(paths: set[Path]) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for path in sorted(paths):
        if path.is_symlink() or not path.is_file():
            continue
        item: dict[str, Any] = {
            "path": _portable(path),
            "sha256": sha256_file(path),
        }
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            item["status"] = "unreadable"
        else:
            if isinstance(record, dict):
                item.update(
                    {
                        "campaign_id": record.get("campaign_id"),
                        "run_kind": record.get("run_kind"),
                        "source_tree_sha256": record.get("source_tree_sha256"),
                        "status": record.get("status"),
                        "cells": (
                            len(record["cells"])
                            if isinstance(record.get("cells"), list)
                            else None
                        ),
                    }
                )
                try:
                    item["beta"] = _beta_from_record(record)
                except ValueError:
                    item["beta"] = None
            else:
                item["status"] = "malformed"
        inventory.append(item)
    return inventory


def write_recovery_source_manifest(
    source_tree: dict[str, Any],
) -> dict[str, Any]:
    manifest = source_file_manifest()
    if manifest.get("source_tree_sha256") != source_tree.get("sha256"):
        raise ValueError("source changed while its recovery manifest was computed")
    path = (
        REPO_ROOT
        / "storage"
        / "source_snapshots"
        / f"post_beta_stability_fix_{source_tree['sha256'][:12]}.json"
    )
    expected = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    if not path.exists() and not path.is_symlink():
        try:
            write_json_atomic(path, manifest, overwrite=False)
        except FileExistsError:
            pass
    if path.is_symlink() or not path.is_file() or path.read_bytes() != expected:
        raise FileExistsError(
            f"refusing a missing or differing recovery source manifest: {path}"
        )
    return {
        "path": _portable(path),
        "sha256": sha256_file(path),
        "source_tree_sha256": source_tree["sha256"],
        "file_count": source_tree["file_count"],
    }


def build_recovery_record(
    *,
    plan_gate: dict[str, Any],
    model_sha256: str,
    source_tree: dict[str, Any],
    source_manifest: dict[str, Any],
    source_snapshot: dict[str, Any],
    launch_records: list[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "completed",
        "recovery_id": RECOVERY_ID,
        "reason": (
            "Supersede the complete failed beta=0 launch and replace the "
            "required USHCN beta panel under the DTAMI-C stability fix."
        ),
        "completed_at": utc_now(),
        "recovery_plan": plan_gate,
        "corrected_model_sha256": model_sha256,
        "source_transition": {
            "from_source_tree_sha256": PRE_FIX_SOURCE_SHA256,
            "to_source_tree_sha256": source_tree["sha256"],
            "allowed_nonuniform_fields": ["source_tree_sha256"],
            "post_recovery_source_manifest": source_manifest,
            "post_recovery_source_snapshot": source_snapshot,
        },
        "retained_main_cells": RETAINED_MAIN_CELLS,
        "new_reliability_cells": NEW_RELIABILITY_CELLS,
        "retained_launch_records": plan_gate["retained_launch_records"],
        "superseded_reliability_launch_records": [
            plan_gate["superseded_beta_launch"]
        ],
        "reliability_launch_records": launch_records,
    }
    payload["integrity"] = {
        "canonicalization": "UTF-8 JSON, sorted keys, compact separators",
        "payload_sha256": canonical_payload_sha256(payload),
    }
    return payload


def _mark_running_step(
    status: dict[str, Any],
    terminal: str,
    *,
    error: BaseException | None = None,
) -> None:
    now = utc_now()
    for state in status["steps"]:
        if state.get("status") != "running":
            continue
        state["status"] = terminal
        state["completed_at"] = state.get("completed_at") or now
        if error is not None:
            state["failure_type"] = type(error).__name__
            state["failure_message"] = str(error)
    status["active_step"] = None


def run_campaign(
    args: argparse.Namespace,
    *,
    step: dict[str, Any],
    plan_gate: dict[str, Any],
) -> int:
    status_path = _repo_path(args.status_file)
    record_path = _repo_path(args.recovery_record)
    if record_path.exists() or record_path.is_symlink():
        print(
            "refusing to overwrite existing beta recovery record: "
            f"{record_path}; a new audited recovery plan is required",
            file=sys.stderr,
        )
        return 1
    prior_attempt = existing_recovery_attempt(status_path)
    if prior_attempt is not None:
        print(
            "refusing to rerun existing beta recovery attempt "
            f"({prior_attempt}); a new audited recovery plan is required",
            file=sys.stderr,
        )
        return 1

    model_sha256 = corrected_model_sha256(plan_gate, repo_root=REPO_ROOT)
    source_tree = source_tree_fingerprint()
    if source_tree.get("sha256") == PRE_FIX_SOURCE_SHA256:
        raise BetaRecoveryPlanError(
            "recovery source still matches the failed beta=0 source"
        )

    status = initial_status(
        plan_gate=plan_gate,
        source_tree=source_tree,
        model_sha256=model_sha256,
        step=step,
    )
    write_status(status_path, status)
    records_root = _repo_path(args.launch_records_dir)
    environment = child_environment(python=args.python, dry_run=False)

    try:
        source_manifest = write_recovery_source_manifest(source_tree)
        source_snapshot = write_recovery_source_archive(
            source_tree,
            source_manifest,
        )
        status["recovery_source_manifest"] = source_manifest
        status["recovery_source_snapshot"] = source_snapshot
        write_status(status_path, status)
        if source_tree_fingerprint().get("sha256") != source_tree["sha256"]:
            raise RuntimeError("source tree changed before beta recovery")
        state = status["steps"][0]
        state["status"] = "running"
        state["started_at"] = utc_now()
        status["active_step"] = step["id"]
        write_status(status_path, status)

        before = launch_record_paths(records_root)
        completed = subprocess.run(
            step["command"],
            cwd=REPO_ROOT,
            env=environment,
            check=False,
        )
        after = launch_record_paths(records_root)
        new_paths = after - before
        state["exit_code"] = completed.returncode
        state["completed_at"] = utc_now()
        state["observed_launch_records"] = inventory_launch_records(new_paths)
        if completed.returncode != 0:
            state["status"] = "failed"
            status["active_step"] = None
            status["status"] = "failed"
            status["completed_at"] = utc_now()
            write_status(status_path, status)
            return completed.returncode

        state["launch_records"] = validate_new_launch_records(
            new_paths,
            source_sha256=source_tree["sha256"],
        )
        state["status"] = "completed"
        status["active_step"] = None
        write_status(status_path, status)

        if source_tree_fingerprint().get("sha256") != source_tree["sha256"]:
            raise RuntimeError("source tree changed during beta recovery")
        record = build_recovery_record(
            plan_gate=plan_gate,
            model_sha256=model_sha256,
            source_tree=source_tree,
            source_manifest=source_manifest,
            source_snapshot=source_snapshot,
            launch_records=state["launch_records"],
        )
        write_json_atomic(record_path, record, overwrite=False)
    except KeyboardInterrupt as error:
        _mark_running_step(status, "interrupted", error=error)
        status["status"] = "interrupted"
        status["completed_at"] = utc_now()
        write_status(status_path, status)
        return 130
    except Exception as error:
        _mark_running_step(status, "failed", error=error)
        status["status"] = "failed"
        status["completed_at"] = utc_now()
        status["failure_type"] = type(error).__name__
        status["failure_message"] = str(error)
        write_status(status_path, status)
        print(
            f"beta recovery failed: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    status["status"] = "completed"
    status["completed_at"] = utc_now()
    status["recovery_record"] = {
        "path": _portable(record_path),
        "sha256": sha256_file(record_path),
        "payload_sha256": record["integrity"]["payload_sha256"],
    }
    write_status(status_path, status)
    return 0


def main() -> int:
    args = parse_args()
    plan_path = _repo_path(args.plan)
    try:
        plan_gate = verify_plan(plan_path, repo_root=REPO_ROOT)
    except BetaRecoveryPlanError as error:
        print(f"invalid beta recovery plan: {error}", file=sys.stderr)
        return 2

    step = declared_step()
    if args.dry_run:
        try:
            corrected_model_sha256(plan_gate, repo_root=REPO_ROOT)
        except BetaRecoveryPlanError as error:
            print(f"beta recovery is not ready: {error}", file=sys.stderr)
            return 2
        return preview(args, step)

    try:
        with campaign_lock(_repo_path(args.lock_file)):
            return run_campaign(args, step=step, plan_gate=plan_gate)
    except CampaignAlreadyRunning as error:
        print(str(error), file=sys.stderr)
        return 2
    except BetaRecoveryPlanError as error:
        print(f"beta recovery is not ready: {error}", file=sys.stderr)
        return 2

def _load_recovery_source_manifest(
    reference: dict[str, Any],
    *,
    source_tree: dict[str, Any],
) -> list[dict[str, Any]]:
    expected_fields = {"path", "sha256", "source_tree_sha256", "file_count"}
    if not isinstance(reference, dict) or set(reference) != expected_fields:
        raise ValueError("recovery source manifest reference changed")
    raw_path = reference.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("recovery source manifest path is invalid")
    root = REPO_ROOT.resolve()
    unresolved = root / raw_path
    current = root
    pure = PurePosixPath(raw_path)
    if pure.is_absolute() or ".." in pure.parts or pure.as_posix() != raw_path:
        raise ValueError("recovery source manifest path is unsafe")
    for part in pure.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("recovery source manifest must be a regular file")
    path = unresolved.resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("recovery source manifest escapes the repository") from error
    if not path.is_file() or sha256_file(path) != reference.get("sha256"):
        raise ValueError("recovery source manifest SHA-256 changed")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("recovery source manifest is invalid") from error
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or set(manifest)
        != {"schema_version", "source_tree_sha256", "file_count", "files"}
        or manifest.get("schema_version") != 1
        or manifest.get("source_tree_sha256") != source_tree.get("sha256")
        or manifest.get("file_count") != source_tree.get("file_count")
        or reference.get("source_tree_sha256") != source_tree.get("sha256")
        or reference.get("file_count") != source_tree.get("file_count")
        or not isinstance(files, list)
        or len(files) != source_tree.get("file_count")
    ):
        raise ValueError("recovery source manifest header changed")

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "bytes"}:
            raise ValueError("recovery source manifest entry is malformed")
        name = entry.get("path")
        digest = entry.get("sha256")
        size = entry.get("bytes")
        if not isinstance(name, str) or not name:
            raise ValueError("recovery source manifest entry path is invalid")
        source_path = PurePosixPath(name)
        if (
            source_path.is_absolute()
            or ".." in source_path.parts
            or source_path.as_posix() != name
            or name in seen
            or not isinstance(digest, str)
            or len(digest) != 64
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
        ):
            raise ValueError("recovery source manifest entry changed")
        try:
            int(digest, 16)
        except ValueError as error:
            raise ValueError("recovery source manifest digest is invalid") from error
        seen.add(name)
        normalized.append({"path": name, "sha256": digest, "bytes": size})
    if [entry["path"] for entry in normalized] != sorted(seen):
        raise ValueError("recovery source manifest file order changed")
    return normalized


def _source_file_for_archive(entry: dict[str, Any]) -> Path:
    name = entry["path"]
    root = REPO_ROOT.resolve()
    current = root
    for part in PurePosixPath(name).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"source archive refuses symbolic link: {name}")
    try:
        resolved = current.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as error:
        raise ValueError(f"source archive path is invalid: {name}") from error
    if not resolved.is_file():
        raise ValueError(f"source archive path is not a regular file: {name}")
    stat_result = resolved.stat()
    if (
        stat_result.st_size != entry["bytes"]
        or sha256_file(resolved) != entry["sha256"]
    ):
        raise ValueError(f"source changed before archive creation: {name}")
    return resolved


def _write_archive_candidate(path: Path, files: list[dict[str, Any]]) -> None:
    with path.open("wb") as raw:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=9,
            fileobj=raw,
            mtime=0,
        ) as compressed:
            with tarfile.open(
                fileobj=compressed,
                mode="w",
                format=tarfile.GNU_FORMAT,
            ) as archive:
                for entry in files:
                    source = _source_file_for_archive(entry)
                    info = tarfile.TarInfo(entry["path"])
                    info.size = entry["bytes"]
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mode = 0o755 if source.stat().st_mode & 0o111 else 0o644
                    with source.open("rb") as stream:
                        archive.addfile(info, stream)
        raw.flush()
        os.fsync(raw.fileno())


def _verify_archive_members(path: Path, expected_names: list[str]) -> None:
    try:
        with tarfile.open(path, mode="r:gz") as archive:
            observed: list[str] = []
            for member in archive:
                name = member.name
                pure = PurePosixPath(name)
                if (
                    not name
                    or "\\" in name
                    or pure.is_absolute()
                    or ".." in pure.parts
                    or pure.as_posix() != name
                    or not member.isfile()
                ):
                    raise ValueError("recovery source archive contains an unsafe member")
                observed.append(name)
    except (OSError, EOFError, tarfile.TarError) as error:
        raise ValueError("recovery source archive is invalid") from error
    if observed != expected_names:
        raise ValueError("recovery source archive file set differs from its manifest")


def write_recovery_source_archive(
    source_tree: dict[str, Any],
    source_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Create an immutable, deterministic tar.gz of the exact source manifest."""
    files = _load_recovery_source_manifest(
        source_manifest,
        source_tree=source_tree,
    )
    target = (
        REPO_ROOT
        / "storage"
        / "source_snapshots"
        / f"post_beta_stability_fix_{source_tree['sha256'][:12]}.tar.gz"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=target.name + ".",
        suffix=".tmp",
        dir=target.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        _write_archive_candidate(temporary, files)
        candidate_sha256 = sha256_file(temporary)
        if target.exists() or target.is_symlink():
            if (
                target.is_symlink()
                or not target.is_file()
                or sha256_file(target) != candidate_sha256
            ):
                raise FileExistsError(
                    f"refusing to overwrite differing recovery source archive: {target}"
                )
        else:
            try:
                os.link(temporary, target)
            except FileExistsError:
                if (
                    target.is_symlink()
                    or not target.is_file()
                    or sha256_file(target) != candidate_sha256
                ):
                    raise FileExistsError(
                        "a differing recovery source archive won the install race"
                    )
    finally:
        temporary.unlink(missing_ok=True)

    if target.is_symlink() or not target.is_file():
        raise FileExistsError("recovery source archive is not a regular file")
    expected_names = [entry["path"] for entry in files]
    _verify_archive_members(target, expected_names)
    fingerprint = source_snapshot_fingerprint(target)
    if (
        fingerprint.get("sha256") != source_tree.get("sha256")
        or fingerprint.get("file_count") != source_tree.get("file_count")
    ):
        raise ValueError(
            "recovery source archive does not reproduce the recovery source tree"
        )
    return {
        "path": _portable(target),
        "sha256": sha256_file(target),
        "source_tree_sha256": source_tree["sha256"],
        "file_count": source_tree["file_count"],
    }


if __name__ == "__main__":
    raise SystemExit(main())

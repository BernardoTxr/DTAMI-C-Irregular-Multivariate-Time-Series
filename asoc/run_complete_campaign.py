#!/usr/bin/env python3
"""Run the predeclared ASOC publication campaign and publish live status.

This is intentionally only an orchestrator. The audited launchers remain the
source of model commands, per-cell records, environment checks, and artifact
verification. Importing this module never starts a campaign.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATUS = REPO_ROOT / "storage" / "asoc_campaign_status.json"
DEFAULT_LOCK = REPO_ROOT / "storage" / "asoc_campaign.lock"
PUBLICATION_ITERATIONS = "5"
PUBLICATION_TRAIN_EPOCHS = "300"
STEPS = (
    {
        "id": "final_panel",
        "label": "Eight fixed comparators (108 cells)",
        "command": ["bash", "scripts/asoc/run_final_comparators.sh"],
        "expected_cells": 108,
    },
    {
        "id": "dtami_c",
        "label": "DTAMI-C main campaign (15 cells)",
        "command": ["bash", "scripts/asoc/run_main.sh"],
        "expected_cells": 15,
    },
    {
        "id": "ushcn_beta",
        "label": "Required USHCN beta sweep (20 cells)",
        "command": ["bash", "scripts/asoc/beta_sweep.sh", "USHCN"],
        "expected_cells": 20,
    },
)


class CampaignAlreadyRunning(RuntimeError):
    """Raised when another complete-campaign process owns the lock."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = utc_now()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def initial_status() -> dict[str, Any]:
    now = utc_now()
    return {
        "schema_version": 1,
        "workflow": "complete-campaign",
        "status": "running",
        "started_at": now,
        "updated_at": now,
        "completed_at": None,
        "active_step": None,
        "expected_publication_cells": 143,
        "steps": [
            {
                "id": step["id"],
                "label": step["label"],
                "expected_cells": step["expected_cells"],
                "status": "planned",
                "started_at": None,
                "completed_at": None,
                "exit_code": None,
            }
            for step in STEPS
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK)
    parser.add_argument(
        "--python",
        default=os.environ.get("ASOC_PYTHON", sys.executable),
        help="Python executable forwarded to each audited launcher.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Preview and assert all 108/15/20 child commands without writing "
            "status, acquiring a lock, accessing datasets, or starting runs."
        ),
    )
    return parser.parse_args()


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def child_environment(*, python: str, dry_run: bool) -> dict[str, str]:
    """Pin publication controls instead of trusting inherited shell values."""
    environment = dict(os.environ)
    environment.update(
        {
            "ASOC_PYTHON": python,
            "ASOC_ITR": PUBLICATION_ITERATIONS,
            "ASOC_TRAIN_EPOCHS": PUBLICATION_TRAIN_EPOCHS,
            "DTAMI_C_ITR": PUBLICATION_ITERATIONS,
            "DTAMI_C_TRAIN_EPOCHS": PUBLICATION_TRAIN_EPOCHS,
            "ASOC_RUN_KIND": "campaign_preview" if dry_run else "final",
            "DTAMI_C_RUN_KIND": (
                "campaign_preview_reliability"
                if dry_run
                else "final_reliability"
            ),
        }
    )
    return environment


@contextmanager
def campaign_lock(path: Path) -> Iterator[None]:
    """Hold an advisory process lock; a crash releases it automatically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CampaignAlreadyRunning(
                f"another complete campaign owns {path}"
            ) from error
        os.ftruncate(descriptor, 0)
        os.write(
            descriptor,
            f"pid={os.getpid()} started_at={utc_now()}\n".encode("utf-8"),
        )
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def preview(args: argparse.Namespace) -> int:
    environment = child_environment(python=args.python, dry_run=True)
    print(
        "Preview only: final gates are not evaluated and no campaign state is written.",
        file=sys.stderr,
    )
    for step in STEPS:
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
            print(
                f"{step['id']} preview failed with code {completed.returncode}",
                file=sys.stderr,
            )
            return completed.returncode
        observed = len(
            [line for line in completed.stdout.splitlines() if line.strip()]
        )
        if observed != step["expected_cells"]:
            print(
                f"{step['id']} preview emitted {observed} commands; expected "
                f"{step['expected_cells']}",
                file=sys.stderr,
            )
            return 1
    print("Complete-campaign preview verified 108 + 15 + 20 = 143 commands.")
    return 0


def run_campaign(args: argparse.Namespace, status_path: Path) -> int:
    status = initial_status()
    write_status(status_path, status)
    environment = child_environment(python=args.python, dry_run=False)

    try:
        for index, step in enumerate(STEPS):
            state = status["steps"][index]
            state["status"] = "running"
            state["started_at"] = utc_now()
            status["active_step"] = step["id"]
            write_status(status_path, status)

            completed = subprocess.run(
                step["command"],
                cwd=REPO_ROOT,
                env=environment,
                check=False,
            )
            state["exit_code"] = completed.returncode
            state["completed_at"] = utc_now()
            if completed.returncode != 0:
                state["status"] = "failed"
                status["status"] = "failed"
                status["completed_at"] = utc_now()
                write_status(status_path, status)
                return completed.returncode
            state["status"] = "completed"
            write_status(status_path, status)
    except KeyboardInterrupt:
        active = status.get("active_step")
        for state in status["steps"]:
            if state["id"] == active and state["status"] == "running":
                state["status"] = "interrupted"
                state["completed_at"] = utc_now()
        status["status"] = "interrupted"
        status["completed_at"] = utc_now()
        write_status(status_path, status)
        return 130
    except Exception as error:
        active = status.get("active_step")
        for state in status["steps"]:
            if state["id"] == active and state["status"] == "running":
                state["status"] = "failed"
                state["completed_at"] = utc_now()
                state["failure_type"] = type(error).__name__
                state["failure_message"] = str(error)
        status["status"] = "failed"
        status["completed_at"] = utc_now()
        write_status(status_path, status)
        print(f"campaign launcher failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    status["status"] = "completed"
    status["active_step"] = None
    status["completed_at"] = utc_now()
    write_status(status_path, status)
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return preview(args)

    status_path = _repo_path(args.status_file)
    lock_path = _repo_path(args.lock_file)
    try:
        with campaign_lock(lock_path):
            return run_campaign(args, status_path)
    except CampaignAlreadyRunning as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

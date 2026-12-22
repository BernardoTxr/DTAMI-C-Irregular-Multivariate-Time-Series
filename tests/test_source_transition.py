from __future__ import annotations

import copy
import hashlib
import io
import json
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pytest

from asoc import source_transition as MODULE


DATASETS = ("P12", "HumanActivity", "USHCN")
SEEDS = (2024, 2025, 2026, 2027, 2028)
OLD_SNAPSHOT_MEMBERS = (
    ("asoc/legacy_source.py", b"synthetic pre-fix source\n"),
)
SOURCE_FILES = (
    {
        "path": "asoc/source_transition.py",
        "sha256": hashlib.sha256(b"transition module").hexdigest(),
        "bytes": len(b"transition module"),
    },
    {
        "path": "layers/Latent_ODE/utils.py",
        "sha256": hashlib.sha256(b"strictly positive scale").hexdigest(),
        "bytes": len(b"strictly positive scale"),
    },
)


def source_tree_sha256(files: tuple[dict[str, Any], ...]) -> str:
    digest = hashlib.sha256()
    for item in sorted(files, key=lambda value: value["path"]):
        digest.update(item["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(item["sha256"]))
        digest.update(b"\n")
    return digest.hexdigest()


OLD_SOURCE_FILES = tuple(
    {
        "path": path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    for path, content in OLD_SNAPSHOT_MEMBERS
)
OLD_SOURCE = source_tree_sha256(OLD_SOURCE_FILES)
NEW_SOURCE = source_tree_sha256(SOURCE_FILES)
RECOVERY_SNAPSHOT_MEMBERS = (
    ("asoc/recovery_marker.py", b"recovered source\n"),
    ("models/DTAMI_C.py", b"reviewed stability correction\n"),
)
RECOVERY_SOURCE_FILES = tuple(
    {
        "path": path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    for path, content in RECOVERY_SNAPSHOT_MEMBERS
)
RECOVERY_SOURCE = source_tree_sha256(RECOVERY_SOURCE_FILES)
CORRECTED_MODEL_SHA256 = hashlib.sha256(b"reviewed stability correction\n").hexdigest()


@dataclass
class TransitionFixture:
    repo: Path
    record_path: Path
    manifest_path: Path
    launches: dict[str, Path]


@dataclass
class RecoveryFixture:
    transition: TransitionFixture
    plan_gate: dict[str, Any]
    snapshot_path: Path


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def payload_sha256(value: dict[str, Any]) -> str:
    payload = dict(value)
    payload.pop("integrity", None)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def seal_transition(value: dict[str, Any]) -> None:
    value["integrity"] = {
        "canonicalization": "UTF-8 JSON, sorted keys, compact separators",
        "payload_sha256": payload_sha256(value),
    }


def model_cells(
    models: tuple[str, ...],
    *,
    failed_identity: tuple[str, str, int] | None = None,
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for model in models:
            model_seeds = (SEEDS[0],) if model == "LastObservation" else SEEDS
            for seed in model_seeds:
                failed = (dataset, model, seed) == failed_identity
                cells.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "seed": seed,
                        "status": "failed" if failed else "completed",
                        "exit_code": 1 if failed else 0,
                        "verification": {
                            "status": "failed" if failed else "passed",
                        },
                    }
                )
    return cells


def reliability_cells() -> list[dict[str, Any]]:
    return [
        {
            "dataset": "USHCN",
            "model": "DTAMI_C",
            "seed": seed,
            "status": "completed",
            "exit_code": 0,
            "verification": {"status": "passed"},
        }
        for seed in SEEDS
    ]


def write_launch(
    repo: Path,
    name: str,
    *,
    campaign_id: str,
    run_kind: str,
    source: str,
    status: str,
    cells: list[dict[str, Any]],
    beta: float | None = None,
    source_file_count: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    path = repo / "storage" / "asoc_launch_records" / f"{name}.json"
    record = {
        "schema_version": 2,
        "campaign_id": campaign_id,
        "run_kind": run_kind,
        "source_tree_sha256": source,
        "status": status,
        "cells": cells,
    }
    if source_file_count is not None:
        record["source_tree"] = {
            "sha256": source,
            "file_count": source_file_count,
        }
    if beta is not None:
        record["config_overrides"] = {
            "dtami_c_beta": {
                "resolved": beta,
            }
        }
    write_json(path, record)
    reference = {
        "path": path.relative_to(repo).as_posix(),
        "sha256": MODULE.sha256_file(path),
        "run_kind": run_kind,
        "source_tree_sha256": source,
    }
    return path, reference


def build_fixture(tmp_path: Path) -> TransitionFixture:
    repo = tmp_path / "repo"
    repo.mkdir()
    manifest_path = repo / "storage" / "source_snapshots" / "post_fix.json"
    write_json(
        manifest_path,
        {
            "schema_version": 1,
            "source_tree_sha256": NEW_SOURCE,
            "file_count": len(SOURCE_FILES),
            "files": list(SOURCE_FILES),
        },
    )
    manifest_reference = {
        "path": manifest_path.relative_to(repo).as_posix(),
        "sha256": MODULE.sha256_file(manifest_path),
        "source_tree_sha256": NEW_SOURCE,
        "file_count": len(SOURCE_FILES),
    }

    old_cells = model_cells(
        (*MODULE.RETAINED_MODELS, "Latent_ODE"),
        failed_identity=("P12", "Latent_ODE", 2024),
    )
    assert len(old_cells) == 108
    old_path, old_reference = write_launch(
        repo,
        "original_final",
        campaign_id="original-final",
        run_kind="final",
        source=OLD_SOURCE,
        status="failed",
        cells=old_cells,
        source_file_count=len(OLD_SNAPSHOT_MEMBERS),
    )
    latent_path, latent_reference = write_launch(
        repo,
        "latent_post_fix",
        campaign_id="latent-post-fix",
        run_kind="final",
        source=NEW_SOURCE,
        status="completed",
        cells=model_cells(("Latent_ODE",)),
    )
    dtami_path, dtami_reference = write_launch(
        repo,
        "dtami_main",
        campaign_id="dtami-main",
        run_kind="final",
        source=NEW_SOURCE,
        status="completed",
        cells=model_cells(("DTAMI_C",)),
    )

    beta_references: list[dict[str, Any]] = []
    launches = {
        "old": old_path,
        "latent": latent_path,
        "dtami": dtami_path,
    }
    for slug, beta in (("0", 0.0), ("0p1", 0.1), ("0p5", 0.5), ("1p0", 1.0)):
        path, reference = write_launch(
            repo,
            f"beta_{slug}",
            campaign_id=f"beta-{slug}",
            run_kind=f"final_reliability_beta_{slug}",
            source=NEW_SOURCE,
            status="completed",
            cells=reliability_cells(),
            beta=beta,
        )
        launches[f"beta_{slug}"] = path
        beta_references.append(reference)

    snapshot_path = (
        repo / "storage" / "source_snapshots" / "pre_latent_scale_fix.tar.gz"
    )
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(snapshot_path, mode="w:gz") as archive:
        for member_name, content in OLD_SNAPSHOT_MEMBERS:
            info = tarfile.TarInfo(member_name)
            info.size = len(content)
            info.mtime = 0
            archive.addfile(info, io.BytesIO(content))
    plan_path = repo / "asoc" / "continuation_plan.json"
    write_json(
        plan_path,
        {
            "schema_version": 1,
            "status": "frozen",
            "reason": "Synthetic failure-specific continuation.",
            "prior_launch_record": {
                "path": old_reference["path"],
                "sha256": old_reference["sha256"],
                "campaign_id": "original-final",
                "source_tree_sha256": OLD_SOURCE,
            },
            "prior_source_snapshot": {
                "path": snapshot_path.relative_to(repo).as_posix(),
                "sha256": MODULE.sha256_file(snapshot_path),
            },
            "datasets": list(DATASETS),
            "seeds": list(SEEDS),
            "retained_models": list(MODULE.RETAINED_MODELS),
            "superseded_model": "Latent_ODE",
            "allowed_final_candidate_subset": ["Latent_ODE"],
            "counts": {
                "prior_final_cells": 108,
                "retained_final_cells": 93,
                "superseded_final_cells": 15,
                "new_latent_ode_cells": 15,
                "new_dtami_c_cells": 15,
                "new_ushcn_beta_cells": 20,
                "new_cells": 50,
                "effective_publication_cells": 143,
            },
        },
    )
    plan_attestation = MODULE.verify_plan(plan_path, repo_root=repo)

    record = {
        "schema_version": 1,
        "status": "completed",
        "transition_id": "latent-ode-posterior-scale-floor-v1",
        "reason": "Synthetic exact-zero posterior-scale continuation.",
        "completed_at": "2026-10-28T18:00:00+00:00",
        "continuation_plan": plan_attestation,
        "source_transition": {
            "from_source_tree_sha256": OLD_SOURCE,
            "to_source_tree_sha256": NEW_SOURCE,
            "allowed_nonuniform_fields": ["source_tree_sha256"],
            "post_fix_source_manifest": manifest_reference,
        },
        "active_cohorts": [
            {
                "id": "retained-comparators",
                "role": "retained",
                "models": list(MODULE.RETAINED_MODELS),
                "launch_records": [old_reference],
                "source_tree_sha256": OLD_SOURCE,
                "expected_run_count": 93,
            },
            {
                "id": "latent-post-fix",
                "role": "replacement",
                "models": ["Latent_ODE"],
                "launch_records": [latent_reference],
                "source_tree_sha256": NEW_SOURCE,
                "expected_run_count": 15,
            },
            {
                "id": "dtami-main",
                "role": "new",
                "models": ["DTAMI_C"],
                "launch_records": [dtami_reference],
                "source_tree_sha256": NEW_SOURCE,
                "expected_run_count": 15,
            },
        ],
        "superseded_cohorts": [
            {
                "id": "latent-pre-fix",
                "models": ["Latent_ODE"],
                "launch_records": [old_reference],
                "source_tree_sha256": OLD_SOURCE,
                "expected_run_count": 15,
                "replaced_by": "latent-post-fix",
            }
        ],
        "reliability_launch_records": beta_references,
    }
    seal_transition(record)
    record_path = (
        repo / "storage" / "asoc_continuation_records" / "transition.json"
    )
    write_json(record_path, record)
    return TransitionFixture(
        repo=repo,
        record_path=record_path,
        manifest_path=manifest_path,
        launches=launches,
    )


def build_recovery_fixture(tmp_path: Path) -> RecoveryFixture:
    transition = build_fixture(tmp_path)
    repo = transition.repo

    recovery_manifest_path = (
        repo / "storage" / "source_snapshots" / "post_beta_recovery.json"
    )
    write_json(
        recovery_manifest_path,
        {
            "schema_version": 1,
            "source_tree_sha256": RECOVERY_SOURCE,
            "file_count": len(RECOVERY_SOURCE_FILES),
            "files": list(RECOVERY_SOURCE_FILES),
        },
    )
    recovery_manifest_ref = {
        "path": recovery_manifest_path.relative_to(repo).as_posix(),
        "sha256": MODULE.sha256_file(recovery_manifest_path),
        "source_tree_sha256": RECOVERY_SOURCE,
        "file_count": len(RECOVERY_SOURCE_FILES),
    }
    snapshot_path = (
        repo / "storage" / "source_snapshots" / "post_beta_recovery.tar.gz"
    )
    with tarfile.open(snapshot_path, mode="w:gz") as archive:
        for member_name, content in RECOVERY_SNAPSHOT_MEMBERS:
            info = tarfile.TarInfo(member_name)
            info.size = len(content)
            info.mtime = 0
            archive.addfile(info, io.BytesIO(content))
    snapshot_ref = {
        "path": snapshot_path.relative_to(repo).as_posix(),
        "sha256": MODULE.sha256_file(snapshot_path),
        "source_tree_sha256": RECOVERY_SOURCE,
        "file_count": len(RECOVERY_SOURCE_FILES),
    }

    def retained_reference(
        key: str, cohort: str, model: str
    ) -> dict[str, Any]:
        path = transition.launches[key]
        launch = read_json(path)
        return {
            "cohort": cohort,
            "path": path.relative_to(repo).as_posix(),
            "sha256": MODULE.sha256_file(path),
            "campaign_id": launch["campaign_id"],
            "run_kind": "final",
            "source_tree_sha256": NEW_SOURCE,
            "model": model,
            "cells": 15,
        }

    retained = [
        retained_reference("latent", "latent-post-fix", "Latent_ODE"),
        retained_reference("dtami", "dtami-main", "DTAMI_C"),
    ]

    failed_path = transition.launches["beta_0"]
    failed_launch = read_json(failed_path)
    failed_launch["status"] = "failed"
    failed_cell = next(
        cell for cell in failed_launch["cells"] if cell["seed"] == 2025
    )
    failed_cell.update(
        status="failed",
        exit_code=1,
        verification={"status": "failed", "process_exit_code": 1},
    )
    write_json(failed_path, failed_launch)
    failure_path = repo / "storage" / "results" / "failed-beta-0.json"
    write_json(failure_path, {"run_status": "failed"})
    superseded_beta = {
        "path": failed_path.relative_to(repo).as_posix(),
        "sha256": MODULE.sha256_file(failed_path),
        "campaign_id": failed_launch["campaign_id"],
        "run_kind": "final_reliability_beta_0",
        "source_tree_sha256": NEW_SOURCE,
        "beta": 0.0,
        "cells": 5,
        "completed_seeds": [2024, 2026, 2027, 2028],
        "failed_seed": 2025,
        "failure_metadata": {
            "path": failure_path.relative_to(repo).as_posix(),
            "sha256": MODULE.sha256_file(failure_path),
        },
    }
    transition.launches["failed_beta"] = failed_path

    reliability_refs: list[dict[str, Any]] = []
    for slug, beta in (
        ("0", 0.0),
        ("0p1", 0.1),
        ("0p5", 0.5),
        ("1p0", 1.0),
    ):
        path, reference = write_launch(
            repo,
            f"recovery_beta_{slug}",
            campaign_id=f"recovery-beta-{slug}",
            run_kind=f"final_reliability_beta_{slug}",
            source=RECOVERY_SOURCE,
            status="completed",
            cells=reliability_cells(),
            beta=beta,
        )
        reference.update(
            campaign_id=f"recovery-beta-{slug}",
            beta=beta,
            cells=5,
        )
        transition.launches[f"beta_{slug}"] = path
        reliability_refs.append(reference)

    original_path = transition.launches["old"]
    continuation_gate = {
        "prior_source_tree_sha256": OLD_SOURCE,
        "prior_launch_record_path": original_path.relative_to(repo).as_posix(),
        "prior_launch_record_sha256": MODULE.sha256_file(original_path),
    }
    plan_path = repo / "asoc" / "beta_recovery_plan.json"
    write_json(plan_path, {"schema_version": 1, "status": "synthetic"})
    plan_gate = {
        "verified": True,
        "recovery_id": MODULE.RECOVERY_ID,
        "path": plan_path.relative_to(repo).as_posix(),
        "sha256": MODULE.sha256_file(plan_path),
        "continuation_plan": continuation_gate,
        "pre_fix_source": {
            "source_tree_sha256": NEW_SOURCE,
        },
        "required_model_fix": {
            "path": "models/DTAMI_C.py",
            "pre_fix_sha256": hashlib.sha256(b"pre-fix").hexdigest(),
            "expected_post_fix_sha256": CORRECTED_MODEL_SHA256,
            "contract": "Synthetic reviewed stability correction.",
        },
        "retained_launch_records": retained,
        "superseded_beta_launch": superseded_beta,
    }
    record = {
        "schema_version": 1,
        "status": "completed",
        "recovery_id": MODULE.RECOVERY_ID,
        "reason": "Synthetic completed beta stability recovery.",
        "completed_at": "2026-10-29T12:00:00+00:00",
        "recovery_plan": plan_gate,
        "corrected_model_sha256": CORRECTED_MODEL_SHA256,
        "source_transition": {
            "from_source_tree_sha256": NEW_SOURCE,
            "to_source_tree_sha256": RECOVERY_SOURCE,
            "allowed_nonuniform_fields": ["source_tree_sha256"],
            "post_recovery_source_manifest": recovery_manifest_ref,
            "post_recovery_source_snapshot": snapshot_ref,
        },
        "retained_main_cells": 123,
        "new_reliability_cells": 20,
        "retained_launch_records": retained,
        "superseded_reliability_launch_records": [superseded_beta],
        "reliability_launch_records": reliability_refs,
    }
    seal_transition(record)
    write_json(transition.record_path, record)
    return RecoveryFixture(
        transition=transition,
        plan_gate=plan_gate,
        snapshot_path=snapshot_path,
    )


def rows_for_recovery_fixture(fixture: RecoveryFixture) -> list[dict[str, Any]]:
    transition = fixture.transition
    rows: list[dict[str, Any]] = []
    specs = (
        ("old", "final", OLD_SOURCE),
        ("latent", "final", NEW_SOURCE),
        ("dtami", "final", NEW_SOURCE),
        ("failed_beta", "reliability", NEW_SOURCE),
        ("beta_0", "reliability", RECOVERY_SOURCE),
        ("beta_0p1", "reliability", RECOVERY_SOURCE),
        ("beta_0p5", "reliability", RECOVERY_SOURCE),
        ("beta_1p0", "reliability", RECOVERY_SOURCE),
    )
    for key, campaign, source in specs:
        path = transition.launches[key]
        launch = read_json(path)
        beta = (
            launch.get("config_overrides", {})
            .get("dtami_c_beta", {})
            .get("resolved", "")
        )
        for cell in launch["cells"]:
            rows.append(
                {
                    "campaign": campaign,
                    "campaign_id": launch["campaign_id"],
                    "launch_record_path": path.relative_to(transition.repo).as_posix(),
                    "dataset": cell["dataset"],
                    "model": cell["model"],
                    "seed": cell["seed"],
                    "beta": beta,
                    "source_tree_sha256": source,
                }
            )
    return rows


def rows_for_fixture(fixture: TransitionFixture) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, campaign, source in (
        ("old", "final", OLD_SOURCE),
        ("latent", "final", NEW_SOURCE),
        ("dtami", "final", NEW_SOURCE),
        ("beta_0", "reliability", NEW_SOURCE),
        ("beta_0p1", "reliability", NEW_SOURCE),
        ("beta_0p5", "reliability", NEW_SOURCE),
        ("beta_1p0", "reliability", NEW_SOURCE),
    ):
        launch = read_json(fixture.launches[key])
        launch_path = fixture.launches[key].relative_to(fixture.repo).as_posix()
        launch_beta = (
            launch.get("config_overrides", {})
            .get("dtami_c_beta", {})
            .get("resolved", "")
        )
        for cell in launch["cells"]:
            rows.append(
                {
                    "campaign": campaign,
                    "campaign_id": launch["campaign_id"],
                    "launch_record_path": launch_path,
                    "dataset": cell["dataset"],
                    "model": cell["model"],
                    "seed": cell["seed"],
                    "beta": launch_beta,
                    "source_tree_sha256": source,
                }
            )
    return rows


def update_references(value: Any, path: str, sha256: str) -> None:
    if isinstance(value, dict):
        if value.get("path") == path and "sha256" in value:
            value["sha256"] = sha256
        for child in value.values():
            update_references(child, path, sha256)
    elif isinstance(value, list):
        for child in value:
            update_references(child, path, sha256)


def mutate_launch_and_reseal(
    fixture: TransitionFixture,
    key: str,
    mutation: Callable[[dict[str, Any]], None],
) -> None:
    path = fixture.launches[key]
    launch = read_json(path)
    mutation(launch)
    write_json(path, launch)
    record = read_json(fixture.record_path)
    update_references(
        record,
        path.relative_to(fixture.repo).as_posix(),
        MODULE.sha256_file(path),
    )
    seal_transition(record)
    write_json(fixture.record_path, record)


def test_verifies_and_applies_exact_transition(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )

    assert attestation["verified"] is True
    assert attestation["record_sha256"] == MODULE.sha256_file(fixture.record_path)
    assert attestation["from_source_tree_sha256"] == OLD_SOURCE
    assert attestation["to_source_tree_sha256"] == NEW_SOURCE
    assert [item["id"] for item in attestation["active_cohorts"]] == [
        "retained-comparators",
        "latent-post-fix",
        "dtami-main",
    ]

    rows = rows_for_fixture(fixture)
    MODULE.apply_transition_to_rows(rows, attestation)

    counts = Counter(row["source_transition_cohort"] for row in rows)
    assert counts == {
        "retained-comparators": 93,
        "latent-post-fix": 15,
        "dtami-main": 15,
        "latent-pre-fix": 15,
        "ushcn-beta-post-fix": 20,
    }
    superseded = [
        row for row in rows if row["source_transition_cohort"] == "latent-pre-fix"
    ]
    assert all(row["original_campaign"] == "final" for row in superseded)
    assert all(row["campaign"] == "superseded" for row in superseded)
    assert all(
        row["campaign"] == "final"
        for row in rows
        if row["source_transition_cohort"]
        in {"retained-comparators", "latent-post-fix", "dtami-main"}
    )


def test_rejects_transition_payload_tampering(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    record = read_json(fixture.record_path)
    record["reason"] = "Changed without refreshing the integrity digest."
    write_json(fixture.record_path, record)

    with pytest.raises(MODULE.SourceTransitionError, match="payload hash"):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_rejects_changed_launch_record_bytes(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    launch = read_json(fixture.launches["latent"])
    launch["campaign_id"] = "changed-after-transition-was-sealed"
    write_json(fixture.launches["latent"], launch)

    with pytest.raises(MODULE.SourceTransitionError, match="launch record hash changed"):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_rejects_broadened_nonuniform_scope_after_resealing(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    record = read_json(fixture.record_path)
    record["source_transition"]["allowed_nonuniform_fields"] = [
        "source_tree_sha256",
        "campaign_config_sha256",
    ]
    seal_transition(record)
    write_json(fixture.record_path, record)

    with pytest.raises(MODULE.SourceTransitionError, match="scope"):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_apply_is_atomic_when_an_active_row_is_missing(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )
    rows = rows_for_fixture(fixture)
    rows.remove(
        next(
            row
            for row in rows
            if row["campaign"] == "final"
            and row["model"] == "DTAMI_C"
            and row["dataset"] == "P12"
        )
    )

    with pytest.raises(MODULE.SourceTransitionError, match="active cohort count"):
        MODULE.apply_transition_to_rows(rows, attestation)

    assert all("source_transition_cohort" not in row for row in rows)
    assert all("original_campaign" not in row for row in rows)


def test_rejects_noncompleted_cell_in_active_launch(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)

    def fail_cell(launch: dict[str, Any]) -> None:
        launch["cells"][0].update(
            status="failed",
            exit_code=1,
            verification={"status": "failed"},
        )

    mutate_launch_and_reseal(fixture, "latent", fail_cell)

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_rejects_duplicate_identity_in_active_launch(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)

    def duplicate_identity(launch: dict[str, Any]) -> None:
        launch["cells"][-1] = copy.deepcopy(launch["cells"][0])

    mutate_launch_and_reseal(fixture, "latent", duplicate_identity)

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_rejects_failed_retained_comparator_cell(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)

    def fail_retained_cell(launch: dict[str, Any]) -> None:
        target = next(cell for cell in launch["cells"] if cell["model"] == "GRU_D")
        target.update(
            status="failed",
            exit_code=1,
            verification={"status": "failed"},
        )

    mutate_launch_and_reseal(fixture, "old", fail_retained_cell)

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_rejects_manifest_whose_entries_do_not_match_source_tree(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    manifest = read_json(fixture.manifest_path)
    manifest["files"][0]["sha256"] = hashlib.sha256(b"tampered").hexdigest()
    write_json(fixture.manifest_path, manifest)
    record = read_json(fixture.record_path)
    manifest_ref = record["source_transition"]["post_fix_source_manifest"]
    manifest_ref["sha256"] = MODULE.sha256_file(fixture.manifest_path)
    seal_transition(record)
    write_json(fixture.record_path, record)

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_rejects_symlinked_source_manifest(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    link = fixture.manifest_path.with_name("linked_manifest.json")
    link.symlink_to(fixture.manifest_path.name)
    record = read_json(fixture.record_path)
    manifest_ref = record["source_transition"]["post_fix_source_manifest"]
    manifest_ref["path"] = link.relative_to(fixture.repo).as_posix()
    manifest_ref["sha256"] = MODULE.sha256_file(fixture.manifest_path)
    seal_transition(record)
    write_json(fixture.record_path, record)

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    original = fixture.record_path.read_text(encoding="utf-8").lstrip()
    assert original.startswith("{")
    fixture.record_path.write_text(
        '{"status":"not-completed",' + original[1:],
        encoding="utf-8",
    )

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_record_outside_repository_raises_transition_error(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    outside = tmp_path / "outside-transition.json"
    outside.write_bytes(fixture.record_path.read_bytes())

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.verify_transition_record(outside, repo_root=fixture.repo)


def test_apply_rejects_missing_reliability_launch_path_coverage(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )
    rows = rows_for_fixture(fixture)
    first_path = attestation["reliability_launch_records"][0]["path"]
    missing_path = attestation["reliability_launch_records"][-1]["path"]
    for row in rows:
        if row["launch_record_path"] == missing_path:
            row["launch_record_path"] = first_path

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.apply_transition_to_rows(rows, attestation)


def test_apply_rejects_unbound_ushcn_reliability_row(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )
    rows = rows_for_fixture(fixture)
    rows.append(
        {
            "campaign": "reliability",
            "campaign_id": "rogue-beta",
            "launch_record_path": (
                "storage/asoc_launch_records/rogue_final_reliability.json"
            ),
            "dataset": "USHCN",
            "model": "DTAMI_C",
            "seed": 2024,
            "beta": 0.5,
            "source_tree_sha256": NEW_SOURCE,
        }
    )

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.apply_transition_to_rows(rows, attestation)



@pytest.mark.parametrize("scope", ("active", "superseded", "reliability"))
def test_apply_rejects_mismatched_launch_campaign_id(
    tmp_path: Path,
    scope: str,
) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )
    rows = rows_for_fixture(fixture)
    if scope == "active":
        target = next(
            row
            for row in rows
            if row["campaign"] == "final" and row["model"] == "DTAMI_C"
        )
    elif scope == "superseded":
        old_path = attestation["superseded_cohorts"][0]["launch_records"][0]["path"]
        target = next(
            row
            for row in rows
            if row["campaign"] == "final"
            and row["model"] == "Latent_ODE"
            and row["launch_record_path"] == old_path
        )
    else:
        target = next(row for row in rows if row["campaign"] == "reliability")
    target["campaign_id"] = "wrong-campaign"

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.apply_transition_to_rows(rows, attestation)

    assert all("source_transition_cohort" not in row for row in rows)
    assert all("original_campaign" not in row for row in rows)


def test_rejects_reliability_launch_declared_beta_mismatch(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)

    def change_declared_beta(launch: dict[str, Any]) -> None:
        launch["config_overrides"]["dtami_c_beta"]["resolved"] = 0.5

    mutate_launch_and_reseal(fixture, "beta_1p0", change_declared_beta)

    with pytest.raises(MODULE.SourceTransitionError, match="beta"):
        MODULE.verify_transition_record(fixture.record_path, repo_root=fixture.repo)


def test_apply_rejects_reliability_row_beta_mismatch(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )
    rows = rows_for_fixture(fixture)
    target = next(row for row in rows if row["campaign"] == "reliability")
    target["beta"] = 999.0

    with pytest.raises(MODULE.SourceTransitionError, match="beta"):
        MODULE.apply_transition_to_rows(rows, attestation)


def test_apply_rejects_non_ushcn_row_on_attested_reliability_path(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )
    rows = rows_for_fixture(fixture)
    target = next(row for row in rows if row["campaign"] == "reliability")
    target["dataset"] = "P12"

    with pytest.raises(MODULE.SourceTransitionError):
        MODULE.apply_transition_to_rows(rows, attestation)


def test_apply_rejects_duplicate_seed_within_reliability_launch(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)
    attestation = MODULE.verify_transition_record(
        fixture.record_path, repo_root=fixture.repo
    )
    rows = rows_for_fixture(fixture)
    launch_path = attestation["reliability_launch_records"][0]["path"]
    launch_rows = [
        row
        for row in rows
        if row.get("launch_record_path") == launch_path
    ]
    launch_rows[1]["seed"] = launch_rows[0]["seed"]

    with pytest.raises(MODULE.SourceTransitionError, match="identities"):
        MODULE.apply_transition_to_rows(rows, attestation)


def verify_recovery_fixture(
    fixture: RecoveryFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    monkeypatch.setattr(
        MODULE,
        "verify_recovery_plan",
        lambda _path, *, repo_root: fixture.plan_gate,
    )
    return MODULE.verify_transition_record(
        fixture.transition.record_path,
        repo_root=fixture.transition.repo,
    )


def test_verifies_and_applies_exact_beta_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = build_recovery_fixture(tmp_path)
    attestation = verify_recovery_fixture(fixture, monkeypatch)

    assert attestation["transition_id"] == MODULE.RECOVERY_ID
    assert attestation["original_source_tree_sha256"] == OLD_SOURCE
    assert attestation["from_source_tree_sha256"] == NEW_SOURCE
    assert attestation["to_source_tree_sha256"] == RECOVERY_SOURCE
    assert attestation["pre_guard_model_sha256"] == fixture.plan_gate[
        "required_model_fix"
    ]["pre_fix_sha256"]
    assert attestation["corrected_model_sha256"] == CORRECTED_MODEL_SHA256
    assert attestation["post_fix_source_snapshot"]["sha256"] == MODULE.sha256_file(
        fixture.snapshot_path
    )

    rows = rows_for_recovery_fixture(fixture)
    MODULE.apply_transition_to_rows(rows, attestation)
    counts = Counter(row["source_transition_cohort"] for row in rows)
    assert counts == {
        "retained-comparators": 93,
        "latent-pre-fix": 15,
        "latent-post-fix": 15,
        "dtami-main": 15,
        MODULE.SUPERSEDED_BETA_COHORT: 5,
        MODULE.RECOVERY_BETA_COHORT: 20,
    }
    old_beta = [
        row
        for row in rows
        if row["source_transition_cohort"] == MODULE.SUPERSEDED_BETA_COHORT
    ]
    assert {row["seed"] for row in old_beta} == set(SEEDS)
    assert {row["campaign"] for row in old_beta} == {"superseded"}
    assert {row["original_campaign"] for row in old_beta} == {"reliability"}
    recovered = [
        row
        for row in rows
        if row["source_transition_cohort"] == MODULE.RECOVERY_BETA_COHORT
    ]
    assert len(recovered) == 20
    assert {row["source_tree_sha256"] for row in recovered} == {RECOVERY_SOURCE}


def test_rejects_invalid_pre_guard_model_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = build_recovery_fixture(tmp_path)
    fixture.plan_gate["required_model_fix"]["pre_fix_sha256"] = "not-a-sha256"
    record = read_json(fixture.transition.record_path)
    record["recovery_plan"] = fixture.plan_gate
    seal_transition(record)
    write_json(fixture.transition.record_path, record)

    with pytest.raises(MODULE.SourceTransitionError, match="model hashes"):
        verify_recovery_fixture(fixture, monkeypatch)


def test_rejects_tampered_corrected_model_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = build_recovery_fixture(tmp_path)
    record = read_json(fixture.transition.record_path)
    record["corrected_model_sha256"] = hashlib.sha256(b"rogue model").hexdigest()
    seal_transition(record)
    write_json(fixture.transition.record_path, record)

    with pytest.raises(MODULE.SourceTransitionError, match="model hash"):
        verify_recovery_fixture(fixture, monkeypatch)


def test_rejects_tampered_recovery_source_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = build_recovery_fixture(tmp_path)
    fixture.snapshot_path.write_bytes(fixture.snapshot_path.read_bytes() + b"tamper")

    with pytest.raises(MODULE.SourceTransitionError, match="snapshot changed"):
        verify_recovery_fixture(fixture, monkeypatch)


@pytest.mark.parametrize("tamper", ("failed", "partial", "duplicate"))
def test_rejects_invalid_recovered_beta_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
) -> None:
    fixture = build_recovery_fixture(tmp_path)
    path = fixture.transition.launches["beta_0p5"]
    launch = read_json(path)
    if tamper == "failed":
        launch["cells"][0].update(
            status="failed",
            exit_code=1,
            verification={"status": "failed"},
        )
    elif tamper == "partial":
        launch["cells"].pop()
    else:
        launch["cells"][-1] = copy.deepcopy(launch["cells"][0])
    write_json(path, launch)
    record = read_json(fixture.transition.record_path)
    update_references(
        record,
        path.relative_to(fixture.transition.repo).as_posix(),
        MODULE.sha256_file(path),
    )
    seal_transition(record)
    write_json(fixture.transition.record_path, record)

    with pytest.raises(MODULE.SourceTransitionError):
        verify_recovery_fixture(fixture, monkeypatch)


def test_apply_rejects_duplicate_superseded_beta_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = build_recovery_fixture(tmp_path)
    attestation = verify_recovery_fixture(fixture, monkeypatch)
    rows = rows_for_recovery_fixture(fixture)
    failed_path = fixture.transition.launches["failed_beta"].relative_to(
        fixture.transition.repo
    ).as_posix()
    failed_rows = [
        row for row in rows if row["launch_record_path"] == failed_path
    ]
    failed_rows[-1]["seed"] = failed_rows[0]["seed"]

    with pytest.raises(MODULE.SourceTransitionError, match="superseded beta identities"):
        MODULE.apply_transition_to_rows(rows, attestation)
    assert all("source_transition_cohort" not in row for row in rows)

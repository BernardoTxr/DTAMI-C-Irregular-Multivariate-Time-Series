import copy
import io
import json
import tarfile
from pathlib import Path

import pytest

from asoc.continuation_plan import (
    EXPECTED_DATASETS,
    EXPECTED_SEEDS,
    RETAINED_MODELS,
    SUPERSEDED_MODEL,
    ContinuationPlanError,
    sha256_file,
    source_snapshot_fingerprint,
    verify_plan,
)


EXPECTED_COUNTS = {
    "prior_final_cells": 108,
    "retained_final_cells": 93,
    "superseded_final_cells": 15,
    "new_latent_ode_cells": 15,
    "new_dtami_c_cells": 15,
    "new_ushcn_beta_cells": 20,
    "new_cells": 50,
    "effective_publication_cells": 143,
}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def completed_cell(dataset: str, model: str, seed: int) -> dict:
    return {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "status": "completed",
        "exit_code": 0,
        "verification": {"status": "passed"},
    }


def prior_record(source_sha256: str, source_file_count: int) -> dict:
    cells = []
    for dataset in EXPECTED_DATASETS:
        cells.append(completed_cell(dataset, "LastObservation", EXPECTED_SEEDS[0]))
        for model in RETAINED_MODELS[1:]:
            for seed in EXPECTED_SEEDS:
                cells.append(completed_cell(dataset, model, seed))
        for seed in EXPECTED_SEEDS:
            cells.append(completed_cell(dataset, SUPERSEDED_MODEL, seed))

    failed = next(
        cell
        for cell in cells
        if (cell["dataset"], cell["model"], cell["seed"])
        == ("P12", SUPERSEDED_MODEL, 2024)
    )
    failed.update(
        status="failed",
        exit_code=1,
        verification={"status": "failed"},
    )
    return {
        "schema_version": 2,
        "campaign_id": "prior-campaign",
        "run_kind": "final",
        "status": "failed",
        "source_tree_sha256": source_sha256,
        "source_tree": {
            "sha256": source_sha256,
            "file_count": source_file_count,
        },
        "cells": cells,
    }


def write_snapshot(
    path: Path,
    members: list[tuple[str, bytes, bytes]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = members or [
        ("main.py", b"print('snapshot')\n", tarfile.REGTYPE),
        ("asoc/config.json", b"{}\n", tarfile.REGTYPE),
    ]
    with tarfile.open(path, mode="w:gz") as archive:
        for name, content, member_type in values:
            info = tarfile.TarInfo(name)
            info.type = member_type
            info.mtime = 0
            if member_type == tarfile.REGTYPE:
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
            else:
                info.linkname = "main.py"
                archive.addfile(info)


def build_fixture(tmp_path: Path) -> tuple[Path, Path, dict, dict]:
    repo_root = tmp_path / "repo"
    prior_path = repo_root / "storage" / "asoc_launch_records" / "prior.json"
    snapshot_path = repo_root / "storage" / "source_snapshots" / "prior.tar.gz"
    write_snapshot(snapshot_path)
    snapshot_tree = source_snapshot_fingerprint(snapshot_path)
    prior = prior_record(
        snapshot_tree["sha256"],
        snapshot_tree["file_count"],
    )
    write_json(prior_path, prior)

    plan = {
        "schema_version": 1,
        "status": "frozen",
        "reason": "failure-specific continuation",
        "prior_launch_record": {
            "path": prior_path.relative_to(repo_root).as_posix(),
            "sha256": sha256_file(prior_path),
            "campaign_id": "prior-campaign",
            "source_tree_sha256": snapshot_tree["sha256"],
        },
        "prior_source_snapshot": {
            "path": snapshot_path.relative_to(repo_root).as_posix(),
            "sha256": sha256_file(snapshot_path),
        },
        "datasets": list(EXPECTED_DATASETS),
        "seeds": list(EXPECTED_SEEDS),
        "retained_models": list(RETAINED_MODELS),
        "superseded_model": SUPERSEDED_MODEL,
        "allowed_final_candidate_subset": [SUPERSEDED_MODEL],
        "counts": EXPECTED_COUNTS,
    }
    plan_path = repo_root / "asoc" / "continuation_plan.json"
    write_json(plan_path, plan)
    return repo_root, plan_path, plan, prior


def rewrite_prior(
    repo_root: Path,
    plan_path: Path,
    plan: dict,
    prior: dict,
) -> None:
    prior_path = repo_root / plan["prior_launch_record"]["path"]
    write_json(prior_path, prior)
    plan["prior_launch_record"]["sha256"] = sha256_file(prior_path)
    write_json(plan_path, plan)


def test_valid_plan_verifies_exact_scope_and_evidence(tmp_path: Path) -> None:
    repo_root, plan_path, _plan, _prior = build_fixture(tmp_path)

    gate = verify_plan(
        plan_path,
        repo_root=repo_root,
        requested_models=[SUPERSEDED_MODEL],
        requested_datasets=list(EXPECTED_DATASETS),
        requested_seeds=list(EXPECTED_SEEDS),
    )

    assert gate["verified"] is True
    assert gate["path"] == "asoc/continuation_plan.json"
    assert gate["sha256"] == sha256_file(plan_path)
    assert gate["prior_launch_record_path"] == (
        "storage/asoc_launch_records/prior.json"
    )
    assert (
        gate["prior_source_tree_sha256"]
        == gate["prior_source_snapshot_tree_sha256"]
    )
    assert gate["prior_source_snapshot_file_count"] == 2
    assert gate["allowed_final_candidate_subset"] == [SUPERSEDED_MODEL]
    assert gate["retained_cells"] == 93
    assert gate["superseded_cells"] == 15
    assert gate["new_cells"] == 50


def test_tampered_prior_record_is_rejected_before_parsing(tmp_path: Path) -> None:
    repo_root, plan_path, plan, _prior = build_fixture(tmp_path)
    prior_path = repo_root / plan["prior_launch_record"]["path"]
    prior_path.write_bytes(prior_path.read_bytes() + b"\n")

    with pytest.raises(ContinuationPlanError, match="SHA-256 does not match"):
        verify_plan(plan_path, repo_root=repo_root)


def test_duplicate_prior_identity_is_rejected(tmp_path: Path) -> None:
    repo_root, plan_path, plan, prior = build_fixture(tmp_path)
    prior = copy.deepcopy(prior)
    prior["cells"][-1] = copy.deepcopy(prior["cells"][0])
    rewrite_prior(repo_root, plan_path, plan, prior)

    with pytest.raises(ContinuationPlanError, match="duplicate identities"):
        verify_plan(plan_path, repo_root=repo_root)


def test_retained_cell_must_be_completed_and_verified(tmp_path: Path) -> None:
    repo_root, plan_path, plan, prior = build_fixture(tmp_path)
    prior = copy.deepcopy(prior)
    retained = next(
        cell for cell in prior["cells"] if cell["model"] == "GRU_D"
    )
    retained["verification"]["status"] = "failed"
    rewrite_prior(repo_root, plan_path, plan, prior)

    with pytest.raises(
        ContinuationPlanError,
        match="retained cell is not completed and verified",
    ):
        verify_plan(plan_path, repo_root=repo_root)


def test_malformed_retained_verification_fails_closed(tmp_path: Path) -> None:
    repo_root, plan_path, plan, prior = build_fixture(tmp_path)
    prior = copy.deepcopy(prior)
    retained = next(
        cell for cell in prior["cells"] if cell["model"] == "GRU_D"
    )
    retained["verification"] = []
    rewrite_prior(repo_root, plan_path, plan, prior)

    with pytest.raises(
        ContinuationPlanError,
        match="retained cell is not completed and verified",
    ):
        verify_plan(plan_path, repo_root=repo_root)


def test_exactly_fourteen_superseded_cells_must_have_passed(
    tmp_path: Path,
) -> None:
    repo_root, plan_path, plan, prior = build_fixture(tmp_path)
    prior = copy.deepcopy(prior)
    completed_latent = next(
        cell
        for cell in prior["cells"]
        if cell["model"] == SUPERSEDED_MODEL
        and cell["status"] == "completed"
    )
    completed_latent.update(
        status="failed",
        exit_code=1,
        verification={"status": "failed"},
    )
    rewrite_prior(repo_root, plan_path, plan, prior)

    with pytest.raises(
        ContinuationPlanError,
        match="superseded Latent-ODE evidence changed",
    ):
        verify_plan(plan_path, repo_root=repo_root)


def test_exact_prior_failure_identity_cannot_change(tmp_path: Path) -> None:
    repo_root, plan_path, plan, prior = build_fixture(tmp_path)
    prior = copy.deepcopy(prior)
    original_failure = next(
        cell
        for cell in prior["cells"]
        if (cell["dataset"], cell["model"], cell["seed"])
        == ("P12", SUPERSEDED_MODEL, 2024)
    )
    original_failure.update(
        status="completed",
        exit_code=0,
        verification={"status": "passed"},
    )
    replacement_failure = next(
        cell
        for cell in prior["cells"]
        if (cell["dataset"], cell["model"], cell["seed"])
        == ("HumanActivity", SUPERSEDED_MODEL, 2025)
    )
    replacement_failure.update(
        status="failed",
        exit_code=1,
        verification={"status": "failed"},
    )
    rewrite_prior(repo_root, plan_path, plan, prior)

    with pytest.raises(ContinuationPlanError, match="evidence changed"):
        verify_plan(plan_path, repo_root=repo_root)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"requested_models": ["tPatchGNN"]}, "requested models"),
        (
            {"requested_datasets": list(reversed(EXPECTED_DATASETS))},
            "requested datasets",
        ),
        ({"requested_seeds": list(EXPECTED_SEEDS[:-1])}, "requested seeds"),
    ],
)
def test_requested_scope_must_match_plan(
    tmp_path: Path, kwargs: dict, message: str
) -> None:
    repo_root, plan_path, _plan, _prior = build_fixture(tmp_path)

    with pytest.raises(ContinuationPlanError, match=message):
        verify_plan(plan_path, repo_root=repo_root, **kwargs)


def test_snapshot_path_cannot_escape_repository(tmp_path: Path) -> None:
    repo_root, plan_path, plan, _prior = build_fixture(tmp_path)
    outside = tmp_path / "outside.tar.gz"
    outside.write_bytes(b"outside")
    plan["prior_source_snapshot"] = {
        "path": "../outside.tar.gz",
        "sha256": sha256_file(outside),
    }
    write_json(plan_path, plan)

    with pytest.raises(ContinuationPlanError, match="escapes the repository"):
        verify_plan(plan_path, repo_root=repo_root)


def test_snapshot_symlink_is_rejected_before_resolution(tmp_path: Path) -> None:
    repo_root, plan_path, plan, _prior = build_fixture(tmp_path)
    target = repo_root / plan["prior_source_snapshot"]["path"]
    link = target.with_name("linked.tar.gz")
    link.symlink_to(target)
    plan["prior_source_snapshot"]["path"] = link.relative_to(repo_root).as_posix()
    write_json(plan_path, plan)

    with pytest.raises(ContinuationPlanError, match="not a regular file"):
        verify_plan(plan_path, repo_root=repo_root)


@pytest.mark.parametrize(
    ("members", "message"),
    [
        (
            [("../escape.py", b"x", tarfile.REGTYPE)],
            "unsafe path",
        ),
        (
            [("/absolute.py", b"x", tarfile.REGTYPE)],
            "unsafe path",
        ),
        (
            [
                ("duplicate.py", b"one", tarfile.REGTYPE),
                ("duplicate.py", b"two", tarfile.REGTYPE),
            ],
            "duplicate members",
        ),
        (
            [("linked.py", b"", tarfile.SYMTYPE)],
            "regular files only",
        ),
    ],
)
def test_snapshot_rejects_unsafe_or_nonregular_members(
    tmp_path: Path,
    members: list[tuple[str, bytes, bytes]],
    message: str,
) -> None:
    repo_root, plan_path, plan, _prior = build_fixture(tmp_path)
    snapshot = repo_root / plan["prior_source_snapshot"]["path"]
    write_snapshot(snapshot, members)
    plan["prior_source_snapshot"]["sha256"] = sha256_file(snapshot)
    write_json(plan_path, plan)

    with pytest.raises(ContinuationPlanError, match=message):
        verify_plan(plan_path, repo_root=repo_root)


def test_plan_symlink_is_rejected_before_resolution(tmp_path: Path) -> None:
    repo_root, plan_path, _plan, _prior = build_fixture(tmp_path)
    link = plan_path.with_name("linked_plan.json")
    link.symlink_to(plan_path)

    with pytest.raises(ContinuationPlanError, match="not a regular file"):
        verify_plan(link, repo_root=repo_root)


def test_snapshot_contents_must_reproduce_prior_source_tree(
    tmp_path: Path,
) -> None:
    repo_root, plan_path, plan, _prior = build_fixture(tmp_path)
    snapshot = repo_root / plan["prior_source_snapshot"]["path"]
    write_snapshot(
        snapshot,
        [("changed.py", b"changed source", tarfile.REGTYPE)],
    )
    plan["prior_source_snapshot"]["sha256"] = sha256_file(snapshot)
    write_json(plan_path, plan)

    with pytest.raises(ContinuationPlanError, match="does not reproduce"):
        verify_plan(plan_path, repo_root=repo_root)

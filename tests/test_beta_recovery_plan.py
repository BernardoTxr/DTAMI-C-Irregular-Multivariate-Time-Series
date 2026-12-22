from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from asoc import beta_recovery_plan as recovery


REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_PLAN = REPO_ROOT / "asoc" / "beta_recovery_plan.json"


def verify_temporary_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
):
    path = tmp_path / "beta_recovery_plan.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    original_resolve = recovery._resolve

    def resolve(value, *, repo_root, label):
        if label == "beta recovery plan":
            return path
        return original_resolve(value, repo_root=repo_root, label=label)

    monkeypatch.setattr(recovery, "_resolve", resolve)
    return recovery.verify_plan(path, repo_root=REPO_ROOT)


def test_real_frozen_plan_verifies_exact_failed_evidence() -> None:
    gate = recovery.verify_plan(REAL_PLAN, repo_root=REPO_ROOT)

    assert gate["verified"] is True
    assert gate["recovery_id"] == recovery.RECOVERY_ID
    assert gate["counts"]["retained_main_cells"] == 123
    assert gate["counts"]["new_ushcn_beta_cells"] == 20
    assert gate["counts"]["effective_publication_cells"] == 143
    assert gate["pre_fix_source"]["source_tree_sha256"] == recovery.PRE_FIX_SOURCE_SHA256
    assert gate["pre_fix_source"]["file_count"] == 249
    assert (
        gate["required_model_fix"]["pre_fix_sha256"]
        == "7e3179ad41cbc94b7f5a1c2be20cb1903b0388f5a2600dc3e6151d7a161e8bc0"
    )
    assert (
        gate["required_model_fix"]["expected_post_fix_sha256"]
        == "eee1bd242e1728bf2bbdf469e1e327af8714f0088f22e4ff72dcacea845f45a0"
    )
    assert {
        item["cohort"] for item in gate["retained_launch_records"]
    } == {"latent-post-fix", "dtami-main"}
    superseded = gate["superseded_beta_launch"]
    assert superseded["cells"] == 5
    assert superseded["completed_seeds"] == [2024, 2026, 2027, 2028]
    assert superseded["failed_seed"] == 2025


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda plan: plan["counts"].update({"new_ushcn_beta_cells": 16}),
            "scope or counts",
        ),
        (
            lambda plan: plan["scope"].update({"betas": [0.0, 0.1, 0.5]}),
            "scope or counts",
        ),
        (
            lambda plan: plan["failed_continuation_status"].update(
                {"sha256": "0" * 64}
            ),
            "SHA-256",
        ),
        (
            lambda plan: plan["pre_fix_source"]["snapshot"].update(
                {"sha256": "f" * 64}
            ),
            "SHA-256",
        ),
        (
            lambda plan: plan["required_model_fix"].update(
                {"path": "exp/exp_main.py"}
            ),
            "correction contract",
        ),
        (
            lambda plan: plan["required_model_fix"].update(
                {"pre_fix_sha256": "0" * 64}
            ),
            "correction contract",
        ),
        (
            lambda plan: plan["required_model_fix"].update(
                {"expected_post_fix_sha256": "0" * 64}
            ),
            "correction contract",
        ),
        (
            lambda plan: plan["superseded_beta_launch"].update(
                {"completed_seeds": [2024, 2025, 2026, 2027]}
            ),
            "launch record changed",
        ),
    ],
)
def test_plan_tampering_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutator,
    message: str,
) -> None:
    plan = json.loads(REAL_PLAN.read_text(encoding="utf-8"))
    mutator(plan)

    with pytest.raises(recovery.BetaRecoveryPlanError, match=message):
        verify_temporary_plan(tmp_path, monkeypatch, plan)


def test_semantic_tampering_of_hashed_failed_launch_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = recovery.read_object

    def read_tampered(path: Path, label: str):
        value = original(path, label)
        if label == "superseded beta launch":
            value = copy.deepcopy(value)
            failed = next(cell for cell in value["cells"] if cell["seed"] == 2025)
            failed["status"] = "completed"
        return value

    monkeypatch.setattr(recovery, "read_object", read_tampered)
    with pytest.raises(
        recovery.BetaRecoveryPlanError,
        match="seed-2025 failure changed",
    ):
        recovery.verify_plan(REAL_PLAN, repo_root=REPO_ROOT)


def test_snapshot_must_reproduce_the_recorded_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        recovery,
        "source_snapshot_fingerprint",
        lambda _path: {"sha256": "0" * 64, "file_count": 249},
    )
    with pytest.raises(
        recovery.BetaRecoveryPlanError,
        match="snapshot does not reproduce",
    ):
        recovery.verify_plan(REAL_PLAN, repo_root=REPO_ROOT)


def test_duplicate_json_keys_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(
        '{"schema_version": 1, "schema_version": 1}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        recovery,
        "_resolve",
        lambda *_args, **_kwargs: path,
    )
    with pytest.raises(recovery.BetaRecoveryPlanError, match="duplicate JSON key"):
        recovery.verify_plan(path, repo_root=REPO_ROOT)


def test_corrected_model_gate_requires_exact_reviewed_implementation(
    tmp_path: Path,
) -> None:
    model = tmp_path / "models" / "DTAMI_C.py"
    model.parent.mkdir(parents=True)
    pre_fix = b"pre-fix model"
    reviewed = b"reviewed corrected model"
    model.write_bytes(pre_fix)
    pre_fix_digest = recovery.sha256_file(model)
    model.write_bytes(reviewed)
    reviewed_digest = recovery.sha256_file(model)
    gate = {
        "required_model_fix": {
            "path": "models/DTAMI_C.py",
            "pre_fix_sha256": pre_fix_digest,
            "expected_post_fix_sha256": reviewed_digest,
        }
    }

    model.write_bytes(pre_fix)
    with pytest.raises(
        recovery.BetaRecoveryPlanError,
        match="does not match",
    ):
        recovery.corrected_model_sha256(gate, repo_root=tmp_path)

    model.write_bytes(b"different but unreviewed model")
    with pytest.raises(
        recovery.BetaRecoveryPlanError,
        match="does not match",
    ):
        recovery.corrected_model_sha256(gate, repo_root=tmp_path)

    model.write_bytes(reviewed)
    assert (
        recovery.corrected_model_sha256(gate, repo_root=tmp_path)
        == reviewed_digest
    )

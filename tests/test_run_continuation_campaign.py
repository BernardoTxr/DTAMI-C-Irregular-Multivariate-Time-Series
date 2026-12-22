import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import asoc.run_continuation_campaign as campaign


SOURCE_SHA256 = "b" * 64


def args_for(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        plan=tmp_path / "asoc" / "continuation_plan.json",
        status_file=tmp_path / "storage" / "campaign_status.json",
        lock_file=tmp_path / "storage" / "campaign.lock",
        continuation_record=tmp_path / "storage" / "continuation_record.json",
        launch_records_dir=tmp_path / "storage" / "launch_records",
        python="/venv/bin/python",
        dry_run=False,
    )


def plan_gate() -> dict:
    return {
        "verified": True,
        "path": "asoc/continuation_plan.json",
        "sha256": "c" * 64,
        "prior_launch_record_path": "storage/asoc_launch_records/prior.json",
        "prior_launch_record_sha256": "d" * 64,
        "prior_source_tree_sha256": "a" * 64,
        "prior_source_snapshot_path": "storage/source_snapshots/prior.tar.gz",
        "prior_source_snapshot_sha256": "e" * 64,
        "allowed_final_candidate_subset": ["Latent_ODE"],
        "retained_cells": 93,
        "superseded_cells": 15,
        "new_cells": 50,
    }


def source_tree() -> dict:
    return {
        "sha256": SOURCE_SHA256,
        "file_count": 12,
        "algorithm": "test",
        "scope": "test source",
        "excluded": ["storage"],
    }


def write_launch_record(
    path: Path,
    *,
    model: str,
    run_kind: str,
    campaign_id: str,
    datasets: tuple[str, ...] = campaign.EXPECTED_DATASETS,
    beta: float | None = None,
    continuation_plan: dict | None = None,
    source_sha256: str = SOURCE_SHA256,
    status: str = "completed",
) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    group = "candidates" if model == "Latent_ODE" else "proposed"
    cells = [
        {
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "status": "completed",
            "exit_code": 0,
            "verification": {"status": "passed"},
        }
        for dataset in datasets
        for seed in campaign.EXPECTED_SEEDS
    ]
    record = {
        "schema_version": 2,
        "status": status,
        "source_tree_sha256": source_sha256,
        "campaign_id": campaign_id,
        "run_kind": run_kind,
        "controls": {
            "group": group,
            "models": [model],
            "datasets": list(datasets),
            "iterations": 5,
            "seeds": list(campaign.EXPECTED_SEEDS),
            "train_epochs": 300,
        },
        "cells": cells,
    }
    if model == "Latent_ODE":
        record["continuation_plan"] = (
            plan_gate() if continuation_plan is None else continuation_plan
        )
    if beta is not None:
        record["config_overrides"] = {
            "dtami_c_beta": {"resolved": beta}
        }
    path.write_text(
        json.dumps(record, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return record


def write_step_records(root: Path, step_id: str) -> None:
    if step_id == "latent_ode_repair":
        write_launch_record(
            root / "latent.json",
            model="Latent_ODE",
            run_kind="final",
            campaign_id="latent",
        )
    elif step_id == "dtami_c":
        write_launch_record(
            root / "dtami.json",
            model="DTAMI_C",
            run_kind="final",
            campaign_id="dtami",
        )
    elif step_id == "ushcn_beta":
        for index, (beta, run_kind) in enumerate(
            campaign.REQUIRED_BETA_RUN_KINDS.items()
        ):
            write_launch_record(
                root / f"beta-{index}.json",
                model="DTAMI_C",
                datasets=("USHCN",),
                beta=beta,
                run_kind=run_kind,
                campaign_id=f"beta-{index}",

            )
    else:
        raise AssertionError(f"unexpected step: {step_id}")


def test_declared_steps_are_exact_failure_specific_campaign() -> None:
    python = "/venv/bin/python"
    plan = Path("/repo/asoc/continuation_plan.json")
    steps = campaign.declared_steps(python, plan)

    assert [step["id"] for step in steps] == [
        "latent_ode_repair",
        "dtami_c",
        "ushcn_beta",
    ]
    assert [step["expected_cells"] for step in steps] == [15, 15, 20]
    assert [step["expected_launch_records"] for step in steps] == [1, 1, 4]
    assert sum(step["expected_cells"] for step in steps) == 50
    latent_command = steps[0]["command"]
    assert latent_command[:2] == [python, "asoc/run_real_data.py"]
    assert latent_command[latent_command.index("--models") + 1] == "Latent_ODE"
    assert latent_command[latent_command.index("--continuation-plan") + 1] == str(
        plan
    )
    assert steps[1]["command"] == ["bash", "scripts/asoc/run_main.sh"]
    assert steps[2]["command"] == [
        "bash",
        "scripts/asoc/beta_sweep.sh",
        "USHCN",
    ]


def test_initial_status_exposes_retained_new_and_effective_totals() -> None:
    steps = campaign.declared_steps("/venv/bin/python", Path("plan.json"))
    status = campaign.initial_status(steps, plan_gate(), source_tree())

    assert status["workflow"] == "continuation-campaign"
    assert status["retained_final_cells"] == 93
    assert status["new_campaign_cells"] == 50
    assert status["effective_publication_cells"] == 143
    assert [step["status"] for step in status["steps"]] == [
        "planned",
        "planned",
        "planned",
    ]
    assert status["prior_failed_campaign"]["sha256"] == "d" * 64


def test_preview_asserts_exact_counts_without_writing_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    args = args_for(tmp_path)
    args.dry_run = True
    steps = campaign.declared_steps(args.python, args.plan)
    counts = iter((15, 15, 20))
    calls = []

    def fake_run(command, **kwargs):
        count = next(counts)
        calls.append(command)
        assert command[-1] == "--dry-run"
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        assert kwargs["check"] is False
        assert kwargs["env"]["ASOC_ITR"] == "5"
        assert kwargs["env"]["ASOC_TRAIN_EPOCHS"] == "300"
        assert kwargs["env"]["ASOC_RUN_KIND"] == "continuation_preview"
        return SimpleNamespace(
            returncode=0,
            stdout="".join(f"command-{index}\n" for index in range(count)),
            stderr="",
        )

    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign.subprocess, "run", fake_run)

    assert campaign.preview(args, steps) == 0
    assert len(calls) == 3
    assert not args.status_file.exists()
    assert not args.continuation_record.exists()
    assert "15 + 15 + 20 = 50" in capsys.readouterr().out


def test_preview_rejects_wrong_child_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    args = args_for(tmp_path)
    steps = campaign.declared_steps(args.python, args.plan)

    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout="only-one\n",
            stderr="",
        ),
    )

    assert campaign.preview(args, steps) == 1
    assert "preview emitted 1; expected 15" in capsys.readouterr().err


def test_new_launch_record_validation_binds_source_model_and_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    path = tmp_path / "storage" / "launch_records" / "latent.json"
    write_launch_record(
        path,
        model="Latent_ODE",
        run_kind="final",
        campaign_id="latent-campaign",
    )
    step = campaign.declared_steps("/venv/bin/python", Path("plan.json"))[0]

    verified = campaign.validate_new_launch_records(
        {path.resolve()},
        step=step,
        source_sha256=SOURCE_SHA256,
        plan_gate=plan_gate(),
    )

    assert verified == [
        {
            "path": "storage/launch_records/latent.json",
            "sha256": campaign.sha256_file(path),
            "campaign_id": "latent-campaign",
            "run_kind": "final",
            "source_tree_sha256": SOURCE_SHA256,
            "cells": 15,
        }
    ]


@pytest.mark.parametrize(
    ("source_sha256", "status"),
    [(("0" * 64), "completed"), (SOURCE_SHA256, "failed")],
)
def test_new_launch_record_validation_rejects_bad_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_sha256: str,
    status: str,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    path = tmp_path / "storage" / "launch_records" / "latent.json"
    write_launch_record(
        path,
        model="Latent_ODE",
        run_kind="final",
        campaign_id="latent-campaign",
        source_sha256=source_sha256,
        status=status,
    )
    step = campaign.declared_steps("/venv/bin/python", Path("plan.json"))[0]

    with pytest.raises(ValueError, match="failed validation"):
        campaign.validate_new_launch_records(
            {path.resolve()},
            step=step,
            source_sha256=SOURCE_SHA256,
            plan_gate=plan_gate(),
        )


def test_successful_campaign_records_all_six_child_launches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "source_tree_fingerprint", source_tree)
    monkeypatch.setattr(
        campaign,
        "write_source_manifest",
        lambda tree: {
            "path": "storage/source_snapshots/post_fix.json",
            "sha256": "f" * 64,
            "source_tree_sha256": tree["sha256"],
            "file_count": tree["file_count"],
        },
    )
    args = args_for(tmp_path)
    args.launch_records_dir.mkdir(parents=True)
    args.status_file.write_text(
        json.dumps(
            {"workflow": "complete-campaign", "status": "failed"}
        ),
        encoding="utf-8",
    )
    steps = campaign.declared_steps(args.python, args.plan)
    call_count = 0

    def fake_run(command, **kwargs):
        nonlocal call_count
        call_count += 1
        assert kwargs["cwd"] == tmp_path
        assert kwargs["check"] is False
        write_step_records(args.launch_records_dir, steps[call_count - 1]["id"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, "run", fake_run)

    assert campaign.run_campaign(args, steps, plan_gate()) == 0
    assert call_count == 3

    status = json.loads(args.status_file.read_text(encoding="utf-8"))
    assert status["status"] == "completed"
    assert status["active_step"] is None
    assert [len(step["launch_records"]) for step in status["steps"]] == [1, 1, 4]
    assert status["continuation_record"]["payload_sha256"]

    record = json.loads(args.continuation_record.read_text(encoding="utf-8"))
    assert record["status"] == "completed"
    assert [cohort["expected_run_count"] for cohort in record["active_cohorts"]] == [
        93,
        15,
        15,
    ]
    assert len(record["reliability_launch_records"]) == 4
    assert (
        record["integrity"]["payload_sha256"]
        == campaign.canonical_payload_sha256(record)
    )


def test_failed_child_stops_later_steps_and_writes_no_transition_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "source_tree_fingerprint", source_tree)
    monkeypatch.setattr(
        campaign,
        "write_source_manifest",
        lambda _tree: {
            "path": "storage/source_snapshots/post_fix.json",
            "sha256": "f" * 64,
            "source_tree_sha256": SOURCE_SHA256,
            "file_count": 12,
        },
    )
    args = args_for(tmp_path)
    steps = campaign.declared_steps(args.python, args.plan)
    calls = []

    def fail_first(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr(campaign.subprocess, "run", fail_first)

    assert campaign.run_campaign(args, steps, plan_gate()) == 17
    assert calls == [steps[0]["command"]]
    assert not args.continuation_record.exists()
    status = json.loads(args.status_file.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert [step["status"] for step in status["steps"]] == [
        "failed",
        "planned",
        "planned",
    ]
    assert status["steps"][0]["exit_code"] == 17
    assert status["active_step"] is None


def configure_run_integrity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "source_tree_fingerprint", source_tree)
    monkeypatch.setattr(
        campaign,
        "write_source_manifest",
        lambda tree: {
            "path": "storage/source_snapshots/post_fix.json",
            "sha256": "f" * 64,
            "source_tree_sha256": tree["sha256"],
            "file_count": tree["file_count"],
        },
    )


def test_duplicate_new_cell_identity_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    path = tmp_path / "storage" / "launch_records" / "latent.json"
    record = write_launch_record(
        path,
        model="Latent_ODE",
        run_kind="final",
        campaign_id="latent",
    )
    record["cells"][-1] = dict(record["cells"][0])
    path.write_text(json.dumps(record), encoding="utf-8")
    step = campaign.declared_steps("/venv/bin/python", Path("plan.json"))[0]

    with pytest.raises(ValueError, match="duplicate identities"):
        campaign.validate_new_launch_records(
            {path.resolve()},
            step=step,
            source_sha256=SOURCE_SHA256,
            plan_gate=plan_gate(),
        )


def test_malformed_new_cell_verification_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    path = tmp_path / "storage" / "launch_records" / "latent.json"
    record = write_launch_record(
        path,
        model="Latent_ODE",
        run_kind="final",
        campaign_id="latent",
    )
    record["cells"][0]["verification"] = []
    path.write_text(json.dumps(record), encoding="utf-8")
    step = campaign.declared_steps("/venv/bin/python", Path("plan.json"))[0]

    with pytest.raises(ValueError, match="unverified cell"):
        campaign.validate_new_launch_records(
            {path.resolve()},
            step=step,
            source_sha256=SOURCE_SHA256,
            plan_gate=plan_gate(),
        )


def test_latent_record_requires_exact_plan_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    path = tmp_path / "storage" / "launch_records" / "latent.json"
    write_launch_record(
        path,
        model="Latent_ODE",
        run_kind="final",
        campaign_id="latent",
        continuation_plan={"verified": False},
    )
    step = campaign.declared_steps("/venv/bin/python", Path("plan.json"))[0]

    with pytest.raises(ValueError, match="lacks plan provenance"):
        campaign.validate_new_launch_records(
            {path.resolve()},
            step=step,
            source_sha256=SOURCE_SHA256,
            plan_gate=plan_gate(),
        )


@pytest.mark.parametrize("corruption", ["duplicate_beta", "wrong_run_kind"])
def test_beta_records_require_exact_values_and_run_kinds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    root = tmp_path / "storage" / "launch_records"
    write_step_records(root, "ushcn_beta")
    changed = root / "beta-3.json"
    record = json.loads(changed.read_text(encoding="utf-8"))
    if corruption == "duplicate_beta":
        record["config_overrides"]["dtami_c_beta"]["resolved"] = 0.5
        record["run_kind"] = campaign.REQUIRED_BETA_RUN_KINDS[0.5]
    else:
        record["run_kind"] = "final_reliability_beta_changed"
    changed.write_text(json.dumps(record), encoding="utf-8")
    step = campaign.declared_steps("/venv/bin/python", Path("plan.json"))[2]

    with pytest.raises(ValueError, match="beta launch record changed"):
        campaign.validate_new_launch_records(
            campaign.launch_record_paths(root),
            step=step,
            source_sha256=SOURCE_SHA256,
            plan_gate=plan_gate(),
        )


def test_source_manifest_is_immutable_but_identical_bytes_are_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    manifest = {
        "schema_version": 1,
        "source_tree_sha256": SOURCE_SHA256,
        "file_count": 12,
        "files": [],
    }
    monkeypatch.setattr(
        campaign,
        "source_file_manifest",
        lambda: manifest,
    )

    first = campaign.write_source_manifest(source_tree())
    path = tmp_path / first["path"]
    original = path.read_bytes()
    second = campaign.write_source_manifest(source_tree())
    assert second == first
    assert path.read_bytes() == original

    path.write_bytes(b"different manifest")
    with pytest.raises(FileExistsError, match="differing source manifest"):
        campaign.write_source_manifest(source_tree())
    assert path.read_bytes() == b"different manifest"


def test_validation_exception_marks_running_step_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_run_integrity(monkeypatch, tmp_path)
    args = args_for(tmp_path)
    args.launch_records_dir.mkdir(parents=True)
    steps = campaign.declared_steps(args.python, args.plan)

    def invalid_first(_command, **_kwargs):
        path = args.launch_records_dir / "latent.json"
        record = write_launch_record(
            path,
            model="Latent_ODE",
            run_kind="final",
            campaign_id="latent",
        )
        record["cells"][0]["verification"] = None
        path.write_text(json.dumps(record), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, "run", invalid_first)

    assert campaign.run_campaign(args, steps, plan_gate()) == 1
    status = json.loads(args.status_file.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["active_step"] is None
    assert [step["status"] for step in status["steps"]] == [
        "failed",
        "planned",
        "planned",
    ]
    assert status["steps"][0]["exit_code"] == 0
    assert status["steps"][0]["failure_type"] == "ValueError"
    assert status["steps"][0]["completed_at"]
    assert not args.continuation_record.exists()


def test_keyboard_interrupt_marks_running_step_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_run_integrity(monkeypatch, tmp_path)
    args = args_for(tmp_path)
    steps = campaign.declared_steps(args.python, args.plan)

    def interrupt(_command, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(campaign.subprocess, "run", interrupt)

    assert campaign.run_campaign(args, steps, plan_gate()) == 130
    status = json.loads(args.status_file.read_text(encoding="utf-8"))
    assert status["status"] == "interrupted"
    assert status["active_step"] is None
    assert status["steps"][0]["status"] == "interrupted"
    assert status["steps"][0]["failure_type"] == "KeyboardInterrupt"
    assert status["steps"][0]["completed_at"]
    assert not args.continuation_record.exists()


def test_existing_continuation_record_is_never_overwritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    source_calls = []
    monkeypatch.setattr(
        campaign,
        "source_tree_fingerprint",
        lambda: source_calls.append(True),
    )
    args = args_for(tmp_path)
    args.continuation_record.parent.mkdir(parents=True)
    args.continuation_record.write_bytes(b"immutable sentinel")
    completed_status = json.dumps(
        {"workflow": "continuation-campaign", "status": "completed"},
        sort_keys=True,
    ).encode("utf-8")
    args.status_file.write_bytes(completed_status)
    steps = campaign.declared_steps(args.python, args.plan)
    manifest_calls = []
    monkeypatch.setattr(
        campaign,
        "write_source_manifest",
        lambda tree: manifest_calls.append(tree),
    )
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("child must not run"),
    )

    assert campaign.run_campaign(args, steps, plan_gate()) == 1
    assert args.continuation_record.read_bytes() == b"immutable sentinel"
    assert args.status_file.read_bytes() == completed_status
    assert source_calls == []
    assert manifest_calls == []


@pytest.mark.parametrize(
    "attempt_status",
    ["running", "failed", "interrupted", "completed"],
)
def test_existing_continuation_attempt_blocks_all_cells_and_preserves_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    attempt_status: str,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    args = args_for(tmp_path)
    args.status_file.parent.mkdir(parents=True)
    original = json.dumps(
        {"workflow": "continuation-campaign", "status": attempt_status},
        sort_keys=True,
    ).encode("utf-8")
    args.status_file.write_bytes(original)
    steps = campaign.declared_steps(args.python, args.plan)
    monkeypatch.setattr(
        campaign,
        "source_tree_fingerprint",
        lambda: pytest.fail("source must not be inspected on a retry"),
    )
    monkeypatch.setattr(
        campaign,
        "write_source_manifest",
        lambda _tree: pytest.fail("manifest must not be written on a retry"),
    )
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("child must not run"),
    )

    assert campaign.run_campaign(args, steps, plan_gate()) == 1
    assert args.status_file.read_bytes() == original
    assert not args.continuation_record.exists()
    assert "new audited recovery plan" in capsys.readouterr().err


def test_source_manifest_error_is_captured_in_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "source_tree_fingerprint", source_tree)
    args = args_for(tmp_path)
    steps = campaign.declared_steps(args.python, args.plan)

    def fail_manifest(_tree):
        raise OSError("manifest unavailable")

    monkeypatch.setattr(campaign, "write_source_manifest", fail_manifest)
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("child must not run"),
    )

    assert campaign.run_campaign(args, steps, plan_gate()) == 1
    status = json.loads(args.status_file.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["failure_type"] == "OSError"
    assert status["active_step"] is None
    assert all(step["status"] == "planned" for step in status["steps"])


def test_final_source_fingerprint_is_checked_after_last_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    fingerprint_calls = 0

    def changing_fingerprint():
        nonlocal fingerprint_calls

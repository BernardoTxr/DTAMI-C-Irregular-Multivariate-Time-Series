import argparse
import copy
import json
from pathlib import Path

import pytest

import asoc.run_real_data as run_real_data
from asoc.environment_gate import EnvironmentGateError
from asoc.selection_gate import validate_evidence
from asoc.run_real_data import (
    build_candidate_selection_evidence,
    build_command,
    candidate_names,
    cell_completed,
    current_selection,
    final_execution_probe,
    nonnegative_finite_float,
    restrict_final_candidates,
    resolve_campaign_config,
    resolve_python_executable,
    reliability_trigger_metadata,
    resolved_config_sha256,
    selected_seeds,
    source_tree_fingerprint,
    stamp_run_provenance,
    validate_post_run_artifacts,
)


CONFIG_PATH = Path(__file__).parents[1] / "asoc" / "real_data_campaign.json"
DATASET_PROVENANCE = {
    "dataset_manifest_path": "storage/asoc_dataset_manifests/P12.json",
    "dataset_manifest_sha256": "d" * 64,
    "dataset_raw_tree_sha256": "e" * 64,
    "dataset_processed_tree_sha256": "f" * 64,
    "dataset_loader_sha256": "1" * 64,
    "split_sha256": "2" * 64,
}


@pytest.fixture
def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_mismatched_frozen_pair_cannot_be_final(config: dict) -> None:
    with pytest.raises(ValueError, match="current_selection"):
        restrict_final_candidates(
            config,
            candidate_names(config),
            explicit_subset=False,
            frozen_selection=["Latent_ODE", "tPatchGNN"],
        )


def test_final_candidates_are_exactly_the_frozen_pair(config: dict) -> None:
    assert current_selection(config) == ["tPatchGNN", "Latent_ODE"]
    assert restrict_final_candidates(
        config,
        ["LastObservation", *candidate_names(config)],
        explicit_subset=False,
        frozen_selection=["tPatchGNN", "Latent_ODE"],
    ) == ["LastObservation", "tPatchGNN", "Latent_ODE"]


def test_final_candidate_repair_can_target_latent_ode_only(config: dict) -> None:
    assert restrict_final_candidates(
        config,
        ["Latent_ODE"],
        explicit_subset=True,
        frozen_selection=["tPatchGNN", "Latent_ODE"],
        authorized_subset=["Latent_ODE"],
    ) == ["Latent_ODE"]


def test_final_candidate_repair_requires_verified_authorization(
    config: dict,
) -> None:
    with pytest.raises(ValueError, match="exact verified continuation plan"):
        restrict_final_candidates(
            config,
            ["Latent_ODE"],
            explicit_subset=True,
            frozen_selection=["tPatchGNN", "Latent_ODE"],
        )


def test_final_candidate_subset_cannot_restore_rejected_candidate(
    config: dict,
) -> None:
    extended = copy.deepcopy(config)
    extended["model_groups"]["candidates"]["graph_or_patch"].append("GraFITi")
    with pytest.raises(ValueError, match="exact verified continuation plan"):
        restrict_final_candidates(
            extended,
            ["GraFITi"],
            explicit_subset=True,
            frozen_selection=["tPatchGNN", "Latent_ODE"],
            authorized_subset=["GraFITi"],
        )


def test_selection_must_match_each_candidate_category(config: dict) -> None:
    invalid_config = copy.deepcopy(config)
    invalid_config["candidate_selection_policy"]["current_selection"] = {
        "graph_or_patch": "Latent_ODE",
        "continuous_time": "tPatchGNN",
    }

    with pytest.raises(ValueError, match="configured graph_or_patch"):
        current_selection(invalid_config)


def test_last_observation_command_is_test_only(config: dict) -> None:
    command = build_command(
        python="python3",
        config=config,
        model_name="LastObservation",
        dataset_name="P12",
        run_kind="preflight",
        campaign_id="dryrun",
        seed=2024,
        train_epochs=300,
    )
    joined = " ".join(command)

    assert "--is_training 0" in joined
    assert "--load_checkpoints_test 0" in joined
    assert "--itr 1" in joined
    assert "--seed 2024" in joined
    assert "LastObservation_asoc_preflight_dryrun_seed2024" in joined


def test_iterations_select_frozen_seed_prefix(config: dict) -> None:
    assert selected_seeds(config, 3) == [2024, 2025, 2026]
    with pytest.raises(ValueError, match="only 5 seeds"):
        selected_seeds(config, 6)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.1"])
def test_dtami_c_beta_override_must_be_finite_and_nonnegative(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="finite non-negative"):
        nonnegative_finite_float(value)


def test_dtami_c_beta_override_is_resolved_and_auditable(config: dict) -> None:
    original_hash = resolved_config_sha256(config)
    resolved, overrides = resolve_campaign_config(config, dtami_c_beta=0.1)

    assert config["models"]["DTAMI_C"]["common_args"]["dtami_c_beta"] == 0.5
    assert resolved["models"]["DTAMI_C"]["common_args"]["dtami_c_beta"] == 0.1
    assert overrides == {
        "dtami_c_beta": {
            "path": "models.DTAMI_C.common_args.dtami_c_beta",
            "original": 0.5,
            "resolved": 0.1,
            "source": "--dtami-c-beta",
        }
    }
    assert resolved_config_sha256(resolved) != original_hash

    command = build_command(
        python="python3",
        config=resolved,
        model_name="DTAMI_C",
        dataset_name="USHCN",
        run_kind="reliability_beta_0p1",
        campaign_id="dryrun",
        seed=2024,
        train_epochs=2,
    )
    beta_index = command.index("--dtami_c_beta")
    assert command[beta_index + 1] == "0.1"


def write_verified_run(
    root: Path,
    *,
    model_name: str,
    checkpoint_required: bool,
    mse: float = 0.2,
    mae: float = 0.3,
    run_kind: str = "preflight",
) -> Path:
    campaign_id = "campaign123"
    seed = 2024
    model_id = f"{model_name}_asoc_{run_kind}_{campaign_id}_seed{seed}"
    run_dir = root / "2026_1026_1200" / "iter0"
    run_dir.mkdir(parents=True)
    (run_dir / "configs.yaml").write_text(
        "\n".join(
            [
                f"model_name: {model_name}",
                f"model_id: {model_id}",
                "dataset_name: P12",
                "dataset_id: P12",
                f"seed: {seed}",
                "itr: 1",
                "itr_i: 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    checkpoint_reload = {
        "required": checkpoint_required,
        "status": "succeeded" if checkpoint_required else "not_required",
        "succeeded": True if checkpoint_required else None,
        "strict": True if checkpoint_required else None,
        "source": "pytorch_model.bin" if checkpoint_required else None,
        "format": "pytorch_model.bin" if checkpoint_required else None,
        "missing_keys": [],
        "unexpected_keys": [],
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_status": "complete",
                "best_validation_loss": 0.125,
                "checkpoint_reload": checkpoint_reload,
            }
        ),
        encoding="utf-8",
    )
    if checkpoint_required:
        (run_dir / "pytorch_model.bin").write_bytes(b"checkpoint")
    evaluation = run_dir / "eval_2026_1026_1200"
    evaluation.mkdir()
    (evaluation / "metric.json").write_text(
        json.dumps({"MSE": mse, "MAE": mae}), encoding="utf-8"
    )
    return run_dir


@pytest.mark.parametrize(
    ("model_name", "checkpoint_required"),
    [("GRU_D", True), ("LastObservation", False)],
)
def test_post_run_verifier_accepts_complete_artifacts(
    tmp_path: Path, model_name: str, checkpoint_required: bool
) -> None:
    run_dir = write_verified_run(
        tmp_path,
        model_name=model_name,
        checkpoint_required=checkpoint_required,
    )
    verification = validate_post_run_artifacts(
        [run_dir],
        model_name=model_name,
        dataset_name="P12",
        run_kind="preflight",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=checkpoint_required,
    )

    assert verification["status"] == "passed"
    assert verification["errors"] == []
    assert cell_completed(0, verification)


def test_post_run_verifier_rejects_non_finite_metrics(tmp_path: Path) -> None:
    run_dir = write_verified_run(
        tmp_path,
        model_name="GRU_D",
        checkpoint_required=True,
        mse=float("inf"),
    )
    verification = validate_post_run_artifacts(
        [run_dir],
        model_name="GRU_D",
        dataset_name="P12",
        run_kind="preflight",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=True,
    )

    assert verification["status"] == "failed"
    assert any("MSE" in error and "non-finite" in error for error in verification["errors"])
    assert not cell_completed(0, verification)


def test_python_resolution_and_final_probe_are_explicit_and_dry_safe(
    tmp_path: Path, config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "target-python"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(run_real_data.shutil, "which", lambda _name: str(executable))
    resolved = resolve_python_executable("target-python")
    assert resolved == str(executable)

    calls: list[str] = []
    probe = {"schema_version": 1, "cuda_available": True}
    monkeypatch.setattr(
        run_real_data,
        "probe_target_cuda",
        lambda target: calls.append(target) or probe,
    )
    assert final_execution_probe(
        config,
        run_kind="final",
        python_executable=resolved,
        dry_run=True,
    ) is None
    assert final_execution_probe(
        config,
        run_kind="preflight",
        python_executable=resolved,
        dry_run=False,
    ) is None
    assert calls == []
    assert final_execution_probe(
        config,
        run_kind="final",
        python_executable=resolved,
        dry_run=False,
    ) == probe
    assert calls == [resolved]

    unsafe = copy.deepcopy(config)
    unsafe["final_execution"]["require_cuda"] = False
    with pytest.raises(ValueError, match="require_cuda"):
        final_execution_probe(
            unsafe,
            run_kind="final",
            python_executable=resolved,
            dry_run=False,
        )


def test_final_post_run_metadata_must_pass_environment_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = write_verified_run(
        tmp_path,
        model_name="GRU_D",
        checkpoint_required=True,
        run_kind="final",
    )
    calls: list[dict] = []
    monkeypatch.setattr(
        run_real_data,
        "validate_final_environment",
        lambda metadata, **_kwargs: calls.append(metadata)
        or {"validated": True},
    )
    verification = validate_post_run_artifacts(
        [run_dir],
        model_name="GRU_D",
        dataset_name="P12",
        run_kind="final",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=True,
    )
    assert verification["status"] == "passed"
    assert len(calls) == 1
    assert len(verification["runs"][0]["environment_sha256"]) == 64

    def reject_environment(*_args: object, **_kwargs: object) -> dict:
        raise EnvironmentGateError("CPU execution is forbidden")

    monkeypatch.setattr(
        run_real_data, "validate_final_environment", reject_environment
    )
    verification = validate_post_run_artifacts(
        [run_dir],
        model_name="GRU_D",
        dataset_name="P12",
        run_kind="final",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=True,
    )
    assert verification["status"] == "failed"
    assert any("environment gate failed" in item for item in verification["errors"])


def test_configs_freeze_final_cuda_policy(config: dict) -> None:
    matrix_path = Path(__file__).parents[1] / "asoc" / "experiment_matrix.json"
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    assert config["final_execution"]["require_cuda"] is True
    assert matrix["final_execution"]["require_cuda"] is True
    policy = matrix["aggregation_policy"]
    for field in (
        "required_per_run_provenance",
        "sha256_provenance_fields",
        "uniform_provenance_fields",
    ):
        assert "dependency_lock_sha256" in policy[field]


def test_zero_exit_without_artifacts_is_not_complete() -> None:
    verification = validate_post_run_artifacts(
        [],
        model_name="GRU_D",
        dataset_name="P12",
        run_kind="preflight",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=True,
    )

    assert verification["status"] == "failed"
    assert not cell_completed(0, verification)


def test_source_tree_fingerprint_excludes_runtime_outputs(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('one')\n", encoding="utf-8")
    (tmp_path / "asoc").mkdir()
    (tmp_path / "asoc" / "campaign.json").write_text("{}\n", encoding="utf-8")
    runtime_file = tmp_path / "storage" / "results" / "metric.json"
    runtime_file.parent.mkdir(parents=True)
    runtime_file.write_text('{"MSE": 1}\n', encoding="utf-8")

    first = source_tree_fingerprint(tmp_path)
    runtime_file.write_text('{"MSE": 2}\n', encoding="utf-8")
    second = source_tree_fingerprint(tmp_path)

    assert first == second
    assert first["file_count"] == 2
    assert len(first["sha256"]) == 64

    (tmp_path / "main.py").write_text("print('two')\n", encoding="utf-8")
    assert source_tree_fingerprint(tmp_path)["sha256"] != first["sha256"]


def test_run_provenance_is_stamped_atomically(tmp_path: Path) -> None:
    run_dir = write_verified_run(
        tmp_path,
        model_name="GRU_D",
        checkpoint_required=True,
    )
    report = stamp_run_provenance(
        [run_dir],
        campaign_id="campaign123",
        launch_record="storage/asoc_launch_records/campaign123_preflight.json",
        source_tree_sha256="a" * 64,
        campaign_source_config_sha256="c" * 64,
        campaign_config_sha256="b" * 64,
        campaign_config_overrides={
            "dtami_c_beta": {"original": 0.5, "resolved": 0.1}
        },
        seed=2024,
        run_kind="preflight",
        dataset_provenance=DATASET_PROVENANCE,
    )

    metadata = json.loads(
        (run_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "passed"
    assert metadata["campaign_id"] == "campaign123"
    assert metadata["source_tree_sha256"] == "a" * 64
    assert metadata["campaign_source_config_sha256"] == "c" * 64
    assert metadata["campaign_config_sha256"] == "b" * 64
    assert metadata["campaign_config_overrides"]["dtami_c_beta"]["resolved"] == 0.1
    assert metadata["seed"] == 2024
    assert metadata["run_kind"] == "preflight"
    assert metadata["launch_record"].endswith("campaign123_preflight.json")
    assert metadata["dataset_provenance"] == DATASET_PROVENANCE
    for field, expected in DATASET_PROVENANCE.items():
        assert metadata[field] == expected
    assert len(metadata["config_sha256"]) == 64
    assert not (run_dir / "run_metadata.json.tmp").exists()

    verification = validate_post_run_artifacts(
        [run_dir],
        model_name="GRU_D",
        dataset_name="P12",
        run_kind="preflight",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=True,
        dataset_provenance=DATASET_PROVENANCE,
    )
    assert verification["status"] == "passed"

    metadata["split_sha256"] = "9" * 64
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    verification = validate_post_run_artifacts(
        [run_dir], model_name="GRU_D", dataset_name="P12",
        run_kind="preflight", campaign_id="campaign123", seed=2024,
        checkpoint_required=True, dataset_provenance=DATASET_PROVENANCE,
    )
    assert verification["status"] == "failed"
    assert any("split_sha256" in error for error in verification["errors"])


def test_candidate_evidence_is_finalized_selection_safe_and_retains_failures(
    tmp_path: Path, config: dict
) -> None:
    run_dir = write_verified_run(
        tmp_path / "artifacts",
        model_name="tPatchGNN",
        checkpoint_required=True,
    )
    record_path = tmp_path / "storage" / "asoc_launch_records" / "preflight.json"
    record_path.parent.mkdir(parents=True)
    record = {
        "campaign_id": "candidate123",
        "run_kind": "candidate_preflight",
        "status": "failed",
        "completed_at": "2026-10-27T00:00:00+00:00",
        "cells": [
            {
                "model": "tPatchGNN",
                "dataset": "P12",
                "seed": 2024,
                "started_at": "2026-10-27T00:00:00+00:00",
                "exit_code": 0,
                "status": "completed",
                "verification": {
                    "runs": [
                        {"run_dir": run_dir.relative_to(tmp_path).as_posix()}
                    ]
                },
            },
            {
                "model": "Latent_ODE",
                "dataset": "P12",
                "seed": 2024,
                "started_at": "2026-10-27T00:01:00+00:00",
                "exit_code": 1,
                "status": "failed",
                "verification": {"runs": [], "errors": ["full diagnostic"]},
            },
            {
                "model": "tPatchGNN",
                "dataset": "HumanActivity",
                "seed": 2024,
                "started_at": "2026-10-27T00:02:00+00:00",
                "exit_code": None,
                "status": "interrupted",
                "verification": {"runs": []},
            },
            {
                "model": "Latent_ODE",
                "dataset": "USHCN",
                "seed": 2024,
                "status": "planned",
            },
        ],
    }
    record_path.write_text(
        json.dumps(record, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    launch_bytes = record_path.read_bytes()

    evidence = build_candidate_selection_evidence(
        record,
        record_path=record_path,
        config=config,
        repo_root=tmp_path,
    )

    assert record_path.read_bytes() == launch_bytes
    assert [attempt["status"] for attempt in evidence["attempts"]] == [
        "completed",
        "failed",
        "interrupted",
    ]
    assert evidence["attempts"][0]["best_validation_loss"] == 0.125
    assert evidence["attempts"][0]["checkpoint_reload"]["strict"] is True
    assert evidence["attempts"][1]["failure_reason"] == "process_exit_nonzero"
    assert evidence["attempts"][2]["failure_reason"] == "launch_interrupted"
    assert evidence["attempts"][2]["checkpoint_reload"]["status"] == "not_observed"
    serialized = json.dumps(evidence).lower()
    assert '"mse"' not in serialized
    assert '"mae"' not in serialized
    assert "full diagnostic" not in serialized
    evidence_path = tmp_path / "storage" / "asoc_selection_evidence" / "evidence.json"
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_text(
        json.dumps(evidence, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    _reference, attempts = validate_evidence(evidence_path, tmp_path)
    assert len(attempts) == 3
    assert attempts[2]["qualifies"] is False


def test_trigger_attestation_is_stamped_and_post_run_validated(tmp_path: Path) -> None:
    run_dir = write_verified_run(
        tmp_path,
        model_name="DTAMI_C",
        checkpoint_required=True,
    )
    gate = {
        "required": True,
        "reason": "test",
        "verified": True,
        "record_path": "asoc/human_activity_beta_trigger.json",
        "record_sha256": "3" * 64,
        "predeclaration_sha256": "4" * 64,
        "outcome": "run",
    }
    report = stamp_run_provenance(
        [run_dir],
        campaign_id="campaign123",
        launch_record="storage/asoc_launch_records/campaign123_reliability.json",
        source_tree_sha256="a" * 64,
        campaign_source_config_sha256="c" * 64,
        campaign_config_sha256="b" * 64,
        campaign_config_overrides={},
        seed=2024,
        run_kind="reliability_beta_0p5",
        reliability_trigger_gate=gate,
    )
    assert report["status"] == "passed"
    metadata = json.loads(
        (run_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    for field, expected in reliability_trigger_metadata(gate).items():
        assert metadata[field] == expected

    verification = validate_post_run_artifacts(
        [run_dir],
        model_name="DTAMI_C",
        dataset_name="P12",
        run_kind="preflight",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=True,
        reliability_trigger_gate=gate,
    )
    assert verification["status"] == "passed"
    metadata["reliability_trigger_outcome"] = "skip"
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    verification = validate_post_run_artifacts(
        [run_dir],
        model_name="DTAMI_C",
        dataset_name="P12",
        run_kind="preflight",
        campaign_id="campaign123",
        seed=2024,
        checkpoint_required=True,
        reliability_trigger_gate=gate,
    )
    assert verification["status"] == "failed"
    assert any("reliability_trigger_outcome" in item for item in verification["errors"])

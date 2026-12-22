from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from asoc.environment_gate import parse_requirements_lock


MODULE_PATH = Path(__file__).parents[1] / "asoc" / "aggregate_results.py"
SPEC = importlib.util.spec_from_file_location("asoc_aggregate_results", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
REPO_ROOT = Path(__file__).parents[1]


def valid_final_environment() -> dict[str, Any]:
    lock_path = REPO_ROOT / "requirements.lock"
    lock_payload = lock_path.read_bytes()
    packages = parse_requirements_lock(lock_payload.decode("utf-8"))
    torch_runtime = packages["torch"] + "+cu128"
    packages["torch"] = torch_runtime
    lock_hash = hashlib.sha256(lock_payload).hexdigest()
    return {
        "dependency_lock_sha256": lock_hash,
        "hardware": {
            "execution_device_type": "cuda",
            "accelerator": "Test GPU",
            "accelerator_count": 1,
            "accelerator_total_memory_bytes": 24 * 1024**3,
            "accelerator_compute_capability": "8.9",
        },
        "software": {
            "pytorch": torch_runtime,
            "cuda": "12.8",
            "cudnn": 91002,
            "nvidia_driver": "580.65.06",
            "dependency_lock_sha256": lock_hash,
            "installed_packages": packages,
            "torch_deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        },
    }


def write_run(
    root: Path,
    *,
    seed: int,
    campaign: str = "final",
    model: str = "DTAMI_C",
    dataset: str = "P12",
    iteration: int = 0,
    run_name: str | None = None,
    evaluations: list[dict[str, Any]] | None = None,
    with_metadata: bool = True,
    with_checkpoint: bool | None = None,
    include_config_seed: bool = True,
    metadata_seed: Any = None,
    metadata_updates: dict[str, Any] | None = None,
    config_updates: dict[str, Any] | None = None,
) -> Path:
    run_name = run_name or f"{model}-{campaign}-seed{seed}-iter{iteration}"
    run = root / dataset / model / run_name
    run.mkdir(parents=True)
    learned = model != "LastObservation"
    config: dict[str, Any] = {
        "dataset_name": dataset,
        "model_name": model,
        "model_id": f"{model}_asoc_{campaign}_campaign_seed{seed}",
        "itr_i": iteration,
        "itr": 1,
        "is_training": learned,
        "seq_len": 36,
        "pred_len": 3,
        "batch_size": 32,
        "missing_rate": 0.0,
        "train_epochs": 2,
        "patience": 10,
    }
    if model == "DTAMI_C":
        config["dtami_c_beta"] = 0.5
    if include_config_seed:
        config["seed"] = seed
    if config_updates:
        config.update(config_updates)
    config_path = run / "configs.yaml"
    with config_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream)
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()

    if with_metadata:
        checkpoint_reload = (
            {
                "required": True,
                "status": "succeeded",
                "succeeded": True,
                "strict": True,
                "source": "pytorch_model.bin",
                "format": "pytorch_model.bin",
                "missing_keys": [],
                "unexpected_keys": [],
            }
            if learned
            else {
                "required": False,
                "status": "not_required",
                "succeeded": None,
                "strict": None,
                "source": None,
                "format": None,
                "missing_keys": [],
                "unexpected_keys": [],
            }
        )
        metadata: dict[str, Any] = {
            "schema_version": 1,
            "run_status": "complete",
            "seed": seed if metadata_seed is None else metadata_seed,
            "run_kind": campaign,
            "campaign_id": "campaign",
            "launch_record": "storage/asoc_launch_records/campaign_final.json",
            "source_tree_sha256": "a" * 64,
            "campaign_config_sha256": "b" * 64,
            **valid_final_environment(),
            "selection_record_path": "asoc/selection_record.json",
            "selection_record_sha256": "6" * 64,
            "selection_record_payload_sha256": "7" * 64,
            "config_sha256": config_sha256,
            "dataset_manifest_path": f"storage/asoc_dataset_manifests/{dataset}.json",
            "dataset_manifest_sha256": "d" * 64,
            "dataset_raw_tree_sha256": "e" * 64,
            "dataset_processed_tree_sha256": "f" * 64,
            "dataset_loader_sha256": "1" * 64,
            "split_sha256": "2" * 64,
            "stopping_epoch": 12,
            "total_parameters": 1200 if learned else 0,
            "trainable_parameters": 1100 if learned else 0,
            "training_ms_per_iteration": 4.5 if learned else "",
            "inference_ms_per_sample": 0.75,
            "inference_samples": 100,
            "inference_recovered_from_cache": False,
            "warmup_batches": 1,
            "timing_protocol": "one_warmup_batch_then_full_test_loop",
            "training_peak_allocated_memory": 4096 if learned else "",
            "inference_peak_allocated_memory": 2048,
            "peak_allocated_memory": 4096 if learned else 2048,
            "peak_allocated_memory_unit": "bytes",
            "checkpoint_reload": checkpoint_reload,
        }
        if model == "DTAMI_C":
            metadata.update(
                basis_orthogonality_error=0.01,
                normalized_composition_defect=0.02,
            )
        if metadata_updates:
            metadata.update(metadata_updates)
        with (run / "run_metadata.json").open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream)

    if with_checkpoint is None:
        with_checkpoint = learned
    if with_checkpoint:
        (run / "pytorch_model.bin").write_bytes(b"test checkpoint")
    if evaluations:
        for index, metrics in enumerate(evaluations):
            evaluation = run / f"eval_2026_1004_12{index:02d}"
            evaluation.mkdir()
            with (evaluation / "metric.json").open("w", encoding="utf-8") as stream:
                json.dump(metrics, stream)
    return run


def frozen_test_matrix() -> dict[str, Any]:
    matrix_path = Path(__file__).parents[1] / "asoc" / "experiment_matrix.json"
    matrix = copy.deepcopy(json.loads(matrix_path.read_text(encoding="utf-8")))
    matrix["seeds"] = [2024, 2025]
    matrix["datasets"] = {
        "P12": {
            "context_length": 36,
            "prediction_length": 3,
            "batch_size": 32,
            "missing_rate": 0.0,
        }
    }
    matrix["models"]["mandatory"] = ["LastObservation", "DTAMI_C"]
    matrix["models"]["preflight_candidates"] = {
        "graph_or_patch": ["tPatchGNN"],
        "continuous_time": ["Latent_ODE"],
    }
    matrix["models"]["final_selection"] = {
        "status": "frozen",
        "graph_or_patch": "tPatchGNN",
        "continuous_time": "Latent_ODE",
    }
    return matrix


def test_discovers_failures_and_aggregates_per_seed_model_ids(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2024,
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    write_run(
        tmp_path,
        seed=2025,
        evaluations=[{"MSE": 0.1, "MAE": 0.2}],
    )
    write_run(tmp_path, seed=2026, evaluations=None)
    write_run(
        tmp_path,
        seed=2027,
        campaign="preflight",
        evaluations=[{"MSE": 9.0, "MAE": 9.0}],
    )

    rows = MODULE.discover_runs(tmp_path)
    assert len(rows) == 4
    assert sum(row["run_status"] == "complete" for row in rows) == 3
    assert sum(row["status"] == "missing_metric" for row in rows) == 1
    final_2024 = next(row for row in rows if row["seed"] == 2024)
    assert final_2024["seed_source"] == "config"
    assert final_2024["metadata_seed"] == 2024
    assert final_2024["source_tree_sha256"] == "a" * 64
    assert final_2024["dataset_manifest_sha256"] == "d" * 64
    assert final_2024["dataset_raw_tree_sha256"] == "e" * 64
    assert final_2024["dataset_processed_tree_sha256"] == "f" * 64
    assert final_2024["split_sha256"] == "2" * 64
    assert final_2024["normalized_composition_defect"] == 0.02
    assert final_2024["training_peak_allocated_memory"] == 4096
    assert final_2024["inference_peak_allocated_memory"] == 2048
    assert final_2024["peak_allocated_memory"] == 4096
    assert len(final_2024["config_sha256"]) == 64
    assert final_2024["config_sha256"] == final_2024["metadata_config_sha256"]
    assert len(final_2024["checkpoint_sha256"]) == 64
    assert len(final_2024["metric_sha256"]) == 64
    assert json.loads(final_2024["hardware"])["accelerator"] == "Test GPU"
    assert len(final_2024["environment_sha256"]) == 64
    assert final_2024["environment_gate_error"] == ""
    assert not final_2024["config_path"].startswith("/")

    summary = MODULE.summarize(rows, include_preflight=False)
    assert len(summary) == 1
    assert summary[0]["campaign"] == "final"
    assert summary[0]["runs"] == 2
    assert summary[0]["seeds"] == [2024, 2025]
    assert len(summary[0]["model_ids"]) == 2
    assert math.isclose(summary[0]["MSE_mean"], 0.15)
    assert math.isclose(summary[0]["MAE_mean"], 0.25)
    assert summary[0]["MSE_ci95"] is not None


def test_explicit_config_seed_wins_and_mismatch_is_audited(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2027,
        metadata_seed=999,
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )

    row = MODULE.discover_runs(tmp_path)[0]
    assert row["seed"] == 2027
    assert row["seed_source"] == "config"
    assert row["metadata_seed"] == 999
    assert "metadata_seed_mismatch" in row["integrity_issues"]


def test_metadata_seed_is_backward_compatible_fallback(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2030,
        include_config_seed=False,
        metadata_seed=2030,
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )

    row = MODULE.discover_runs(tmp_path)[0]
    assert row["seed"] == 2030
    assert row["seed_source"] == "metadata"
    assert row["integrity_status"] == "ok"


def test_nonfinite_metrics_are_rejected_and_inventory_is_json_safe(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2024,
        evaluations=[{"MSE": float("nan"), "MAE": 0.3}],
        metadata_updates={"normalized_composition_defect": float("inf")},
    )

    row = MODULE.discover_runs(tmp_path)[0]
    assert row["status"] == "invalid_metric_nonfinite"
    assert row["MSE"] == ""
    assert row["normalized_composition_defect"] == ""
    assert "nonfinite_metric:normalized_composition_defect" in row["integrity_issues"]
    reconciliation = {
        "publication_campaign": "final",
        "ready_for_publication": False,
        "issues": [],
    }
    inventory = MODULE.build_failure_inventory([row], reconciliation)
    assert inventory["counts_by_code"]["invalid_metric_nonfinite"] == 1
    json.dumps(inventory, allow_nan=False)


def test_multiple_evaluations_are_rejected(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2024,
        evaluations=[
            {"MSE": 0.2, "MAE": 0.3},
            {"MSE": 0.1, "MAE": 0.2},
        ],
    )

    row = MODULE.discover_runs(tmp_path)[0]
    assert row["status"] == "multiple_metric_files"
    assert row["metric_file_count"] == 2
    assert len(row["metric_sha256"]) == 64
    assert ";" in row["metric_path"]


def test_duplicate_final_dataset_model_seed_is_excluded(tmp_path: Path):
    for run_name in ("first", "second"):
        write_run(
            tmp_path,
            seed=2024,
            run_name=run_name,
            evaluations=[{"MSE": 0.2, "MAE": 0.3}],
        )

    rows = MODULE.discover_runs(tmp_path)
    assert len(rows) == 2
    assert all("duplicate_run_identity" in row["integrity_issues"] for row in rows)
    assert MODULE.summarize(rows, include_preflight=False) == []


def test_last_observation_is_valid_without_a_checkpoint(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2024,
        model="LastObservation",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )

    row = MODULE.discover_runs(tmp_path)[0]
    assert row["status"] == "ok"
    assert row["run_status"] == "complete"
    assert row["checkpoint_sha256"] == ""
    assert row["checkpoint_reload_required"] is False
    assert row["checkpoint_reload_status"] == "not_required"
    assert row["integrity_status"] == "ok"


def test_reconciles_complete_frozen_final_matrix_and_reports_missing_cell(
    tmp_path: Path,
):
    write_run(
        tmp_path,
        seed=2024,
        model="LastObservation",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    for model in ("DTAMI_C", "tPatchGNN", "Latent_ODE"):
        for seed in (2024, 2025):
            write_run(
                tmp_path,
                seed=seed,
                model=model,
                evaluations=[{"MSE": 0.2, "MAE": 0.3}],
            )

    rows = MODULE.discover_runs(tmp_path)
    reconciliation = MODULE.reconcile_final_matrix(rows, frozen_test_matrix())
    assert reconciliation["ready_for_publication"] is True
    assert reconciliation["expected_run_count"] == 7
    assert reconciliation["eligible_expected_run_count"] == 7
    assert reconciliation["issues"] == []

    inconsistent_rows = copy.deepcopy(rows)
    target = next(
        row
        for row in inconsistent_rows
        if row["model"] == "DTAMI_C" and row["seed"] == 2024
    )
    target["peak_allocated_memory"] = 2048
    inconsistent = MODULE.reconcile_final_matrix(
        inconsistent_rows, frozen_test_matrix()
    )
    assert any(
        item["code"] == "inconsistent_peak_allocated_memory"
        for item in inconsistent["issues"]
    )

    incomplete_rows = [
        row
        for row in rows
        if not (row["model"] == "Latent_ODE" and row["seed"] == 2025)
    ]
    reconciliation = MODULE.reconcile_final_matrix(
        incomplete_rows, frozen_test_matrix()
    )
    assert reconciliation["ready_for_publication"] is False
    assert any(
        item["code"] == "missing_final_run"
        and item["model"] == "Latent_ODE"
        and item["seed"] == 2025
        for item in reconciliation["issues"]
    )


def test_reconciliation_rejects_mixed_provenance_within_one_dataset(
    tmp_path: Path,
):
    write_run(
        tmp_path,
        seed=2024,
        model="LastObservation",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    for model in ("DTAMI_C", "tPatchGNN", "Latent_ODE"):
        for seed in (2024, 2025):
            metadata_updates = (
                {"split_sha256": "9" * 64}
                if model == "DTAMI_C" and seed == 2025
                else None
            )
            write_run(
                tmp_path,
                seed=seed,
                model=model,
                evaluations=[{"MSE": 0.2, "MAE": 0.3}],
                metadata_updates=metadata_updates,
            )

    reconciliation = MODULE.reconcile_final_matrix(
        MODULE.discover_runs(tmp_path), frozen_test_matrix()
    )
    assert reconciliation["ready_for_publication"] is False
    assert any(
        item["code"] == "inconsistent_dataset_provenance"
        and item["field"] == "split_sha256"
        for item in reconciliation["issues"]
    )


def test_final_environment_is_revalidated_and_cpu_metadata_is_rejected(
    tmp_path: Path,
) -> None:
    invalid_hardware = valid_final_environment()["hardware"]
    invalid_hardware["execution_device_type"] = "cpu"
    write_run(
        tmp_path,
        seed=2024,
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
        metadata_updates={"hardware": invalid_hardware},
    )
    row = MODULE.discover_runs(tmp_path)[0]
    assert "invalid_final_environment" in row["integrity_issues"]
    assert "execution_device_type" in row["environment_gate_error"]
    reconciliation = MODULE.reconcile_final_matrix(
        [row], frozen_test_matrix()
    )
    assert reconciliation["ready_for_publication"] is False
    assert any(
        item["code"] == "invalid_or_nonuniform_final_environment"
        for item in reconciliation["issues"]
    )


def test_final_environment_signature_must_be_uniform(tmp_path: Path) -> None:
    write_run(
        tmp_path,
        seed=2024,
        model="LastObservation",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    for model in ("DTAMI_C", "tPatchGNN", "Latent_ODE"):
        for seed in (2024, 2025):
            metadata_updates = None
            if model == "DTAMI_C" and seed == 2025:
                hardware = valid_final_environment()["hardware"]
                hardware["accelerator"] = "Different GPU"
                metadata_updates = {"hardware": hardware}
            write_run(
                tmp_path,
                seed=seed,
                model=model,
                evaluations=[{"MSE": 0.2, "MAE": 0.3}],
                metadata_updates=metadata_updates,
            )
    reconciliation = MODULE.reconcile_final_matrix(
        MODULE.discover_runs(tmp_path), frozen_test_matrix()
    )
    assert reconciliation["ready_for_publication"] is False
    assert reconciliation["final_environment_gate"]["uniform"] is False
    assert any(
        item["code"] == "invalid_or_nonuniform_final_environment"
        for item in reconciliation["issues"]
    )


def test_unfrozen_selection_is_a_machine_readable_gate():
    matrix_path = Path(__file__).parents[1] / "asoc" / "experiment_matrix.json"
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    matrix["models"]["final_selection"]["status"] = "not-frozen"
    reconciliation = MODULE.reconcile_final_matrix([], matrix)
    inventory = MODULE.build_failure_inventory([], reconciliation)
    assert reconciliation["ready_for_publication"] is False
    assert inventory["ready_for_publication"] is False
    assert inventory["counts_by_code"]["final_selection_not_frozen"] == 1
    assert inventory["blocking_count"] > 0


def test_result_schema_covers_experiment_matrix():
    matrix_path = Path(__file__).parents[1] / "asoc" / "experiment_matrix.json"
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    promised_fields = set(matrix["metrics"])
    promised_fields.update(matrix["artifact_schema"]["additional_fields"])
    assert promised_fields <= set(MODULE.RUN_FIELDS)


def test_public_run_projection_removes_only_declared_internal_fields(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2024,
        model="DTAMI_C",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    internal = MODULE.discover_runs(tmp_path)[0]
    assert "_raw_runtime_metadata" in internal

    public = MODULE.project_public_run_rows([internal])[0]

    assert list(public) == MODULE.RUN_FIELDS
    assert "_raw_runtime_metadata" not in public
    assert "_raw_runtime_metadata" in internal
    assert public["dataset"] == "P12"
    assert public["original_campaign"] == ""
    assert public["source_transition_cohort"] == ""


def test_public_run_projection_rejects_unknown_fields():
    row = {field: "" for field in MODULE.RUN_FIELDS}
    row["undeclared_evidence"] = "must not be silently discarded"

    with pytest.raises(ValueError, match="undeclared_evidence"):
        MODULE.project_public_run_rows([row])


def test_verified_selection_provenance_must_match_every_final_row(tmp_path: Path):
    write_run(
        tmp_path,
        seed=2024,
        model="LastObservation",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    for model in ("DTAMI_C", "tPatchGNN", "Latent_ODE"):
        for seed in (2024, 2025):
            write_run(
                tmp_path,
                seed=seed,
                model=model,
                evaluations=[{"MSE": 0.2, "MAE": 0.3}],
            )
    rows = MODULE.discover_runs(tmp_path)
    rows[0]["selection_record_sha256"] = "8" * 64
    gate = {
        "verified": True,
        "path": "asoc/selection_record.json",
        "sha256": "6" * 64,
        "payload_sha256": "7" * 64,
        "selection": {
            "graph_or_patch": "tPatchGNN",
            "continuous_time": "Latent_ODE",
        },
    }
    reconciliation = MODULE.reconcile_final_matrix(
        rows,
        frozen_test_matrix(),
        selection_gate=gate,
        require_selection_record=True,
    )
    assert reconciliation["ready_for_publication"] is False
    assert any(
        item["code"] == "selection_record_provenance_mismatch"
        for item in reconciliation["issues"]
    )


def test_reliability_gate_requires_ushcn_and_rejects_unauthorized_human_rows():
    matrix = frozen_test_matrix()
    matrix["reliability_policy"]["required_sweep"]["betas"] = [0.0]
    matrix["reliability_policy"]["required_sweep"]["seeds"] = [2024]
    ushcn = {
        "campaign": "reliability",
        "dataset": "USHCN",
        "model": "DTAMI_C",
        "beta": 0.0,
        "seed": 2024,
        "run_status": "complete",
        "status": "ok",
        "integrity_status": "ok",
        "reliability_trigger_required": False,
    }
    gate = MODULE.build_reliability_gate([ushcn], matrix)
    assert gate["ready"] is True
    assert gate["required_USHCN_sweep"]["complete"] is True
    assert gate["HumanActivity_optional_sweep"]["status"] == "absent"

    human = {
        **ushcn,
        "dataset": "HumanActivity",
        "reliability_trigger_required": True,
        "reliability_trigger_verified": False,
        "reliability_trigger_outcome": "run",
    }
    gate = MODULE.build_reliability_gate([ushcn, human], matrix)
    assert gate["ready"] is False
    assert gate["HumanActivity_optional_sweep"]["status"] == "invalid"
    assert any(
        item["code"] == "invalid_HumanActivity_reliability_authorization"
        for item in gate["issues"]
    )


def test_verified_transition_waives_only_source_tree_uniformity(
    tmp_path: Path,
) -> None:
    write_run(
        tmp_path,
        seed=2024,
        model="LastObservation",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    for model in ("DTAMI_C", "tPatchGNN", "Latent_ODE"):
        for seed in (2024, 2025):
            write_run(
                tmp_path,
                seed=seed,
                model=model,
                evaluations=[{"MSE": 0.2, "MAE": 0.3}],
            )

    rows = MODULE.discover_runs(tmp_path)
    old_models = {"LastObservation", "tPatchGNN"}
    for row in rows:
        if row["model"] in old_models:
            row["source_tree_sha256"] = "a" * 64
            row["source_transition_cohort"] = "retained-comparators"
        else:
            row["source_tree_sha256"] = "c" * 64
            row["source_transition_cohort"] = (
                "latent-post-fix"
                if row["model"] == "Latent_ODE"
                else "dtami-main"
            )

    without_gate = MODULE.reconcile_final_matrix(
        copy.deepcopy(rows),
        frozen_test_matrix(),
    )
    assert any(
        item["code"] == "inconsistent_final_provenance"
        and item["field"] == "source_tree_sha256"
        for item in without_gate["issues"]
    )

    gate = {
        "verified": True,
        "allowed_nonuniform_fields": ["source_tree_sha256"],
    }
    with_gate = MODULE.reconcile_final_matrix(
        copy.deepcopy(rows),
        frozen_test_matrix(),
        source_transition_gate=gate,
    )
    assert not any(
        item["code"] == "inconsistent_final_provenance"
        and item["field"] == "source_tree_sha256"
        for item in with_gate["issues"]
    )
    assert with_gate["source_transition_gate"] == gate

    tampered = copy.deepcopy(rows)
    tampered[0]["campaign_config_sha256"] = "9" * 64
    still_strict = MODULE.reconcile_final_matrix(
        tampered,
        frozen_test_matrix(),
        source_transition_gate=gate,
    )
    assert any(
        item["code"] == "inconsistent_final_provenance"
        and item["field"] == "campaign_config_sha256"
        for item in still_strict["issues"]
    )



def test_verified_transition_attests_missing_clean_source_for_active_cohorts(
    tmp_path: Path,
) -> None:
    write_run(
        tmp_path,
        seed=2024,
        model="LastObservation",
        evaluations=[{"MSE": 0.2, "MAE": 0.3}],
    )
    for model in ("DTAMI_C", "tPatchGNN", "Latent_ODE"):
        for seed in (2024, 2025):
            write_run(
                tmp_path,
                seed=seed,
                model=model,
                evaluations=[{"MSE": 0.2, "MAE": 0.3}],
            )

    matrix = frozen_test_matrix()
    matrix.setdefault("aggregation_policy", {})["require_clean_source"] = True
    rows = MODULE.discover_runs(tmp_path)
    cohort_by_model = {
        "LastObservation": "retained-comparators",
        "tPatchGNN": "retained-comparators",
        "Latent_ODE": "latent-post-fix",
        "DTAMI_C": "dtami-main",
    }
    for row in rows:
        assert row["source_working_tree_dirty"] == ""
        row["source_transition_cohort"] = cohort_by_model[row["model"]]

    gate = {
        "verified": True,
        "allowed_nonuniform_fields": ["source_tree_sha256"],
        "active_cohorts": [
            {
                "id": "retained-comparators",
                "models": ["LastObservation", "tPatchGNN"],
            },
            {
                "id": "latent-post-fix",
                "models": ["Latent_ODE"],
            },
            {
                "id": "dtami-main",
                "models": ["DTAMI_C"],
            },
        ],
    }
    attested = MODULE.reconcile_final_matrix(
        copy.deepcopy(rows),
        matrix,
        source_transition_gate=gate,
    )
    assert not any(
        item["code"] == "source_not_recorded_clean"
        for item in attested["issues"]
    )

    dirty_rows = copy.deepcopy(rows)
    dirty_target = next(
        row
        for row in dirty_rows
        if row["model"] == "Latent_ODE" and row["seed"] == 2024
    )
    dirty_target["source_working_tree_dirty"] = True
    dirty = MODULE.reconcile_final_matrix(
        dirty_rows,
        matrix,
        source_transition_gate=gate,
    )
    dirty_issues = [
        item
        for item in dirty["issues"]
        if item["code"] == "source_not_recorded_clean"
    ]
    assert [
        (item["model"], item["seed"], item["source_working_tree_dirty"])
        for item in dirty_issues
    ] == [("Latent_ODE", 2024, True)]

    unattested = MODULE.reconcile_final_matrix(
        copy.deepcopy(rows),
        matrix,
    )
    unattested_issues = [
        item
        for item in unattested["issues"]
        if item["code"] == "source_not_recorded_clean"
    ]
    assert {
        (item["model"], item["seed"])
        for item in unattested_issues
    } == {
        (row["model"], row["seed"])
        for row in rows
    }

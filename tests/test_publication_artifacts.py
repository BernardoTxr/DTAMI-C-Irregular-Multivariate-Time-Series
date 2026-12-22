from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import statistics
from pathlib import Path
from typing import Any

import pytest


MODULE_PATH = Path(__file__).parents[1] / "asoc" / "generate_publication_artifacts.py"
SPEC = importlib.util.spec_from_file_location("asoc_publication_artifacts", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def run_kind_for_beta(beta: float) -> str:
    return {
        0.0: "final_reliability_beta_0",
        0.1: "final_reliability_beta_0p1",
        0.5: "final_reliability_beta_0p5",
        1.0: "final_reliability_beta_1p0",
    }[beta]


def make_row(
    *,
    campaign: str,
    model: str,
    seed: int,
    mse: float,
    mae: float,
    beta: float | str = "",
    dataset: str = "USHCN",
) -> dict[str, Any]:
    learned = model != "LastObservation"
    identity = f"{campaign}-{dataset}-{model}-{beta}-{seed}"
    campaign_identity = f"{campaign}-{beta}" if campaign == "reliability" else campaign
    row: dict[str, Any] = {
        "dataset": dataset,
        "model": model,
        "model_id": identity,
        "campaign": campaign,
        "original_campaign": "",
        "source_transition_cohort": "",
        "iteration": seed - 2024,
        "seed": seed,
        "seed_source": "config",
        "metadata_seed": seed,
        "run_kind": run_kind_for_beta(float(beta)) if campaign == "reliability" else "final",
        "campaign_id": campaign_identity,
        "run_status": "complete",
        "status": "ok",
        "integrity_status": "ok",
        "integrity_issues": [],
        "MSE": mse,
        "MAE": mae,
        "beta": beta,
        "stopping_epoch": 4 if learned else "",
        "total_parameters": 64 if learned else 0,
        "trainable_parameters": 64 if learned else 0,
        "training_ms_per_iteration": 2.0 if learned else "",
        "inference_ms_per_sample": 0.2 + (0.01 if learned else 0.0),
        "inference_samples": 12,
        "inference_recovered_from_cache": False,
        "warmup_batches": 1,
        "timing_protocol": "one_warmup_batch_then_full_test_loop",
        "training_peak_allocated_memory": (
            2097152 + (1024 if learned else 0) if learned else ""
        ),
        "inference_peak_allocated_memory": 1048576 + (1024 if learned else 0),
        "peak_allocated_memory": (
            2097152 + 1024 if learned else 1048576
        ),
        "peak_allocated_memory_unit": "bytes",
        "basis_orthogonality_error": 0.01 if model == "DTAMI_C" else "",
        "normalized_composition_defect": 0.02 if model == "DTAMI_C" else "",
        "context_length": 150,
        "prediction_length": 3,
        "batch_size": 16,
        "missing_rate": 0.0,
        "train_epochs": 5,
        "patience": 2,
        "is_training": learned,
        "source_tree_sha256": digest("source"),
        "source_revision": "",
        "source_working_tree_dirty": False,
        "source_diff_sha256": "",
        "campaign_config_sha256": digest(f"campaign-{campaign_identity}"),
        "dependency_lock_sha256": digest("lock"),
        "dataset_manifest_sha256": digest("manifest"),
        "dataset_manifest_path": f"storage/asoc_dataset_manifests/{dataset}.json",
        "dataset_raw_tree_sha256": digest("raw"),
        "dataset_processed_tree_sha256": digest("processed"),
        "dataset_loader_sha256": digest("loader"),
        "split_sha256": digest("split"),
        "reliability_trigger_required": False if campaign == "reliability" else None,
        "reliability_trigger_record_path": "",
        "reliability_trigger_record_sha256": "",
        "reliability_trigger_predeclaration_sha256": "",
        "reliability_trigger_outcome": "",
        "reliability_trigger_verified": False if campaign == "reliability" else None,
        "launch_record_id": campaign_identity,
        "launch_record_path": f"storage/asoc_launch_records/{campaign_identity}.json",
        "metadata_config_sha256": digest(f"config-{identity}"),
        "checkpoint_reload_required": learned,
        "checkpoint_reload_status": "succeeded" if learned else "not_required",
        "checkpoint_reload_succeeded": True if learned else None,
        "checkpoint_reload_strict": True if learned else None,
        "checkpoint_reload_source": "pytorch_model.bin" if learned else "",
        "checkpoint_reload_format": "pytorch_model.bin" if learned else "",
        "checkpoint_reload_missing_keys": [],
        "checkpoint_reload_unexpected_keys": [],
        "metric_file_count": 1,
        "config_sha256": digest(f"config-{identity}"),
        "checkpoint_sha256": digest(f"checkpoint-{identity}") if learned else "",
        "metric_sha256": digest(f"metric-{identity}"),
        "hardware": json.dumps(
            {"execution_device": "cuda", "gpu": "synthetic-test-device"},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "software": json.dumps(
            {"lock_sha256": digest("lock"), "python": "synthetic"},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "config_path": f"{dataset}/{identity}/configs.yaml",
        "checkpoint_path": f"{dataset}/{identity}/pytorch_model.bin" if learned else "",
        "metric_path": f"{dataset}/{identity}/eval/metric.json",
        "metadata_path": f"{dataset}/{identity}/run_metadata.json",
    }
    return row


def estimate(values: list[float]) -> tuple[float, float, float | None]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    half_width = (
        MODULE.T_CRITICAL_95.get(len(values) - 1, 1.96)
        * std
        / math.sqrt(len(values))
        if len(values) > 1
        else None
    )
    return mean, std, half_width


def final_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    cells = sorted(
        {
            (row["dataset"], row["model"])
            for row in rows
            if row["campaign"] == "final"
        }
    )
    for dataset, model in cells:
        group = [
            row
            for row in rows
            if row["campaign"] == "final"
            and row["dataset"] == dataset
            and row["model"] == model
        ]
        mse_mean, mse_std, mse_ci95 = estimate([float(row["MSE"]) for row in group])
        mae_mean, mae_std, mae_ci95 = estimate([float(row["MAE"]) for row in group])
        result.append(
            {
                "dataset": dataset,
                "model": model,
                "model_id": group[0]["model_id"] if len(group) == 1 else "",
                "model_ids": [row["model_id"] for row in group],
                "campaign": "final",
                "beta": group[0]["beta"],
                "seeds": sorted(row["seed"] for row in group),
                "runs": len(group),
                "MSE_runs": len(group),
                "MSE_mean": mse_mean,
                "MSE_std": mse_std,
                "MSE_ci95": mse_ci95,
                "MAE_runs": len(group),
                "MAE_mean": mae_mean,
                "MAE_std": mae_std,
                "MAE_ci95": mae_ci95,
            }
        )
    return result


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field, "")) for field in fields})


def write_json(path: Path, value: dict[str, Any], *, allow_nan: bool = False) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=allow_nan) + "\n",
        encoding="utf-8",
    )


def write_bundle(
    root: Path,
    *,
    omit_beta: float | None = None,
    failure_issues: list[dict[str, Any]] | None = None,
) -> Path:
    bundle = root / "bundle"
    bundle.mkdir()
    rows = [
        make_row(
            campaign="final",
            model="LastObservation",
            seed=2024,
            mse=0.4,
            mae=0.3,
        ),
        make_row(campaign="final", model="DTAMI_C", seed=2024, mse=0.2, mae=0.16, beta=0.5),
        make_row(campaign="final", model="DTAMI_C", seed=2025, mse=0.1, mae=0.14, beta=0.5),
    ]
    for beta in MODULE.EXPECTED_BETAS:
        if omit_beta is not None and beta == omit_beta:
            continue
        for seed in (2024, 2025):
            rows.append(
                make_row(
                    campaign="reliability",
                    model="DTAMI_C",
                    seed=seed,
                    mse=0.12 + beta / 10 + (seed - 2024) / 100,
                    mae=0.1 + beta / 20 + (seed - 2024) / 100,
                    beta=beta,
                )
            )
    summaries = final_summary(rows)
    reconciliation = {
        "schema_version": 1,
        "publication_campaign": "final",
        "ready_for_publication": True,
        "expected_models": ["LastObservation", "DTAMI_C"],
        "expected_run_count": 3,
        "observed_final_run_count": 3,
        "eligible_expected_run_count": 3,
        "reliability_gate": {
            "schema_version": 1,
            "ready": True,
            "required_USHCN_sweep": {
                "policy": "unconditional",
                "dataset": "USHCN",
                "model": "DTAMI_C",
                "betas": list(MODULE.EXPECTED_BETAS),
                "seeds": [2024, 2025],
                "trigger_required": False,
                "expected_run_count": 8,
                "observed_run_count": 8,
                "complete": True,
            },
            "HumanActivity_optional_sweep": {
                "policy": "optional-only-after-evaluated-run-trigger",
                "rows_present": False,
                "observed_run_count": 0,
                "all_freshly_verified": False,
                "status": "absent",
                "record_path": None,
                "record_sha256": None,
                "predeclaration_sha256": None,
                "outcome": None,
            },
            "issues": [],
        },
        "issues": [],
    }
    failure_issues = failure_issues or []
    counts = dict(
        sorted(
            (item, sum(issue["code"] == item for issue in failure_issues))
            for item in {issue["code"] for issue in failure_issues}
        )
    )
    failure_inventory = {
        "schema_version": 1,
        "ready_for_publication": True,
        "blocking_count": sum(issue["blocking"] for issue in failure_issues),
        "issue_count": len(failure_issues),
        "counts_by_code": counts,
        "issues": failure_issues,
    }
    run_fields = list(rows[0])
    summary_fields = list(summaries[0])
    summary_payload = {
        "schema": {
            "version": 3,
            "run_fields": run_fields,
            "summary_metrics": ["MSE", "MAE"],
            "hash_algorithm": "sha256",
        },
        "provenance": {
            "include_preflight": False,
            "include_reliability": False,
        },
        "run_counts": {
            "discovered": len(rows),
            "execution_complete": len(rows),
            "artifact_valid": len(rows),
            "publication_eligible": 3,
            "incomplete_or_failed": 0,
        },
        "reconciliation": reconciliation,
        "runs": rows,
        "summary": summaries,
    }
    write_csv(bundle / "runs.csv", rows, run_fields)
    write_csv(bundle / "summary.csv", summaries, summary_fields)
    write_json(bundle / "summary.json", summary_payload)
    write_json(bundle / "matrix_reconciliation.json", reconciliation)
    write_json(bundle / "failure_inventory.json", failure_inventory)
    return bundle

TRANSITION_DATASETS = ("P12", "HumanActivity", "USHCN")
TRANSITION_SEEDS = (2024, 2025, 2026, 2027, 2028)
TRANSITION_RETAINED_MODELS = (
    "LastObservation",
    "GRU_D",
    "mTAN",
    "Warpformer",
    "HyperIMTS",
    "APN",
    "tPatchGNN",
)


def transition_launch(
    label: str,
    *,
    source: str,
    cells: int,
    run_kind: str = "final",
    beta: float | None = None,
) -> dict[str, Any]:
    reference = {
        "path": f"storage/asoc_launch_records/{label}.json",
        "sha256": digest(f"launch-{label}"),
        "campaign_id": f"campaign-{label}",
        "run_kind": run_kind,
        "source_tree_sha256": source,
        "cells": cells,
    }
    if beta is not None:
        reference["beta"] = beta
    return reference


def transition_gate(
    original_source: str,
    intermediate_source: str,
    recovery_source: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    launches = {
        "old": transition_launch("old", source=original_source, cells=108),
        "latent": transition_launch("latent", source=intermediate_source, cells=15),
        "dtami": transition_launch("dtami", source=intermediate_source, cells=15),
    }
    old_beta = transition_launch(
        "failed-beta-0",
        source=intermediate_source,
        cells=5,
        run_kind="final_reliability_beta_0",
        beta=0.0,
    )
    old_beta.update(
        completed_seeds=[2024, 2026, 2027, 2028],
        failed_seed=2025,
        failure_metadata={
            "path": "storage/results/failed-beta-0/run_metadata.json",
            "sha256": digest("failed-beta-0-metadata"),
        },
    )
    launches["failed-beta-0"] = old_beta
    beta_launches = []
    for index, beta in enumerate(MODULE.EXPECTED_BETAS):
        run_kind = next(
            run_kind
            for run_kind, declared_beta
            in MODULE.SOURCE_TRANSITION_RELIABILITY_RUN_KINDS.items()
            if declared_beta == beta
        )
        launch = transition_launch(
            f"beta-{index}",
            source=recovery_source,
            cells=5,
            run_kind=run_kind,
            beta=beta,
        )
        launches[f"beta-{beta}"] = launch
        beta_launches.append(launch)
    gate = {
        "verified": True,
        "transition_id": MODULE.SOURCE_TRANSITION_ID,
        "record_path": "storage/asoc_beta_recovery_record.json",
        "record_sha256": digest("transition-record"),
        "payload_sha256": digest("transition-payload"),
        "original_source_tree_sha256": original_source,
        "from_source_tree_sha256": intermediate_source,
        "to_source_tree_sha256": recovery_source,
        "pre_guard_model_sha256": MODULE.SOURCE_TRANSITION_PRE_GUARD_MODEL_SHA256,
        "corrected_model_sha256": MODULE.SOURCE_TRANSITION_CORRECTED_MODEL_SHA256,
        "allowed_nonuniform_fields": ["source_tree_sha256"],
        "recovery_plan": {
            "path": "asoc/beta_recovery_plan.json",
            "sha256": digest("beta-recovery-plan"),
        },
        "active_cohorts": [
            {
                "id": "retained-comparators",
                "role": "retained",
                "models": list(TRANSITION_RETAINED_MODELS),
                "expected_run_count": 93,
                "source_tree_sha256": original_source,
                "launch_records": [dict(launches["old"])],
            },
            {
                "id": "latent-post-fix",
                "role": "replacement",
                "models": ["Latent_ODE"],
                "expected_run_count": 15,
                "source_tree_sha256": intermediate_source,
                "launch_records": [dict(launches["latent"])],
            },
            {
                "id": "dtami-main",
                "role": "new",
                "models": ["DTAMI_C"],
                "expected_run_count": 15,
                "source_tree_sha256": intermediate_source,
                "launch_records": [dict(launches["dtami"])],
            },
        ],
        "superseded_cohorts": [
            {
                "id": "latent-pre-fix",
                "models": ["Latent_ODE"],
                "expected_run_count": 15,
                "source_tree_sha256": original_source,
                "launch_records": [dict(launches["old"])],
                "replaced_by": "latent-post-fix",
            },
            {
                "id": MODULE.SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT,
                "models": ["DTAMI_C"],
                "expected_run_count": 5,
                "source_tree_sha256": intermediate_source,
                "launch_records": [dict(old_beta)],
                "replaced_by": MODULE.SOURCE_TRANSITION_BETA_COHORT,
            }
        ],
        "reliability_launch_records": [dict(item) for item in beta_launches],
        "post_fix_source_manifest": {
            "path": "storage/source_snapshots/post_fix.json",
            "sha256": digest("post-fix-manifest"),
            "source_tree_sha256": recovery_source,
            "file_count": 240,
        },
        "post_fix_source_snapshot": {
            "path": "storage/source_snapshots/post_fix.tar.gz",
            "sha256": digest("post-fix-snapshot"),
            "source_tree_sha256": recovery_source,
            "file_count": 240,
        },
    }
    return gate, launches


def bind_transition_row(
    row: dict[str, Any],
    *,
    source: str,
    cohort: str,
    launch: dict[str, Any],
) -> dict[str, Any]:
    row.update(
        source_tree_sha256=source,
        source_transition_cohort=cohort,
        launch_record_path=launch["path"],
        campaign_id=launch["campaign_id"],
        source_working_tree_dirty="",
    )
    return row


def write_transition_bundle(root: Path) -> Path:
    bundle = root / "transition-bundle"
    bundle.mkdir()
    original_source = digest("original-source")
    intermediate_source = digest("intermediate-source")
    recovery_source = digest("recovery-source")
    gate, launches = transition_gate(original_source, intermediate_source, recovery_source)
    rows: list[dict[str, Any]] = []

    for dataset_index, dataset in enumerate(TRANSITION_DATASETS):
        for model_index, model in enumerate(TRANSITION_RETAINED_MODELS):
            seeds = (2024,) if model == "LastObservation" else TRANSITION_SEEDS
            for seed in seeds:
                row = make_row(
                    campaign="final",
                    model=model,
                    seed=seed,
                    mse=0.5 + dataset_index / 100 + model_index / 1000,
                    mae=0.4 + dataset_index / 100 + model_index / 1000,
                    dataset=dataset,
                )
                row["source_working_tree_dirty"] = ""
                rows.append(
                    bind_transition_row(
                        row,
                        source=original_source,
                        cohort="retained-comparators",
                        launch=launches["old"],
                    )
                )
        for seed in TRANSITION_SEEDS:
            rows.append(
                bind_transition_row(
                    make_row(
                        campaign="final",
                        model="Latent_ODE",
                        seed=seed,
                        mse=0.3 + dataset_index / 100,
                        mae=0.25 + dataset_index / 100,
                        dataset=dataset,
                    ),
                    source=intermediate_source,
                    cohort="latent-post-fix",
                    launch=launches["latent"],
                )
            )
            rows.append(
                bind_transition_row(
                    make_row(
                        campaign="final",
                        model="DTAMI_C",
                        seed=seed,
                        mse=0.2 + dataset_index / 100,
                        mae=0.15 + dataset_index / 100,
                        beta=0.5,
                        dataset=dataset,
                    ),
                    source=intermediate_source,
                    cohort="dtami-main",
                    launch=launches["dtami"],
                )
            )
            superseded = bind_transition_row(
                make_row(
                    campaign="superseded",
                    model="Latent_ODE",
                    seed=seed,
                    mse=0.35 + dataset_index / 100,
                    mae=0.3 + dataset_index / 100,
                    dataset=dataset,
                ),
                source=original_source,
                cohort="latent-pre-fix",
                launch=launches["old"],
            )
            superseded["original_campaign"] = "final"
            superseded["source_working_tree_dirty"] = ""
            rows.append(superseded)

    for beta in MODULE.EXPECTED_BETAS:
        launch = launches[f"beta-{beta}"]
        for seed in TRANSITION_SEEDS:
            rows.append(
                bind_transition_row(
                    make_row(
                        campaign="reliability",
                        model="DTAMI_C",
                        seed=seed,
                        mse=0.22 + beta / 100,
                        mae=0.17 + beta / 100,
                        beta=beta,
                    ),
                    source=recovery_source,
                    cohort=MODULE.SOURCE_TRANSITION_BETA_COHORT,
                    launch=launch,
                )
            )

    failed_beta_launch = launches["failed-beta-0"]
    for seed in TRANSITION_SEEDS:
        row = bind_transition_row(
            make_row(
                campaign="superseded",
                model="DTAMI_C",
                seed=seed,
                mse=0.4,
                mae=0.35,
                beta=0.0,
            ),
            source=intermediate_source,
            cohort=MODULE.SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT,
            launch=failed_beta_launch,
        )
        row["original_campaign"] = "reliability"
        rows.append(row)

    summaries = final_summary(rows)
    reconciliation = {
        "schema_version": 1,
        "publication_campaign": "final",
        "ready_for_publication": True,
        "expected_models": [
            *TRANSITION_RETAINED_MODELS,
            "Latent_ODE",
            "DTAMI_C",
        ],
        "expected_run_count": 123,
        "observed_final_run_count": 123,
        "eligible_expected_run_count": 123,
        "source_transition_gate": gate,
        "reliability_gate": {
            "schema_version": 1,
            "ready": True,
            "required_USHCN_sweep": {
                "policy": "unconditional",
                "dataset": "USHCN",
                "model": "DTAMI_C",
                "betas": list(MODULE.EXPECTED_BETAS),
                "seeds": list(TRANSITION_SEEDS),
                "trigger_required": False,
                "expected_run_count": 20,
                "observed_run_count": 20,
                "complete": True,
            },
            "HumanActivity_optional_sweep": {
                "policy": "optional-only-after-evaluated-run-trigger",
                "rows_present": False,
                "observed_run_count": 0,
                "all_freshly_verified": False,
                "status": "absent",
                "record_path": None,
                "record_sha256": None,
                "predeclaration_sha256": None,
                "outcome": None,
            },
            "issues": [],
        },
        "issues": [],
    }
    failure_inventory = {
        "schema_version": 1,
        "ready_for_publication": True,
        "blocking_count": 0,
        "issue_count": 0,
        "counts_by_code": {},
        "issues": [],
    }
    run_fields = list(rows[0])
    summary_payload = {
        "schema": {
            "version": 3,
            "run_fields": run_fields,
            "summary_metrics": ["MSE", "MAE"],
            "hash_algorithm": "sha256",
        },
        "provenance": {
            "include_preflight": False,
            "include_reliability": False,
        },
        "run_counts": {
            "discovered": len(rows),
            "execution_complete": len(rows),
            "artifact_valid": len(rows),
            "publication_eligible": 123,
            "incomplete_or_failed": 0,
        },
        "reconciliation": reconciliation,
        "runs": rows,
        "summary": summaries,
    }
    write_csv(bundle / "runs.csv", rows, run_fields)
    write_csv(bundle / "summary.csv", summaries, list(summaries[0]))
    write_json(bundle / "summary.json", summary_payload)
    write_json(bundle / "matrix_reconciliation.json", reconciliation)
    write_json(bundle / "failure_inventory.json", failure_inventory)
    return bundle


def rewrite_transition_runs(bundle: Path, summary: dict[str, Any]) -> None:
    write_json(bundle / "summary.json", summary)
    write_csv(
        bundle / "runs.csv",
        summary["runs"],
        summary["schema"]["run_fields"],
    )


def test_generates_all_machine_readable_and_latex_artifacts(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    output = tmp_path / "publication"

    written = MODULE.generate(bundle, output)

    assert set(written) == set(MODULE.OUTPUT_FILES)
    forecasting = json.loads((output / "forecasting_metrics.json").read_text())
    assert forecasting["model_provenance"] is None
    dtami = next(row for row in forecasting["rows"] if row["model"] == "DTAMI_C")
    assert dtami["n"] == 2
    assert dtami["seeds"] == [2024, 2025]
    assert math.isclose(dtami["MSE"]["mean"], 0.15)
    assert math.isclose(dtami["MSE"]["std"], math.sqrt(0.005))
    assert math.isclose(dtami["MSE"]["ci95_half_width"], 0.6353)
    assert all(
        math.isclose(actual, expected)
        for actual, expected in zip(dtami["MSE"]["ci95_interval"], [-0.4853, 0.7853])
    )

    ranks = json.loads((output / "average_ranks.json").read_text())
    assert ranks["model_provenance"] is None
    assert ranks["policy"]["missing_cells"].startswith("refuse generation")
    assert ranks["rows"][0]["model"] == "DTAMI_C"
    assert ranks["rows"][0]["overall_average_rank"] == 1.0

    cost = json.loads((output / "accuracy_cost.json").read_text())
    assert cost["model_provenance"] is None
    assert cost["units"]["peak_allocated_memory"] == "bytes"
    assert cost["units"]["training_peak_allocated_memory"] == "bytes"
    assert cost["units"]["inference_peak_allocated_memory"] == "bytes"
    assert len(cost["rows"]) == 2
    deterministic = next(row for row in cost["rows"] if row["model"] == "LastObservation")
    learned = next(row for row in cost["rows"] if row["model"] == "DTAMI_C")
    assert deterministic["training_ms_per_iteration"]["applicable"] is False
    assert deterministic["training_ms_per_iteration"]["mean"] is None
    assert deterministic["training_peak_allocated_memory"]["applicable"] is False
    assert learned["training_ms_per_iteration"]["applicable"] is True
    assert learned["training_ms_per_iteration"]["mean"] == 2.0
    assert learned["training_peak_allocated_memory"]["mean"] == 2098176
    assert learned["total_parameters"] == 64
    assert learned["trainable_parameters"] == 64
    beta = json.loads((output / "beta_sensitivity.json").read_text())
    assert beta["schema_version"] == 2
    assert beta["model_provenance"] is None
    assert beta["policy"]["reported_metrics"] == [
        "MSE",
        "MAE",
        "basis_orthogonality_error",
        "normalized_composition_defect",
    ]
    assert [row["beta"] for row in beta["rows"]] == [0.0, 0.1, 0.5, 1.0]
    assert all(row["n"] == 2 for row in beta["rows"])
    for row in beta["rows"]:
        basis = row["basis_orthogonality_error"]
        defect = row["normalized_composition_defect"]
        assert basis == {
            "n": 2,
            "mean": 0.01,
            "std": 0.0,
            "ci95_half_width": 0.0,
            "ci95_interval": [0.01, 0.01],
        }
        assert defect["n"] == row["n"]
        assert defect["mean"] == 0.02
        assert defect["std"] == 0.0

    manifest = json.loads((output / "publication_manifest.json").read_text())
    assert set(manifest["source_bundle"]["sha256"]) == set(MODULE.REQUIRED_BUNDLE_FILES)
    assert set(manifest["artifacts"]) == set(MODULE.OUTPUT_FILES) - {
        "publication_manifest.json"
    }
    forecasting_tex = (output / "forecasting_metrics.tex").read_text()
    assert "DTAMI-C" in forecasting_tex
    assert "pre-guard" not in forecasting_tex
    assert "95\\% CI" in forecasting_tex
    assert "($\\pm$" not in forecasting_tex
    assert "\\scriptsize" in forecasting_tex
    assert "\\setlength{\\tabcolsep}{3pt}" in forecasting_tex
    cost_tex = (output / "accuracy_cost.tex").read_text()
    assert "N/A" in cost_tex
    assert "64/64" in cost_tex
    beta_tex = (output / "beta_sensitivity.tex").read_text()
    assert "Basis error" in beta_tex
    assert "Composition defect" in beta_tex
    assert "\\begin{tabular}{lrrrrrr}" in beta_tex
    assert "MSE 95\\% CI" not in beta_tex
    assert "Basis 95\\% CI" not in beta_tex
    assert beta_tex.count("\\shortstack{") == 28
    assert beta_tex.count("\\strut") == 12
    assert "95\\% CI [0.0100, 0.0100]" in beta_tex
    assert "95\\% CI [0.0200, 0.0200]" in beta_tex
    assert "\\scriptsize" in beta_tex
    assert "\\setlength{\\tabcolsep}{2pt}" in beta_tex
    assert (output / "efficiency_tradeoff.pdf").read_bytes().startswith(b"%PDF-")
    assert (output / "efficiency_tradeoff.png").read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )
    efficiency_svg = (output / "efficiency_tradeoff.svg").read_text()
    assert "<svg" in efficiency_svg
    assert "DTAMI-C" in efficiency_svg


def test_efficiency_figure_uses_parameter_table_without_point_annotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from matplotlib import colors as matplotlib_colors
    from matplotlib import pyplot as plt
    from matplotlib.collections import PathCollection

    datasets = ("HumanActivity", "P12", "USHCN")
    models = ("DTAMI_C", "PatchTST")
    rows: list[dict[str, Any]] = []
    expected_parameters: dict[tuple[str, str], str] = {}
    memory_mib = 0
    for dataset_index, dataset in enumerate(datasets):
        for model_index, model in enumerate(models):
            memory_mib += 1
            parameter_count = (
                dataset_index * len(models) + model_index + 1
            ) * 1000
            expected_parameters[(model, dataset)] = MODULE.format_parameter_count(
                parameter_count
            )
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "MSE": {
                        "mean": 0.1 + 0.01 * dataset_index + 0.001 * model_index,
                        "ci95_half_width": 0.002,
                    },
                    "training_ms_per_iteration": {
                        "applicable": True,
                        "mean": 10.0 + dataset_index + model_index,
                    },
                    "training_peak_allocated_memory": {
                        "mean": float(memory_mib * 1024**2),
                    },
                    "trainable_parameters": parameter_count,
                }
            )

    real_subplots = plt.subplots
    captured: dict[str, Any] = {}

    def recording_subplots(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        figure, grid = real_subplots(*args, **kwargs)
        captured["figure"] = figure
        return figure, grid

    monkeypatch.setattr(plt, "subplots", recording_subplots)
    rendered = MODULE.render_efficiency_figure({"rows": rows})
    assert set(rendered) == {
        "efficiency_tradeoff.pdf",
        "efficiency_tradeoff.png",
        "efficiency_tradeoff.svg",
    }

    axes = captured["figure"].axes
    assert len(axes) == 4
    assert [axis.get_title() for axis in axes[:3]] == list(datasets)
    assert all(not axis.texts for axis in axes[:3])

    parameter_axis = axes[3]
    assert parameter_axis.axison is False
    assert parameter_axis.get_title() == "Trainable parameters"
    assert len(parameter_axis.tables) == 1
    parameter_table = list(parameter_axis.tables)[0]
    cells = parameter_table.get_celld()
    assert [cells[(0, index)].get_text().get_text() for index in range(3)] == list(
        datasets
    )

    sorted_models = sorted(models)
    point_collections = [
        collection
        for collection in axes[0].collections
        if isinstance(collection, PathCollection) and len(collection.get_offsets()) > 0
    ]
    assert len(point_collections) == len(sorted_models)
    for row_index, model in enumerate(sorted_models, start=1):
        row_label = cells[(row_index, -1)].get_text()
        assert row_label.get_text() == MODULE.plain_model_name(model)
        for column_index, dataset in enumerate(datasets):
            assert cells[(row_index, column_index)].get_text().get_text() == (
                expected_parameters[(model, dataset)]
            )
        label_rgb = matplotlib_colors.to_rgba(row_label.get_color())[:3]
        point_rgb = point_collections[row_index - 1].get_facecolors()[0][:3]
        assert label_rgb == pytest.approx(point_rgb)

    memory_legend = axes[0].get_legend()
    assert memory_legend is not None
    assert memory_legend.get_title().get_text() == "Training peak\nallocated (MiB)"
    assert [text.get_text() for text in memory_legend.get_texts()] == [
        "1.0",
        "3.5",
        "6.0",
    ]
    assert all(axis.get_legend() is None for axis in axes[1:])


def test_generation_is_byte_deterministic(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"

    MODULE.generate(bundle, first)
    MODULE.generate(bundle, second)

    for name in MODULE.OUTPUT_FILES:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_refuses_unready_reconciliation_without_writing(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    summary["reconciliation"]["ready_for_publication"] = False
    summary["reconciliation"]["issues"] = [
        {"code": "missing_final_run", "blocking": True}
    ]
    write_json(bundle / "summary.json", summary)
    write_json(bundle / "matrix_reconciliation.json", summary["reconciliation"])
    failure = json.loads((bundle / "failure_inventory.json").read_text())
    failure.update(
        ready_for_publication=False,
        blocking_count=1,
        issue_count=1,
        counts_by_code={"missing_final_run": 1},
        issues=[{"code": "missing_final_run", "blocking": True}],
    )
    write_json(bundle / "failure_inventory.json", failure)
    output = tmp_path / "publication"

    with pytest.raises(MODULE.ArtifactError, match="not publication-ready"):
        MODULE.generate(bundle, output)

    assert not output.exists()


def test_refuses_nonfinite_json_without_writing(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    summary["runs"][0]["MSE"] = float("nan")
    write_json(bundle / "summary.json", summary, allow_nan=True)

    with pytest.raises(MODULE.ArtifactError, match="Non-finite JSON constant"):
        MODULE.generate(bundle, tmp_path / "publication")

@pytest.mark.parametrize(
    ("beta", "run_kind"),
    [
        (0.0, "final_reliability_beta_0"),
        (0.1, "final_reliability_beta_0p1"),
        (0.5, "final_reliability_beta_0p5"),
        (1.0, "final_reliability_beta_1p0"),
    ],
)
def test_beta_run_kind_uses_frozen_final_labels(
    beta: float, run_kind: str
) -> None:
    assert MODULE.expected_beta_run_kind(beta) == run_kind
    assert MODULE.SOURCE_TRANSITION_RELIABILITY_RUN_KINDS[run_kind] == beta


def test_rejects_legacy_unprefixed_beta_run_kind(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row["campaign"] == "reliability" and row["beta"] == 0.0
    )
    target["run_kind"] = "reliability_beta_0"
    write_json(bundle / "summary.json", summary)
    write_csv(bundle / "runs.csv", summary["runs"], summary["schema"]["run_fields"])

    with pytest.raises(MODULE.ArtifactError, match="Run kind does not encode beta"):
        MODULE.load_and_validate_bundle(bundle)


@pytest.mark.parametrize("field", MODULE.BETA_DIAGNOSTIC_METRICS)
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("", "Missing or non-numeric value"),
        (-0.1, "is below 0.0"),
    ],
)
def test_rejects_missing_or_negative_beta_diagnostic(
    tmp_path: Path,
    field: str,
    value: Any,
    message: str,
) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row for row in summary["runs"] if row["campaign"] == "reliability"
    )
    target[field] = value
    write_json(bundle / "summary.json", summary)
    write_csv(bundle / "runs.csv", summary["runs"], summary["schema"]["run_fields"])

    with pytest.raises(MODULE.ArtifactError, match=message):
        MODULE.load_and_validate_bundle(bundle)


@pytest.mark.parametrize("field", MODULE.BETA_DIAGNOSTIC_METRICS)
def test_rejects_nonfinite_beta_diagnostic_before_rendering(
    tmp_path: Path, field: str
) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row for row in summary["runs"] if row["campaign"] == "reliability"
    )
    target[field] = float("inf")
    final_rows = [
        row for row in summary["runs"] if row["campaign"] == "final"
    ]

    with pytest.raises(MODULE.ArtifactError, match=rf"Non-finite value.*{field}"):
        MODULE.validate_beta_rows(
            summary["runs"],
            final_rows,
            summary["reconciliation"],
            None,
        )



def test_refuses_incomplete_beta_sweep(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path, omit_beta=0.1)

    with pytest.raises(MODULE.ArtifactError, match="Incomplete beta coefficient set"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_refuses_disagreement_between_json_and_csv(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    summary["summary"][0]["MSE_mean"] += 1.0
    write_json(bundle / "summary.json", summary)

    with pytest.raises(MODULE.ArtifactError, match="summary.csv.*disagrees"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_rank_policy_uses_exact_midranks_and_refuses_missing_cells() -> None:
    def row(dataset: str, model: str, mse: float, mae: float) -> dict[str, Any]:
        return {
            "dataset": dataset,
            "model": model,
            "MSE": {"mean": mse},
            "MAE": {"mean": mae},
        }

    complete = [
        row("D1", "A", 1.0, 1.0),
        row("D1", "B", 1.0, 2.0),
        row("D2", "A", 2.0, 1.0),
        row("D2", "B", 1.0, 1.0),
    ]
    ranks = MODULE.build_average_ranks(complete)
    a = next(item for item in ranks["rows"] if item["model"] == "A")
    b = next(item for item in ranks["rows"] if item["model"] == "B")
    assert a["MSE_average_rank"] == 1.75
    assert b["MSE_average_rank"] == 1.25
    assert a["MAE_average_rank"] == 1.25
    assert b["MAE_average_rank"] == 1.75

    with pytest.raises(MODULE.ArtifactError, match="panel is incomplete"):
        MODULE.build_average_ranks(complete[:-1])


def test_retains_nonblocking_failures_in_json_and_latex(tmp_path: Path) -> None:
    issue = {
        "scope": "run",
        "code": "failed_preflight",
        "blocking": False,
        "message": "Synthetic retained failure.",
        "dataset": "USHCN",
        "model": "candidate",
        "seed": 2024,
    }
    bundle = write_bundle(tmp_path, failure_issues=[issue])
    output = tmp_path / "publication"

    MODULE.generate(bundle, output)

    inventory = json.loads((output / "failure_inventory.json").read_text())
    assert inventory["issue_count"] == 1
    assert inventory["counts_by_code"] == {"failed_preflight": 1}
    assert inventory["issues"] == [issue]
    latex = (output / "failure_inventory.tex").read_text()
    assert "failed\\_preflight" in latex
    assert "& 0 & 1" in latex


def test_recomputes_and_validates_student_t_confidence_interval(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    dtami = next(row for row in summary["summary"] if row["model"] == "DTAMI_C")
    dtami["MSE_ci95"] += 0.01
    write_json(bundle / "summary.json", summary)
    write_csv(
        bundle / "summary.csv",
        summary["summary"],
        list(summary["summary"][0]),
    )

    with pytest.raises(MODULE.ArtifactError, match="Summary field MSE_ci95 disagrees"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_rejects_nonconstant_parameter_counts_across_seeds(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row["campaign"] == "final"
        and row["model"] == "DTAMI_C"
        and row["seed"] == 2025
    )
    target["total_parameters"] = 65
    write_json(bundle / "summary.json", summary)
    write_csv(bundle / "runs.csv", summary["runs"], summary["schema"]["run_fields"])

    with pytest.raises(MODULE.ArtifactError, match="Inconsistent total_parameters"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_rejects_missing_learned_training_time(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row["campaign"] == "final" and row["model"] == "DTAMI_C"
    )
    target["training_ms_per_iteration"] = ""
    write_json(bundle / "summary.json", summary)
    write_csv(bundle / "runs.csv", summary["runs"], summary["schema"]["run_fields"])

    with pytest.raises(MODULE.ArtifactError, match="training_ms_per_iteration"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_rejects_missing_learned_training_peak(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row["campaign"] == "final" and row["model"] == "DTAMI_C"
    )
    target["training_peak_allocated_memory"] = ""
    write_json(bundle / "summary.json", summary)
    write_csv(bundle / "runs.csv", summary["runs"], summary["schema"]["run_fields"])

    with pytest.raises(MODULE.ArtifactError, match="training_peak_allocated_memory"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_rejects_combined_peak_that_disagrees_with_phases(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]

        if row["campaign"] == "final" and row["model"] == "DTAMI_C"
    )
    target["peak_allocated_memory"] += 1
    write_json(bundle / "summary.json", summary)
    write_csv(bundle / "runs.csv", summary["runs"], summary["schema"]["run_fields"])

    with pytest.raises(MODULE.ArtifactError, match="Combined peak memory"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_human_activity_trigger_requires_strict_aggregation_verification() -> None:
    row = {
        "reliability_trigger_required": True,
        "reliability_trigger_verified": True,
        "reliability_trigger_outcome": "run",
        "reliability_trigger_record_path": "asoc/human_activity_beta_trigger.json",
        "reliability_trigger_record_sha256": digest("trigger"),
        "reliability_trigger_predeclaration_sha256": digest("predeclaration"),
    }
    MODULE.validate_human_activity_trigger(row, "synthetic")

    row["reliability_trigger_verified"] = False
    with pytest.raises(MODULE.ArtifactError, match="not freshly verified"):
        MODULE.validate_human_activity_trigger(row, "synthetic")


def test_rejects_reliability_gate_disagreement(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    gate = summary["reconciliation"]["reliability_gate"]
    gate["required_USHCN_sweep"]["observed_run_count"] = 7
    write_json(bundle / "summary.json", summary)
    write_json(
        bundle / "matrix_reconciliation.json",
        summary["reconciliation"],
    )

    with pytest.raises(MODULE.ArtifactError, match="USHCN beta rows disagree"):
        MODULE.generate(bundle, tmp_path / "publication")


def test_accepts_exact_attested_source_transition(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    output = tmp_path / "transition-publication"

    MODULE.generate(bundle, output)

    manifest = json.loads((output / "publication_manifest.json").read_text())
    policy = manifest["policies"]["source_transition"]
    assert policy["verified_by_strict_aggregation"] is True
    assert policy["transition_id"] == MODULE.SOURCE_TRANSITION_ID
    assert policy["allowed_nonuniform_fields"] == ["source_tree_sha256"]
    assert (
        policy["pre_guard_model_sha256"]
        == MODULE.SOURCE_TRANSITION_PRE_GUARD_MODEL_SHA256
    )
    assert policy["active_cohort_counts"] == {
        "retained-comparators": 93,
        "latent-post-fix": 15,
        "dtami-main": 15,
    }
    assert policy["superseded_cohort_counts"] == {
        "latent-pre-fix": 15,
        MODULE.SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT: 5,
    }
    assert (
        policy["corrected_model_sha256"]
        == MODULE.SOURCE_TRANSITION_CORRECTED_MODEL_SHA256
    )
    assert policy["post_recovery_source_snapshot"]["source_tree_sha256"] == (
        policy["to_source_tree_sha256"]
    )
    assert policy["reliability_run_count"] == 20

    provenance = manifest["policies"]["model_provenance"]
    assert provenance["canonical_model"] == "DTAMI_C"
    assert provenance["display_label"] == "DTAMI-C"
    assert provenance["verified_by_strict_aggregation"] is True
    assert provenance["transition_id"] == MODULE.SOURCE_TRANSITION_ID
    main_provenance = provenance["main_results"]
    assert main_provenance == {
        "canonical_model": "DTAMI_C",
        "display_label": "DTAMI-C",
        "evidence_id": "dtami-main",
        "source_role": "main_experiment_source",
        "source_tree_sha256": policy["from_source_tree_sha256"],
        "model_sha256": MODULE.SOURCE_TRANSITION_PRE_GUARD_MODEL_SHA256,
        "run_count": 15,
        "datasets": ["HumanActivity", "P12", "USHCN"],
        "seeds": [2024, 2025, 2026, 2027, 2028],
    }
    beta_provenance = provenance["beta_sensitivity"]
    assert beta_provenance["canonical_model"] == "DTAMI_C"
    assert beta_provenance["display_label"] == "DTAMI-C"
    assert beta_provenance["evidence_id"] == MODULE.SOURCE_TRANSITION_BETA_COHORT
    assert beta_provenance["source_role"] == "reliability_experiment_source"
    assert beta_provenance["source_tree_sha256"] == policy["to_source_tree_sha256"]
    assert (
        beta_provenance["model_sha256"]
        == MODULE.SOURCE_TRANSITION_CORRECTED_MODEL_SHA256
    )
    assert beta_provenance["run_count"] == 20
    assert beta_provenance["artifact_row_count"] == 20
    assert beta_provenance["all_artifact_rows_verified"] is True
    assert beta_provenance["datasets"] == ["USHCN"]
    assert beta_provenance["seeds"] == [2024, 2025, 2026, 2027, 2028]
    assert beta_provenance["betas"] == [0.0, 0.1, 0.5, 1.0]

    for name in (
        "forecasting_metrics.json",
        "average_ranks.json",
        "accuracy_cost.json",
    ):
        payload = json.loads((output / name).read_text())
        assert payload["model_provenance"] == main_provenance
        assert any(row["model"] == "DTAMI_C" for row in payload["rows"])
    beta_payload = json.loads((output / "beta_sensitivity.json").read_text())
    assert beta_payload["model_provenance"] == beta_provenance
    assert beta_payload["policy"]["model"] == "DTAMI_C"

    for name in (
        "forecasting_metrics.tex",
        "average_ranks.tex",
        "accuracy_cost.tex",
    ):
        rendered = (output / name).read_text()
        assert "DTAMI-C" in rendered
        assert "pre-guard" not in rendered
        assert "SVD-guarded" not in rendered
    beta_tex = (output / "beta_sensitivity.tex").read_text()
    assert "DTAMI-C" in beta_tex
    assert "pre-guard" not in beta_tex
    assert "SVD-guarded" not in beta_tex
    efficiency_svg = (output / "efficiency_tradeoff.svg").read_text()
    assert "DTAMI-C" in efficiency_svg
    assert "Accuracy–efficiency trade-off (audited main runs)" in efficiency_svg
    assert "pre-guard" not in efficiency_svg
    assert "SVD-guarded" not in efficiency_svg

    png = (output / "efficiency_tradeoff.png").read_bytes()
    width = int.from_bytes(png[16:20], "big")
    height = int.from_bytes(png[20:24], "big")
    assert width > 1500
    assert height > 1200
    assert width / height < 1.6


def test_snapshot_attestation_allows_missing_clean_source_for_all_active_rows(
    tmp_path: Path,
) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    attested_cohorts = {
        *MODULE.SOURCE_TRANSITION_ACTIVE_COHORTS,
        MODULE.SOURCE_TRANSITION_BETA_COHORT,
    }
    attested_rows = [
        row
        for row in summary["runs"]
        if row.get("source_transition_cohort") in attested_cohorts
    ]
    assert len(attested_rows) == 143
    assert {row["source_working_tree_dirty"] for row in attested_rows} == {""}

    validated = MODULE.load_and_validate_bundle(bundle)

    assert len(validated["final_rows"]) == 123
    assert len(validated["beta_rows"]) == 20


def test_rejects_transition_row_mapped_to_wrong_source(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row.get("source_transition_cohort") == "retained-comparators"
    )
    target["source_tree_sha256"] = summary["reconciliation"][
        "source_transition_gate"
    ]["to_source_tree_sha256"]
    rewrite_transition_runs(bundle, summary)

    with pytest.raises(
        MODULE.ArtifactError,
        match="Final row source-transition mapping changed",
    ):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_broadened_transition_exception_scope(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    summary["reconciliation"]["source_transition_gate"][
        "allowed_nonuniform_fields"
    ].append("dependency_lock_sha256")
    write_json(bundle / "summary.json", summary)
    write_json(
        bundle / "matrix_reconciliation.json",
        summary["reconciliation"],
    )

    with pytest.raises(
        MODULE.ArtifactError,
        match="exception scope changed",
    ):
        MODULE.load_and_validate_bundle(bundle)


def test_mixed_sources_still_fail_without_transition_gate(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row["campaign"] == "final" and row["model"] == "DTAMI_C"
    )
    target["source_tree_sha256"] = digest("unattested-source")
    write_json(bundle / "summary.json", summary)
    write_csv(
        bundle / "runs.csv",
        summary["runs"],
        summary["schema"]["run_fields"],
    )

    with pytest.raises(
        MODULE.ArtifactError,
        match="Inconsistent source_tree_sha256",
    ):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_required_beta_row_with_unattested_launch(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row["campaign"] == "reliability"
        and row["dataset"] == "USHCN"
        and row["model"] == "DTAMI_C"
    )
    target["launch_record_path"] = (
        "storage/asoc_launch_records/unattested-beta.json"
    )
    target["source_transition_cohort"] = ""
    rewrite_transition_runs(bundle, summary)

    with pytest.raises(
        MODULE.ArtifactError,
        match="Required USHCN beta row is not bound to an attested recovered launch",
    ):
        MODULE.load_and_validate_bundle(bundle)


def test_missing_clean_source_fails_without_snapshot_attestation(
    tmp_path: Path,
) -> None:
    bundle = write_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row["campaign"] == "final" and row["model"] == "DTAMI_C"
    )
    target["source_working_tree_dirty"] = ""
    write_json(bundle / "summary.json", summary)
    write_csv(
        bundle / "runs.csv",
        summary["runs"],
        summary["schema"]["run_fields"],
    )

    with pytest.raises(MODULE.ArtifactError, match="Source is not recorded clean"):
        MODULE.load_and_validate_bundle(bundle)


def test_snapshot_attestation_never_accepts_dirty_true(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row.get("source_transition_cohort") == "latent-post-fix"
    )
    target["source_working_tree_dirty"] = True
    rewrite_transition_runs(bundle, summary)

    with pytest.raises(MODULE.ArtifactError, match="Source is not recorded clean"):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_incomplete_reliability_beta_panel(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    references = summary["reconciliation"]["source_transition_gate"][
        "reliability_launch_records"
    ]
    references[1]["run_kind"] = "final_reliability_beta_0"
    references[1]["beta"] = 0.0
    write_json(bundle / "summary.json", summary)
    write_json(
        bundle / "matrix_reconciliation.json",
        summary["reconciliation"],
    )

    with pytest.raises(
        MODULE.ArtifactError,
        match="Recovered reliability run-kind, beta, or campaign panel changed",
    ):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_tampered_pre_guard_model_digest(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    summary["reconciliation"]["source_transition_gate"][
        "pre_guard_model_sha256"
    ] = digest("rogue-pre-guard-model")
    write_json(bundle / "summary.json", summary)
    write_json(bundle / "matrix_reconciliation.json", summary["reconciliation"])

    with pytest.raises(MODULE.ArtifactError, match="Pre-guard DTAMI-C model digest"):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_tampered_recovery_model_digest(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    summary["reconciliation"]["source_transition_gate"][
        "corrected_model_sha256"
    ] = digest("rogue-corrected-model")
    write_json(bundle / "summary.json", summary)
    write_json(bundle / "matrix_reconciliation.json", summary["reconciliation"])

    with pytest.raises(MODULE.ArtifactError, match="model digest"):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_tampered_recovery_snapshot_source(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    gate = summary["reconciliation"]["source_transition_gate"]
    gate["post_fix_source_snapshot"]["source_tree_sha256"] = gate[
        "from_source_tree_sha256"
    ]
    write_json(bundle / "summary.json", summary)
    write_json(bundle / "matrix_reconciliation.json", summary["reconciliation"])

    with pytest.raises(MODULE.ArtifactError, match="snapshot reference changed"):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_old_beta_zero_row_left_active(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    target = next(
        row
        for row in summary["runs"]
        if row.get("source_transition_cohort")
        == MODULE.SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT
    )
    target["campaign"] = "reliability"
    target["original_campaign"] = ""
    target["source_transition_cohort"] = ""
    rewrite_transition_runs(bundle, summary)

    with pytest.raises(
        MODULE.ArtifactError,
        match="not bound to an attested recovered launch",
    ):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_duplicate_superseded_beta_seed(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    rows = [
        row
        for row in summary["runs"]
        if row.get("source_transition_cohort")
        == MODULE.SOURCE_TRANSITION_SUPERSEDED_BETA_COHORT
    ]
    rows[-1]["seed"] = rows[0]["seed"]
    rewrite_transition_runs(bundle, summary)

    with pytest.raises(MODULE.ArtifactError, match="Superseded beta=0 mapping"):
        MODULE.load_and_validate_bundle(bundle)


def test_rejects_duplicate_recovered_beta_seed(tmp_path: Path) -> None:
    bundle = write_transition_bundle(tmp_path)
    summary = json.loads((bundle / "summary.json").read_text())
    recovered = [
        row
        for row in summary["runs"]
        if row.get("source_transition_cohort")
        == MODULE.SOURCE_TRANSITION_BETA_COHORT
        and row.get("beta") == 0.5
    ]
    recovered[-1]["seed"] = recovered[0]["seed"]
    rewrite_transition_runs(bundle, summary)

    with pytest.raises(MODULE.ArtifactError, match="Recovered reliability mapping"):
        MODULE.load_and_validate_bundle(bundle)

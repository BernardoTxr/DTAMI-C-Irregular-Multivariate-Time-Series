import copy
import json
from pathlib import Path

import pytest

from asoc.run_real_data import source_tree_fingerprint
from asoc.selection_gate import (
    GateError,
    build_frozen_record,
    verify_record,
    write_json_atomic,
)


GRAPH = ["tPatchGNN"]
CONTINUOUS = ["Latent_ODE"]
DATASETS = ["P12", "HumanActivity", "USHCN"]
PAIR = {"graph_or_patch": "tPatchGNN", "continuous_time": "Latent_ODE"}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def selection_fixture(tmp_path: Path) -> dict[str, Path]:
    asoc_dir = tmp_path / "asoc"
    asoc_dir.mkdir()
    campaign = {
        "datasets": {name: {} for name in DATASETS},
        "model_groups": {
            "candidates": {
                "selection_status": "frozen",
                "graph_or_patch": GRAPH,
                "continuous_time": CONTINUOUS,
            }
        },
        "candidate_selection_policy": {"current_selection": PAIR},
    }
    matrix = {
        "datasets": {name: {} for name in DATASETS},
        "models": {
            "preflight_candidates": {
                "graph_or_patch": GRAPH,
                "continuous_time": CONTINUOUS,
            },
            "final_selection": {"status": "frozen", **PAIR},
        },
    }
    campaign_path = asoc_dir / "real_data_campaign.json"
    matrix_path = asoc_dir / "experiment_matrix.json"
    rationale_path = asoc_dir / "selection_rationale.md"
    evidence_path = asoc_dir / "selection_evidence.json"
    write_json(campaign_path, campaign)
    write_json(matrix_path, matrix)
    rationale_path.write_text(
        "The pair was fixed before any run; this record attests feasibility only.",
        encoding="utf-8",
    )

    attempts = []
    categories = {**{name: "graph_or_patch" for name in GRAPH}, **{name: "continuous_time" for name in CONTINUOUS}}
    for model in [*GRAPH, *CONTINUOUS]:
        for dataset in DATASETS:
            attempts.append(
                {
                    "attempt_id": f"campaign-{model}-{dataset}",
                    "model": model,
                    "category": categories[model],
                    "dataset": dataset,
                    "seed": 2024,
                    "attempted": True,
                    "process_exit_code": 0,
                    "status": "completed",
                    "best_validation_loss": 0.25,
                    "checkpoint_reload": {
                        "required": True,
                        "status": "succeeded",
                        "succeeded": True,
                        "strict": True,
                        "source": "pytorch_model.bin",
                        "format": "pytorch_model.bin",
                        "missing_keys": [],
                        "unexpected_keys": [],
                    },
                    "run_metadata": {
                        "path": f"storage/runs/{model}/{dataset}/run_metadata.json",
                        "sha256": "a" * 64,
                    },
                    "failure_reason": None,
                }
            )
    evidence = {
        "schema_version": 1,
        "kind": "asoc-candidate-preflight-selection-evidence",
        "campaign_id": "candidate-preflight-001",
        "run_kind": "preflight",
        "source_launch_record": {
            "path": "storage/asoc_launch_records/preflight.json",
            "sha256": "b" * 64,
        },
        "attempts": attempts,
    }
    write_json(evidence_path, evidence)
    return {
        "campaign": campaign_path,
        "matrix": matrix_path,
        "rationale": rationale_path,
        "evidence": evidence_path,
        "record": asoc_dir / "selection_record.json",
    }


def build(paths: dict[str, Path], repo_root: Path) -> dict:
    return build_frozen_record(
        repo_root=repo_root,
        campaign_path=paths["campaign"],
        matrix_path=paths["matrix"],
        evidence_paths=[paths["evidence"]],
        graph_or_patch=PAIR["graph_or_patch"],
        continuous_time=PAIR["continuous_time"],
        rationale_path=paths["rationale"],
        frozen_at_utc="2026-10-26T12:00:00+00:00",
    )


def test_freeze_and_verify_all_6_fixed_pair_cells(tmp_path: Path) -> None:
    paths = selection_fixture(tmp_path)
    record = build(paths, tmp_path)
    write_json_atomic(paths["record"], record)

    verified = verify_record(paths["record"], tmp_path)

    assert verified["status"] == "frozen"
    assert verified["selection"] == PAIR
    assert verified["audit"]["expected_candidate_cells"] == 6
    assert verified["audit"]["attempted_candidate_cells"] == 6
    assert len(verified["audit"]["selected_qualifying_attempt_ids"]) == 6
    assert verified["policy"]["test_results_permitted"] is False
    assert not Path(verified["evidence_files"][0]["path"]).is_absolute()
    template = json.loads(
        (Path(__file__).parents[1] / "asoc" / "selection_record.json").read_text(
            encoding="utf-8"
        )
    )
    assert verified["schema_version"] == template["schema_version"]
    assert verified["kind"] == template["kind"]
    assert verified["policy"] == template["policy"]
    assert verified["selection"] == template["selection"]


@pytest.mark.parametrize("field", ["MSE", "MAE", "test_metric", "loss_test"])
def test_selection_evidence_rejects_test_metric_fields(
    tmp_path: Path, field: str
) -> None:
    paths = selection_fixture(tmp_path)
    evidence = json.loads(paths["evidence"].read_text(encoding="utf-8"))
    evidence["attempts"][0][field] = 0.1
    write_json(paths["evidence"], evidence)

    with pytest.raises(GateError, match="forbidden test-metric field"):
        build(paths, tmp_path)


def test_selection_requires_every_candidate_dataset_attempt(tmp_path: Path) -> None:
    paths = selection_fixture(tmp_path)
    evidence = json.loads(paths["evidence"].read_text(encoding="utf-8"))
    evidence["attempts"][0]["attempted"] = False
    write_json(paths["evidence"], evidence)

    with pytest.raises(GateError, match="not all candidate cells were attempted"):
        build(paths, tmp_path)


@pytest.mark.parametrize("broken_field", ["best_validation_loss", "checkpoint_reload"])
def test_fixed_pair_cells_require_validation_and_strict_reload(
    tmp_path: Path, broken_field: str
) -> None:
    paths = selection_fixture(tmp_path)
    evidence = json.loads(paths["evidence"].read_text(encoding="utf-8"))
    selected = next(
        item
        for item in evidence["attempts"]
        if item["model"] == "tPatchGNN" and item["dataset"] == "P12"
    )
    if broken_field == "best_validation_loss":
        selected[broken_field] = None
    else:
        selected[broken_field]["strict"] = False
    write_json(paths["evidence"], evidence)

    with pytest.raises(GateError, match="exactly one qualifying attempt"):
        build(paths, tmp_path)


def test_selection_cross_checks_campaign_and_matrix_pair(tmp_path: Path) -> None:
    paths = selection_fixture(tmp_path)
    matrix = json.loads(paths["matrix"].read_text(encoding="utf-8"))
    matrix["models"]["final_selection"]["graph_or_patch"] = "synthetic-mismatch"
    write_json(paths["matrix"], matrix)

    with pytest.raises(GateError, match="pairs disagree"):
        build(paths, tmp_path)


def test_source_fingerprint_includes_gate_records(tmp_path: Path) -> None:
    asoc_dir = tmp_path / "asoc"
    asoc_dir.mkdir()
    selection = asoc_dir / "selection_record.json"
    trigger = asoc_dir / "human_activity_beta_trigger.json"
    selection.write_text('{"status":"not-frozen"}\n', encoding="utf-8")
    trigger.write_text('{"status":"not-frozen"}\n', encoding="utf-8")

    first = source_tree_fingerprint(tmp_path)
    trigger.write_text('{"status":"frozen-not-evaluated"}\n', encoding="utf-8")
    second = source_tree_fingerprint(tmp_path)

    assert first["file_count"] == 2
    assert first["sha256"] != second["sha256"]

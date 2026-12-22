import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from asoc.run_dashboard import (
    DashboardHTTPServer,
    DashboardPaths,
    build_snapshot,
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def dashboard_paths(tmp_path: Path) -> DashboardPaths:
    config = {
        "seeds": [1, 2],
        "datasets": {"A": {}, "B": {}},
        "model_groups": {
            "mandatory": ["Last", "GRU"],
            "proposed": ["New"],
            "candidates": {
                "selection_status": "frozen",
                "graph_or_patch": ["Graph"],
                "continuous_time": ["ODE"],
            },
        },
        "candidate_selection_policy": {
            "current_selection": {
                "graph_or_patch": "Graph",
                "continuous_time": "ODE",
            }
        },
        "models": {
            "Last": {"train": False},
            "GRU": {"train": True},
            "New": {"train": True},
            "Graph": {"train": True},
            "ODE": {"train": True},
        },
    }
    matrix = {
        "reliability_policy": {
            "required_sweep": {
                "model": "New",
                "dataset": "B",
                "betas": [0.0, 0.5],
                "seeds": [1, 2],
            }
        }
    }
    config_path = tmp_path / "asoc" / "real_data_campaign.json"
    matrix_path = tmp_path / "asoc" / "experiment_matrix.json"
    write_json(config_path, config)
    write_json(matrix_path, matrix)
    return DashboardPaths(
        repo_root=tmp_path,
        records_dir=tmp_path / "storage" / "asoc_launch_records",
        results_root=tmp_path / "storage" / "results",
        campaign_config=config_path,
        experiment_matrix=matrix_path,
        workflow_status=tmp_path / "storage" / "asoc_campaign_status.json",
    )


def cell(
    model: str,
    dataset: str,
    seed: int,
    status: str,
    *,
    artifact_root: str | None = None,
) -> dict:
    value = {
        "model": model,
        "dataset": dataset,
        "seed": seed,
        "role": "test",
        "status": status,
        "started_at": "2026-10-27T10:00:00+00:00",
    }
    if artifact_root:
        value["artifact_root"] = artifact_root
    if status == "completed":
        value["completed_at"] = "2026-10-27T10:01:00+00:00"
        value["verification"] = {
            "errors": [],
            "runs": [{"metrics": {"MSE": 0.25, "MAE": 0.2}}],
        }
    if status == "failed":
        value["completed_at"] = "2026-10-27T10:01:00+00:00"
        value["exit_code"] = 1
        value["verification"] = {
            "errors": ["process exited with code 1"],
            "runs": [],
        }
    return value


def launch_record(
    campaign_id: str,
    run_kind: str,
    cells: list[dict],
    *,
    status: str = "running",
    beta: float | None = None,
) -> dict:
    value = {
        "campaign": "test-campaign",
        "campaign_id": campaign_id,
        "run_kind": run_kind,
        "started_at": "2026-10-27T10:00:00+00:00",
        "completed_at": None,
        "status": status,
        "config_overrides": {},
        "cells": cells,
    }
    if beta is not None:
        value["config_overrides"] = {"dtami_c_beta": {"resolved": beta}}
    return value


def test_snapshot_tracks_expected_matrices_live_metadata_and_failures(
    dashboard_paths: DashboardPaths,
) -> None:
    records = dashboard_paths.records_dir
    artifact = (
        dashboard_paths.results_root
        / "A"
        / "A"
        / "GRU"
        / "active"
        / "1_1"
        / "timestamp"
        / "iter0"
    )
    write_json(
        artifact / "run_metadata.json",
        {
            "run_status": "training",
            "stopping_epoch": 7,
            "latest_validation_loss": 0.123,
            "validation_events": 7,
            "trainable_parameters": 42,
        },
    )
    relative_artifact = artifact.parents[1].relative_to(dashboard_paths.repo_root)
    final_cells = [
        cell("Last", "A", 1, "completed"),
        cell(
            "GRU",
            "A",
            1,
            "running",
            artifact_root=relative_artifact.as_posix(),
        ),
        cell("Graph", "A", 1, "failed"),
    ]
    write_json(
        records / "final.json",
        launch_record("final-1", "final", final_cells),
    )
    write_json(
        records / "beta.json",
        launch_record(
            "beta-1",
            "reliability_beta_0p0",
            [cell("New", "B", 1, "completed")],
            status="completed",
            beta=0.0,
        ),
    )
    write_json(
        dashboard_paths.workflow_status,
        {
            "schema_version": 1,
            "workflow": "complete-campaign",
            "status": "running",
            "started_at": "2026-10-27T10:00:00+00:00",
            "updated_at": "2026-10-27T10:01:00+00:00",
            "completed_at": None,
            "active_step": "final_panel",
            "steps": [
                {
                    "id": "final_panel",
                    "label": "Final panel",
                    "status": "running",
                    "started_at": "2026-10-27T10:00:00+00:00",
                    "completed_at": None,
                    "exit_code": None,
                }
            ],
        },
    )

    snapshot = build_snapshot(dashboard_paths)

    # Last runs once on each dataset; four learned models run two seeds each.
    assert snapshot["expected_campaign"]["main_final"]["expected"] == 18
    assert snapshot["expected_campaign"]["main_final"]["completed"] == 1
    assert snapshot["expected_campaign"]["main_final"]["running"] == 1
    assert snapshot["expected_campaign"]["main_final"]["failed"] == 1
    assert snapshot["expected_campaign"]["main_final"]["missing"] == 15
    assert snapshot["expected_campaign"]["required_reliability"]["expected"] == 4
    assert snapshot["expected_campaign"]["required_reliability"]["completed"] == 1
    assert snapshot["workflow"]["active_step"] == "final_panel"
    assert snapshot["discovered"]["launch_records"] == 2
    assert snapshot["failures"][0]["errors"] == ["process exited with code 1"]

    active = next(
        event
        for event in snapshot["latest_runs"]
        if event["model"] == "GRU"
    )
    assert active["live"]["run_status"] == "training"
    assert active["live"]["stopping_epoch"] == 7
    assert active["live"]["latest_validation_loss"] == pytest.approx(0.123)


def test_invalid_record_and_symlink_are_not_followed(
    dashboard_paths: DashboardPaths, tmp_path: Path
) -> None:
    dashboard_paths.records_dir.mkdir(parents=True)
    (dashboard_paths.records_dir / "broken.json").write_text("{", encoding="utf-8")
    outside = tmp_path / "outside.json"
    write_json(outside, launch_record("outside", "final", []))
    (dashboard_paths.records_dir / "linked.json").symlink_to(outside)

    snapshot = build_snapshot(dashboard_paths)

    assert snapshot["discovered"]["launch_records"] == 0
    assert [warning["source"] for warning in snapshot["warnings"]] == [
        "broken.json"
    ]


def test_unfrozen_selection_cannot_appear_complete(
    dashboard_paths: DashboardPaths,
) -> None:
    config = json.loads(dashboard_paths.campaign_config.read_text(encoding="utf-8"))
    config["candidate_selection_policy"]["current_selection"] = None
    write_json(dashboard_paths.campaign_config, config)

    snapshot = build_snapshot(dashboard_paths)
    final = snapshot["expected_campaign"]["main_final"]

    assert final["definition_complete"] is False
    assert final["complete"] is False
    assert (
        "fixed-pair feasibility attestation is not frozen"
        in final["definition"]["issues"]
    )


def test_http_server_exposes_only_fixed_read_only_routes(
    dashboard_paths: DashboardPaths,
) -> None:
    server = DashboardHTTPServer(("127.0.0.1", 0), dashboard_paths, 2.0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + "/api/status", timeout=3) as response:
            status = json.loads(response.read())
            assert response.headers["Cache-Control"] == "no-store"
            assert response.headers["X-Frame-Options"] == "DENY"
        assert status["schema_version"] == 1

        with urlopen(base + "/", timeout=3) as response:
            assert b"DTAMI-C campaign" in response.read()

        with pytest.raises(HTTPError) as missing:
            urlopen(base + "/not-a-route", timeout=3)
        assert missing.value.code == 404

        with pytest.raises(HTTPError) as post:
            urlopen(Request(base + "/api/status", method="POST"), timeout=3)
        assert post.value.code == 405
        assert json.loads(post.value.read())["status"] == "read-only"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

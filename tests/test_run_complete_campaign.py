import argparse
import json
from types import SimpleNamespace

import pytest

import asoc.run_complete_campaign as campaign


def _args(status_file, *, dry_run=False):
    return argparse.Namespace(
        status_file=status_file,
        lock_file=status_file.with_suffix(".lock"),
        python="/venv/bin/python",
        dry_run=dry_run,
    )


def test_declared_workflow_has_exact_publication_total() -> None:
    status = campaign.initial_status()

    assert [step["expected_cells"] for step in campaign.STEPS] == [108, 15, 20]
    assert sum(step["expected_cells"] for step in campaign.STEPS) == 143
    assert status["expected_publication_cells"] == 143
    assert status["status"] == "running"
    assert all(step["status"] == "planned" for step in status["steps"])


def test_main_runs_declared_steps_and_publishes_completed_status(
    tmp_path, monkeypatch
) -> None:
    status_file = tmp_path / "storage" / "campaign.json"
    calls = []

    def fake_run(command, **kwargs):
        cwd = kwargs["cwd"]
        env = kwargs["env"]
        check = kwargs["check"]
        calls.append((command, cwd, env["ASOC_PYTHON"], check))
        assert env["ASOC_RUN_KIND"] == "final"
        assert env["DTAMI_C_RUN_KIND"] == "final_reliability"
        assert env["ASOC_ITR"] == "5"
        assert env["ASOC_TRAIN_EPOCHS"] == "300"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "parse_args", lambda: _args(status_file))
    monkeypatch.setattr(campaign.subprocess, "run", fake_run)

    assert campaign.main() == 0
    assert [call[0] for call in calls] == [step["command"] for step in campaign.STEPS]
    assert all(call[1] == tmp_path for call in calls)
    assert all(call[2] == "/venv/bin/python" for call in calls)
    assert all(call[3] is False for call in calls)

    status = json.loads(status_file.read_text(encoding="utf-8"))
    assert status["status"] == "completed"
    assert status["active_step"] is None
    assert [step["status"] for step in status["steps"]] == [
        "completed",
        "completed",
        "completed",
    ]


def test_failed_step_stops_later_launchers_and_is_persisted(
    tmp_path, monkeypatch
) -> None:
    status_file = tmp_path / "campaign.json"
    return_codes = iter((0, 17))
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=next(return_codes))

    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "parse_args", lambda: _args(status_file))
    monkeypatch.setattr(campaign.subprocess, "run", fake_run)

    assert campaign.main() == 17
    assert calls == [campaign.STEPS[0]["command"], campaign.STEPS[1]["command"]]

    status = json.loads(status_file.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["active_step"] == "dtami_c"
    assert [step["status"] for step in status["steps"]] == [
        "completed",
        "failed",
        "planned",
    ]
    assert status["steps"][1]["exit_code"] == 17


def test_preview_asserts_exact_counts_without_writing_campaign_state(
    tmp_path, monkeypatch, capsys
) -> None:
    status_file = tmp_path / "campaign.json"
    expected_by_script = {
        "run_final_comparators.sh": 108,
        "run_main.sh": 15,
        "beta_sweep.sh": 20,
    }

    def fake_run(command, **kwargs):
        assert command[-1] == "--dry-run"
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        assert kwargs["env"]["ASOC_RUN_KIND"] == "campaign_preview"
        assert (
            kwargs["env"]["DTAMI_C_RUN_KIND"]
            == "campaign_preview_reliability"
        )
        count = expected_by_script[command[1].rsplit("/", 1)[-1]]
        return SimpleNamespace(
            returncode=0,
            stdout="".join(f"command-{index}\n" for index in range(count)),
            stderr="",
        )

    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        campaign, "parse_args", lambda: _args(status_file, dry_run=True)
    )
    monkeypatch.setattr(campaign.subprocess, "run", fake_run)

    assert campaign.main() == 0
    assert not status_file.exists()
    assert not status_file.with_suffix(".lock").exists()
    assert "108 + 15 + 20 = 143" in capsys.readouterr().out


def test_lock_rejects_a_concurrent_owner(tmp_path) -> None:
    lock_path = tmp_path / "campaign.lock"

    with campaign.campaign_lock(lock_path):
        with pytest.raises(campaign.CampaignAlreadyRunning):
            with campaign.campaign_lock(lock_path):
                pytest.fail("a second owner acquired the campaign lock")


def test_launch_error_is_recorded_as_failure(tmp_path, monkeypatch) -> None:
    status_file = tmp_path / "campaign.json"

    def fail_to_launch(command, **kwargs):
        raise OSError("launcher unavailable")

    monkeypatch.setattr(campaign, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "parse_args", lambda: _args(status_file))
    monkeypatch.setattr(campaign.subprocess, "run", fail_to_launch)

    assert campaign.main() == 1
    status = json.loads(status_file.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["steps"][0]["status"] == "failed"
    assert status["steps"][0]["failure_type"] == "OSError"

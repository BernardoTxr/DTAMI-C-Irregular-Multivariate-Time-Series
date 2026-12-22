from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from asoc import run_beta_recovery_campaign as runner


SOURCE = "a" * 64
MODEL_SHA = "b" * 64


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def plan_gate() -> dict:
    return {
        "verified": True,
        "recovery_id": runner.RECOVERY_ID,
        "path": "asoc/beta_recovery_plan.json",
        "sha256": "c" * 64,
        "scope": {
            "dataset": "USHCN",
            "model": "DTAMI_C",
            "betas": list(runner.EXPECTED_BETAS),
            "seeds": list(runner.EXPECTED_SEEDS),
            "iterations": 5,
            "train_epochs": 300,
        },
        "counts": {
            "retained_main_cells": 123,
            "new_ushcn_beta_cells": 20,
            "effective_publication_cells": 143,
        },
        "continuation_plan": {"verified": True},
        "failed_continuation_status": {
            "path": "storage/asoc_campaign_status.json",
            "sha256": "d" * 64,
        },
        "pre_fix_source": {
            "source_tree_sha256": runner.PRE_FIX_SOURCE_SHA256,
        },
        "required_model_fix": {
            "path": "models/DTAMI_C.py",
            "pre_fix_sha256": "e" * 64,
            "expected_post_fix_sha256": MODEL_SHA,
        },
        "retained_launch_records": [
            {"cohort": "latent-post-fix"},
            {"cohort": "dtami-main"},
        ],
        "superseded_beta_launch": {
            "path": "storage/asoc_launch_records/failed.json",
            "sha256": "f" * 64,
            "cells": 5,
        },
    }


def args_for(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        plan=tmp_path / "asoc" / "beta_recovery_plan.json",
        status_file=tmp_path / "storage" / "asoc_beta_recovery_status.json",
        lock_file=tmp_path / "storage" / "asoc_campaign.lock",
        recovery_record=tmp_path / "storage" / "asoc_beta_recovery_record.json",
        launch_records_dir=tmp_path / "storage" / "asoc_launch_records",
        python="/audit/python",
        dry_run=False,
    )


def source_tree() -> dict:
    return {
        "sha256": SOURCE,
        "file_count": 300,
        "algorithm": "test",
        "scope": "test",
        "excluded": [],
    }


def source_snapshot() -> dict:
    return {
        "path": f"storage/source_snapshots/post_beta_stability_fix_{SOURCE[:12]}.tar.gz",
        "sha256": "2" * 64,
        "source_tree_sha256": SOURCE,
        "file_count": 300,
    }


def write_launch(
    root: Path,
    *,
    beta: float,
    failed_seed: int | None = None,
) -> Path:
    slug = str(beta).replace(".", "p")
    run_kind = runner.REQUIRED_RUN_KINDS[beta]
    cells = []
    for seed in runner.EXPECTED_SEEDS:
        failed = seed == failed_seed
        cells.append(
            {
                "dataset": "USHCN",
                "model": "DTAMI_C",
                "seed": seed,
                "status": "failed" if failed else "completed",
                "exit_code": 1 if failed else 0,
                "verification": {
                    "status": "failed" if failed else "passed",
                },
            }
        )
    record = {
        "schema_version": 2,
        "status": "failed" if failed_seed is not None else "completed",
        "campaign_id": f"campaign-{slug}",
        "run_kind": run_kind,
        "source_tree_sha256": SOURCE,
        "controls": {
            "group": "proposed",
            "models": ["DTAMI_C"],
            "datasets": ["USHCN"],
            "iterations": 5,
            "seeds": list(runner.EXPECTED_SEEDS),
            "train_epochs": 300,
        },
        "config_overrides": {
            "dtami_c_beta": {
                "resolved": beta,
            }
        },
        "cells": cells,
    }
    path = root / f"campaign_final_reliability_beta_{slug}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_declared_scope_and_environment_are_exact() -> None:
    step = runner.declared_step()
    assert step["command"] == ["bash", "scripts/asoc/beta_sweep.sh", "USHCN"]
    assert step["expected_cells"] == 20
    assert step["expected_launch_records"] == 4

    environment = runner.child_environment(python="/audit/python", dry_run=False)
    assert environment["ASOC_PYTHON"] == "/audit/python"
    assert environment["ASOC_ITR"] == "5"
    assert environment["ASOC_TRAIN_EPOCHS"] == "300"
    assert environment["DTAMI_C_RUN_KIND"] == "final_reliability"


def test_preview_requires_exactly_twenty_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout="".join(f"command-{index}\n" for index in range(20)),
            stderr="",
        ),
    )
    args = args_for(tmp_path)
    assert runner.preview(args, runner.declared_step()) == 0
    assert "4 x 5 = 20" in capsys.readouterr().out


def test_preview_rejects_partial_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout="command\n" * 19,
            stderr="",
        ),
    )
    assert runner.preview(args_for(tmp_path), runner.declared_step()) == 1


def test_new_launch_validation_requires_complete_four_by_five_panel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    paths = {
        write_launch(tmp_path / "storage" / "asoc_launch_records", beta=beta)
        for beta in runner.EXPECTED_BETAS
    }

    verified = runner.validate_new_launch_records(paths, source_sha256=SOURCE)

    assert [item["beta"] for item in verified] == list(runner.EXPECTED_BETAS)
    assert all(item["cells"] == 5 for item in verified)
    assert {item["run_kind"] for item in verified} == set(
        runner.REQUIRED_RUN_KINDS.values()
    )


def test_new_launch_validation_rejects_partial_panel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    paths = {
        write_launch(tmp_path / "storage" / "asoc_launch_records", beta=beta)
        for beta in runner.EXPECTED_BETAS[:-1]
    }
    with pytest.raises(ValueError, match="created 3 launch records"):
        runner.validate_new_launch_records(paths, source_sha256=SOURCE)


def test_new_launch_validation_rejects_failed_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    root = tmp_path / "storage" / "asoc_launch_records"
    paths = {
        write_launch(
            root,
            beta=beta,
            failed_seed=2025 if beta == 0.0 else None,
        )
        for beta in runner.EXPECTED_BETAS
    }
    with pytest.raises(ValueError, match="failed validation|failed cell"):
        runner.validate_new_launch_records(paths, source_sha256=SOURCE)


@pytest.mark.parametrize("attempt_status", ["running", "failed", "interrupted", "completed"])
def test_one_attempt_guard_blocks_before_source_or_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempt_status: str,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    args = args_for(tmp_path)
    args.status_file.parent.mkdir(parents=True)
    original = json.dumps(
        {
            "workflow": "beta-recovery-campaign",
            "status": attempt_status,
        },
        sort_keys=True,
    ).encode()
    args.status_file.write_bytes(original)
    monkeypatch.setattr(
        runner,
        "corrected_model_sha256",
        lambda *_args, **_kwargs: pytest.fail("model must not be inspected"),
    )
    monkeypatch.setattr(
        runner,
        "source_tree_fingerprint",
        lambda: pytest.fail("source must not be inspected"),
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("child must not run"),
    )

    result = runner.run_campaign(
        args,
        step=runner.declared_step(),
        plan_gate=plan_gate(),
    )

    assert result == 1
    assert args.status_file.read_bytes() == original
    assert not args.recovery_record.exists()


def test_existing_record_is_immutable_and_blocks_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    args = args_for(tmp_path)
    args.recovery_record.parent.mkdir(parents=True)
    args.recovery_record.write_bytes(b"immutable recovery")
    monkeypatch.setattr(
        runner,
        "corrected_model_sha256",
        lambda *_args, **_kwargs: pytest.fail("model must not be inspected"),
    )

    assert runner.run_campaign(
        args,
        step=runner.declared_step(),
        plan_gate=plan_gate(),
    ) == 1
    assert args.recovery_record.read_bytes() == b"immutable recovery"


def test_success_writes_separate_status_and_immutable_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    args = args_for(tmp_path)
    old_status = tmp_path / "storage" / "asoc_campaign_status.json"
    old_status.parent.mkdir(parents=True)
    old_status.write_bytes(b"failed continuation sentinel")

    launch_root = args.launch_records_dir
    new_paths = {
        write_launch(launch_root, beta=beta)
        for beta in runner.EXPECTED_BETAS
    }
    launch_snapshots = iter((set(), new_paths))
    monkeypatch.setattr(
        runner,
        "launch_record_paths",
        lambda _root: next(launch_snapshots),
    )
    monkeypatch.setattr(
        runner,
        "corrected_model_sha256",
        lambda *_args, **_kwargs: MODEL_SHA,
    )
    monkeypatch.setattr(runner, "source_tree_fingerprint", source_tree)
    monkeypatch.setattr(
        runner,
        "write_recovery_source_manifest",
        lambda _tree: {
            "path": "storage/source_snapshots/post_beta.json",
            "sha256": "1" * 64,
            "source_tree_sha256": SOURCE,
            "file_count": 300,
        },
    )
    monkeypatch.setattr(
        runner,
        "write_recovery_source_archive",
        lambda _tree, _manifest: source_snapshot(),
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0),
    )

    assert runner.run_campaign(
        args,
        step=runner.declared_step(),
        plan_gate=plan_gate(),
    ) == 0

    status = json.loads(args.status_file.read_text(encoding="utf-8"))
    record = json.loads(args.recovery_record.read_text(encoding="utf-8"))
    assert status["workflow"] == "beta-recovery-campaign"
    assert status["status"] == "completed"
    assert status["corrected_model_sha256"] == MODEL_SHA
    assert status["recovery_source_snapshot"] == source_snapshot()
    assert status["steps"][0]["expected_cells"] == 20
    assert len(status["steps"][0]["launch_records"]) == 4
    assert record["status"] == "completed"
    assert record["corrected_model_sha256"] == MODEL_SHA
    assert (
        record["source_transition"]["post_recovery_source_snapshot"]
        == source_snapshot()
    )
    assert record["retained_main_cells"] == 123
    assert record["new_reliability_cells"] == 20
    assert len(record["superseded_reliability_launch_records"]) == 1
    assert len(record["reliability_launch_records"]) == 4
    assert record["integrity"]["payload_sha256"] == runner.canonical_payload_sha256(
        record
    )
    assert old_status.read_bytes() == b"failed continuation sentinel"


def test_failed_child_consumes_attempt_without_writing_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    args = args_for(tmp_path)
    failed_launch = write_launch(
        args.launch_records_dir,
        beta=0.0,
        failed_seed=2025,
    )
    launch_snapshots = iter((set(), {failed_launch}))
    monkeypatch.setattr(
        runner,
        "launch_record_paths",
        lambda _root: next(launch_snapshots),
    )
    monkeypatch.setattr(
        runner,
        "corrected_model_sha256",
        lambda *_args, **_kwargs: MODEL_SHA,
    )
    monkeypatch.setattr(runner, "source_tree_fingerprint", source_tree)
    monkeypatch.setattr(
        runner,
        "write_recovery_source_manifest",
        lambda _tree: {
            "path": "storage/source_snapshots/post_beta.json",
            "sha256": "1" * 64,
            "source_tree_sha256": SOURCE,
            "file_count": 300,
        },
    )
    monkeypatch.setattr(
        runner,
        "write_recovery_source_archive",
        lambda _tree, _manifest: source_snapshot(),
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1),
    )

    assert runner.run_campaign(
        args,
        step=runner.declared_step(),
        plan_gate=plan_gate(),
    ) == 1

    status = json.loads(args.status_file.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["steps"][0]["status"] == "failed"
    assert status["steps"][0]["launch_records"] == []
    assert len(status["steps"][0]["observed_launch_records"]) == 1
    assert not args.recovery_record.exists()

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("consumed attempt must not rerun"),
    )
    assert runner.run_campaign(
        args,
        step=runner.declared_step(),
        plan_gate=plan_gate(),
    ) == 1


def write_source_manifest(
    root: Path,
    contents: dict[str, bytes],
) -> tuple[dict, dict]:
    files = []
    source_digest = hashlib.sha256()
    for name, content in sorted(contents.items()):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        content_digest = hashlib.sha256(content)
        source_digest.update(name.encode("utf-8"))
        source_digest.update(b"\0")
        source_digest.update(content_digest.digest())
        source_digest.update(b"\n")
        files.append(
            {
                "path": name,
                "sha256": content_digest.hexdigest(),
                "bytes": len(content),
            }
        )
    tree = {
        "sha256": source_digest.hexdigest(),
        "file_count": len(files),
        "algorithm": "test",
        "scope": "test",
        "excluded": [],
    }
    manifest = {
        "schema_version": 1,
        "source_tree_sha256": tree["sha256"],
        "file_count": tree["file_count"],
        "files": files,
    }
    path = root / "storage" / "source_snapshots" / "post_beta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    reference = {
        "path": path.relative_to(root).as_posix(),
        "sha256": runner.sha256_file(path),
        "source_tree_sha256": tree["sha256"],
        "file_count": tree["file_count"],
    }
    return tree, reference


def test_source_archive_is_exact_reproducible_and_immutable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    contents = {
        "models/DTAMI_C.py": b"reviewed model\n",
        "asoc/beta_recovery_plan.json": b"{}\n",
    }
    tree, manifest = write_source_manifest(tmp_path, contents)

    first = runner.write_recovery_source_archive(tree, manifest)
    target = tmp_path / first["path"]
    assert first["source_tree_sha256"] == tree["sha256"]
    assert first["file_count"] == len(contents)
    assert first["sha256"] == runner.sha256_file(target)
    assert runner.source_snapshot_fingerprint(target)["sha256"] == tree["sha256"]
    with tarfile.open(target, mode="r:gz") as archive:
        assert archive.getnames() == sorted(contents)
        for name, content in contents.items():
            stream = archive.extractfile(name)
            assert stream is not None
            assert stream.read() == content

    assert runner.write_recovery_source_archive(tree, manifest) == first

    target.write_bytes(b"differing existing archive")
    with pytest.raises(FileExistsError, match="refusing to overwrite differing"):
        runner.write_recovery_source_archive(tree, manifest)


def test_source_archive_rejects_symlinked_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    tree, manifest = write_source_manifest(
        tmp_path,
        {"models/DTAMI_C.py": b"reviewed model\n"},
    )
    source = tmp_path / "models" / "DTAMI_C.py"
    real_source = tmp_path / "models" / "real.py"
    source.rename(real_source)
    source.symlink_to(real_source.name)

    with pytest.raises(ValueError, match="symbolic link"):
        runner.write_recovery_source_archive(tree, manifest)


def test_source_archive_rejects_fingerprint_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    tree, manifest = write_source_manifest(
        tmp_path,
        {"models/DTAMI_C.py": b"reviewed model\n"},
    )
    monkeypatch.setattr(
        runner,
        "source_snapshot_fingerprint",
        lambda _path: {"sha256": "0" * 64, "file_count": 1},
    )

    with pytest.raises(ValueError, match="does not reproduce"):
        runner.write_recovery_source_archive(tree, manifest)

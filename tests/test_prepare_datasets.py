from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from asoc import prepare_datasets as prepare


def _write_config(repo_root: Path, roots: dict[str, str] | None = None) -> Path:
    config_path = repo_root / "asoc/real_data_campaign.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    roots = roots or {
        name: spec.root.as_posix()
        for name, spec in prepare.DATASET_SPECS.items()
    }
    config_path.write_text(
        json.dumps(
            {
                "datasets": {
                    name: {"dataset_root_path": root}
                    for name, root in roots.items()
                }
            }
        ),
        encoding="utf-8",
    )
    return config_path


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_direct_entrypoint_bootstraps_repository_imports(tmp_path: Path) -> None:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    command = (
        "import runpy, sys; "
        "runpy.run_path(sys.argv[1]); "
        "from data.dependencies.tsdm.datasets import Physionet2012; "
        "assert Physionet2012.__name__ == 'Physionet2012'"
    )
    result = subprocess.run(
        [sys.executable, "-c", command, str(prepare.__file__)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def _tiny_p12_spec() -> prepare.DatasetSpec:
    return replace(
        prepare.DATASET_SPECS["P12"],
        sources=("https://example.invalid/source.bin",),
        raw_files=(
            prepare.ExpectedFile(
                "raw/source.bin",
                prepare.Checksum("sha256", _sha256(b"existing raw")),
            ),
        ),
        processed_files=(
            prepare.ExpectedFile(
                "processed/data.bin",
                prepare.Checksum("sha256", _sha256(b"new processed")),
            ),
        ),
    )


def test_dry_run_is_network_free_and_does_not_create_dataset_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(tmp_path)

    def forbidden(_: Path) -> None:
        raise AssertionError("a dry-run invoked a preparer")

    monkeypatch.setitem(prepare.PREPARERS, "P12", forbidden)
    result = prepare.main(
        [
            "--config",
            "asoc/real_data_campaign.json",
            "--datasets",
            "P12",
            "--dry-run",
        ],
        repo_root=tmp_path,
    )

    output = capsys.readouterr().out
    assert result == 0
    assert not (tmp_path / "storage").exists()
    assert "archive.physionet.org/challenge/2012/set-a.tar.gz" in output
    assert "terms caveat:" in output
    assert "dataset_manifest.py --write --datasets P12" in output
    assert "dataset_manifest.py --check --datasets P12" in output


def test_execute_requires_terms_acknowledgement_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path)
    called = False

    def forbidden(_: Path) -> None:
        nonlocal called
        called = True

    monkeypatch.setitem(prepare.PREPARERS, "P12", forbidden)
    result = prepare.main(
        [
            "--config",
            "asoc/real_data_campaign.json",
            "--datasets",
            "P12",
            "--execute",
        ],
        repo_root=tmp_path,
    )

    assert result == 2
    assert called is False
    assert not (tmp_path / "storage").exists()


def test_partial_preparation_preserves_existing_bytes_and_publishes_only_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _tiny_p12_spec()
    monkeypatch.setitem(prepare.DATASET_SPECS, "P12", spec)
    _write_config(tmp_path)
    target = tmp_path / spec.root
    raw = target / "raw/source.bin"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"existing raw")
    before = raw.stat()

    def fake_preparer(staging: Path) -> None:
        assert (staging / "raw/source.bin").read_bytes() == b"existing raw"
        output = staging / "processed/data.bin"
        output.parent.mkdir(parents=True)
        output.write_bytes(b"new processed")

    monkeypatch.setitem(prepare.PREPARERS, "P12", fake_preparer)
    result = prepare.main(
        [
            "--config",
            "asoc/real_data_campaign.json",
            "--datasets",
            "P12",
            "--execute",
            "--acknowledge-source-terms",
        ],
        repo_root=tmp_path,
    )

    after = raw.stat()
    assert result == 0
    assert raw.read_bytes() == b"existing raw"
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert (target / "processed/data.bin").read_bytes() == b"new processed"
    assert not list(target.parent.glob(".prepare-P12-*"))


@pytest.mark.parametrize(
    ("existing_relative", "payload", "error_text"),
    [
        ("raw/source.bin", b"wrong", "checksum mismatch"),
        ("raw/unexpected.bin", b"unexpected", "unexpected file"),
    ],
)
def test_invalid_existing_files_are_never_replaced_or_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    existing_relative: str,
    payload: bytes,
    error_text: str,
) -> None:
    spec = _tiny_p12_spec()
    monkeypatch.setitem(prepare.DATASET_SPECS, "P12", spec)
    _write_config(tmp_path)
    existing = tmp_path / spec.root / existing_relative
    existing.parent.mkdir(parents=True)
    existing.write_bytes(payload)

    def forbidden(_: Path) -> None:
        raise AssertionError("invalid target reached its preparer")

    monkeypatch.setitem(prepare.PREPARERS, "P12", forbidden)
    result = prepare.main(
        [
            "--config",
            "asoc/real_data_campaign.json",
            "--datasets",
            "P12",
            "--execute",
            "--acknowledge-source-terms",
        ],
        repo_root=tmp_path,
    )

    assert result == 2
    assert existing.read_bytes() == payload
    assert error_text in capsys.readouterr().err


def test_nonportable_processed_reference_is_reported_but_manifest_is_authoritative(
    tmp_path: Path,
) -> None:
    spec = replace(
        _tiny_p12_spec(),
        raw_files=(),
        processed_files=(
            prepare.ExpectedFile(
                "processed/frame.parquet",
                prepare.Checksum(
                    "sha256",
                    "0" * 64,
                    "reference only",
                    enforce=False,
                ),
            ),
        ),
    )
    frame = tmp_path / "processed/frame.parquet"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"environment-specific parquet bytes")

    snapshots, missing = prepare.inspect_tree(
        tmp_path, spec, require_complete=True
    )

    assert missing == ()
    assert set(snapshots) == {"processed/frame.parquet"}


def test_unknown_dataset_and_nonfrozen_root_are_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(tmp_path)
    unknown = prepare.main(
        [
            "--config",
            "asoc/real_data_campaign.json",
            "--datasets",
            "NotADataset",
            "--dry-run",
        ],
        repo_root=tmp_path,
    )
    assert unknown == 2
    assert "unknown datasets" in capsys.readouterr().err

    _write_config(
        tmp_path,
        {
            "P12": "../outside",
            "HumanActivity": "storage/datasets/HumanActivity",
            "USHCN": "storage/datasets/USHCN",
        },
    )
    escaped = prepare.main(
        [
            "--config",
            "asoc/real_data_campaign.json",
            "--datasets",
            "P12",
            "--dry-run",
        ],
        repo_root=tmp_path,
    )
    assert escaped == 2
    assert "frozen root" in capsys.readouterr().err
    assert not (tmp_path.parent / "outside").exists()


def test_source_metadata_matches_the_bundled_loaders() -> None:
    from data.dependencies.HumanActivity.HumanActivity import HumanActivity
    from data.dependencies.tsdm.datasets import (
        Physionet2012,
        USHCN_DeBrouwer2019,
    )

    p12 = prepare.DATASET_SPECS["P12"]
    p12_hashes = {
        Path(item.path).name: item.checksum.digest
        for item in p12.raw_files
        if item.checksum is not None
    }
    assert tuple(
        Physionet2012.BASE_URL + filename
        for filename in Physionet2012.rawdata_files.values()
    ) == p12.sources
    assert Physionet2012.RAWDATA_SHA256 == p12_hashes

    activity = prepare.DATASET_SPECS["HumanActivity"]
    assert tuple(HumanActivity.urls) == activity.sources
    assert activity.raw_files[0].checksum is not None
    assert HumanActivity.checksums == [activity.raw_files[0].checksum.digest]

    ushcn = prepare.DATASET_SPECS["USHCN"]
    assert (
        USHCN_DeBrouwer2019.BASE_URL + USHCN_DeBrouwer2019.rawdata_files
    ) == ushcn.sources[0]
    assert ushcn.raw_files[0].checksum is not None
    assert USHCN_DeBrouwer2019.RAWDATA_SHA256 == (
        ushcn.raw_files[0].checksum.digest
    )
    assert ushcn.processed_files[0].checksum is not None
    assert USHCN_DeBrouwer2019.DATASET_SHA256 == (
        ushcn.processed_files[0].checksum.digest
    )


def test_p12_preparer_uses_an_inert_instance_and_staging_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from data.dependencies.tsdm.datasets import Physionet2012

    calls: list[str] = []

    def fake_download(self, *, force: bool, validate: bool) -> None:
        assert self.unravel_triplets is False
        assert force is False
        assert validate is False
        assert self.RAWDATA_DIR == tmp_path / "raw"
        assert self.RAWDATA_DIR.is_dir()
        calls.append("download")

    def fake_clean(self, *, force: bool, validate: bool) -> None:
        assert force is False
        assert validate is False
        assert self.DATASET_DIR == tmp_path / "processed"
        assert self.DATASET_DIR.is_dir()
        calls.append("clean")

    monkeypatch.setattr(Physionet2012, "download", fake_download)
    monkeypatch.setattr(Physionet2012, "clean", fake_clean)
    prepare._prepare_p12(tmp_path)

    assert calls == ["download", "clean"]

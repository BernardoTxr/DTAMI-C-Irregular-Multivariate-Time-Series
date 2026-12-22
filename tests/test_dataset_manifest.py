from __future__ import annotations

import json
from pathlib import Path

import pytest

from asoc.dataset_manifest import (
    build_dataset_manifest,
    canonical_json_bytes,
    split_manifest,
    validate_dataset_manifest,
    write_dataset_manifest,
)


def campaign_config(
    *,
    dataset: str,
    root: str,
    loader: str,
    counts: dict[str, int],
    preprocessing_sources: list[str] | None = None,
) -> dict:
    return {
        "datasets": {
            dataset: {
                "dataset_root_path": root,
                "context_length": 36 if dataset == "P12" else 3000,
                "prediction_length": 3 if dataset == "P12" else 300,
                "provenance": {
                    "loader_module": loader,
                    "preprocessing_source_files": (
                        preprocessing_sources
                        if preprocessing_sources is not None
                        else [loader]
                    ),
                    "split_strategy": "frozen test strategy",
                    "split_identity": "frozen test identity",
                    "processed_records_file": "data.pt",
                    "expected_split_counts": counts,
                },
            }
        }
    }


def prepare_tree(repo_root: Path, dataset: str) -> tuple[Path, Path]:
    loader = repo_root / "data" / "data_provider" / "datasets" / f"{dataset}.py"
    loader.parent.mkdir(parents=True)
    loader.write_text("class Data:\n    pass\n", encoding="utf-8")
    dataset_root = repo_root / "storage" / "datasets" / dataset
    (dataset_root / "raw").mkdir(parents=True)
    (dataset_root / "processed").mkdir()
    (dataset_root / "raw" / "source.bin").write_bytes(b"raw bytes")
    return loader, dataset_root


def test_manifest_is_canonical_path_free_and_rejects_stale_data(
    tmp_path: Path,
) -> None:
    loader, dataset_root = prepare_tree(tmp_path, "P12")
    (dataset_root / "processed" / "task.bin").write_bytes(b"processed bytes")
    config = campaign_config(
        dataset="P12",
        root="storage/datasets/P12",
        loader=loader.relative_to(tmp_path).as_posix(),
        counts={"train": 9703, "validation": 1079, "test": 1199},
    )

    manifest = build_dataset_manifest(config, "P12", repo_root=tmp_path)
    manifest_path = tmp_path / "storage" / "asoc_dataset_manifests" / "P12.json"
    digest = write_dataset_manifest(manifest_path, manifest)
    evidence = validate_dataset_manifest(
        manifest_path, config, "P12", repo_root=tmp_path
    )

    assert manifest_path.read_bytes() == canonical_json_bytes(manifest)
    assert str(tmp_path).encode() not in manifest_path.read_bytes()
    assert evidence["dataset_manifest_sha256"] == digest
    assert evidence["dataset_raw_tree_sha256"] == manifest["raw"]["tree_sha256"]
    assert manifest["splits"]["train"]["count"] == 9703

    (dataset_root / "raw" / "source.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale.*raw"):
        validate_dataset_manifest(
            manifest_path, config, "P12", repo_root=tmp_path
        )


def test_manifest_binds_preprocessing_source_closure(
    tmp_path: Path,
) -> None:
    loader, dataset_root = prepare_tree(tmp_path, "P12")
    (dataset_root / "processed" / "task.bin").write_bytes(b"processed")
    dependency = tmp_path / "data" / "shared_collator.py"
    dependency.write_text("VERSION = 1\n", encoding="utf-8")
    config = campaign_config(
        dataset="P12",
        root="storage/datasets/P12",
        loader=loader.relative_to(tmp_path).as_posix(),
        preprocessing_sources=[
            loader.relative_to(tmp_path).as_posix(),
            dependency.relative_to(tmp_path).as_posix(),
        ],
        counts={"train": 9703, "validation": 1079, "test": 1199},
    )

    manifest = build_dataset_manifest(config, "P12", repo_root=tmp_path)
    assert manifest["schema_version"] == 2
    assert [item["path"] for item in manifest["preprocessing_sources"]["files"]] == [
        "data/data_provider/datasets/P12.py",
        "data/shared_collator.py",
    ]
    manifest_path = tmp_path / "storage" / "asoc_dataset_manifests" / "P12.json"
    write_dataset_manifest(manifest_path, manifest)

    dependency.write_text("VERSION = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale.*preprocessing_sources"):
        validate_dataset_manifest(
            manifest_path, config, "P12", repo_root=tmp_path
        )


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ([], "non-empty list"),
        (["LOADER", "LOADER"], "duplicates"),
        (["data/shared.py"], "include loader_module"),
        (["LOADER", "../outside.py"], "repository-relative"),
        (["LOADER", "data/missing.py"], "missing or not a regular file"),
    ],
)
def test_preprocessing_source_closure_fails_closed(
    tmp_path: Path,
    sources: list[str],
    message: str,
) -> None:
    loader, dataset_root = prepare_tree(tmp_path, "P12")
    (dataset_root / "processed" / "task.bin").write_bytes(b"processed")
    shared = tmp_path / "data" / "shared.py"
    shared.write_text("SOURCE = True\n", encoding="utf-8")
    loader_relative = loader.relative_to(tmp_path).as_posix()
    resolved_sources = [
        loader_relative if item == "LOADER" else item for item in sources
    ]
    config = campaign_config(
        dataset="P12",
        root="storage/datasets/P12",
        loader=loader_relative,
        preprocessing_sources=resolved_sources,
        counts={"train": 9703, "validation": 1079, "test": 1199},
    )

    with pytest.raises(ValueError, match=message):
        build_dataset_manifest(config, "P12", repo_root=tmp_path)


def test_manifest_rejects_symlinked_preprocessing_source(
    tmp_path: Path,
) -> None:
    loader, dataset_root = prepare_tree(tmp_path, "P12")
    (dataset_root / "processed" / "task.bin").write_bytes(b"processed")
    source = tmp_path / "data" / "source.py"
    source.write_text("SOURCE = True\n", encoding="utf-8")
    link = tmp_path / "data" / "link.py"
    link.symlink_to(source)
    loader_relative = loader.relative_to(tmp_path).as_posix()
    config = campaign_config(
        dataset="P12",
        root="storage/datasets/P12",
        loader=loader_relative,
        preprocessing_sources=[
            loader_relative,
            link.relative_to(tmp_path).as_posix(),
        ],
        counts={"train": 9703, "validation": 1079, "test": 1199},
    )

    with pytest.raises(ValueError, match="missing or not a regular file"):
        build_dataset_manifest(config, "P12", repo_root=tmp_path)


def test_manifest_rejects_symlinked_dataset_entries(tmp_path: Path) -> None:
    loader, dataset_root = prepare_tree(tmp_path, "P12")
    (dataset_root / "processed" / "task.bin").write_bytes(b"processed")
    (dataset_root / "raw" / "link.bin").symlink_to(
        dataset_root / "raw" / "source.bin"
    )
    config = campaign_config(
        dataset="P12",
        root="storage/datasets/P12",
        loader=loader.relative_to(tmp_path).as_posix(),
        counts={"train": 9703, "validation": 1079, "test": 1199},
    )

    with pytest.raises(ValueError, match="symbolic link"):
        build_dataset_manifest(config, "P12", repo_root=tmp_path)


def test_human_activity_hashes_exact_post_chunk_split_identities(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    loader, dataset_root = prepare_tree(tmp_path, "HumanActivity")
    timestamps = torch.tensor([0.0, 10_000.0])
    values = torch.zeros((2, 12))
    mask = torch.ones((2, 12))
    records = [
        (f"record-{index}", timestamps, values, mask) for index in range(10)
    ]
    torch.save(records, dataset_root / "processed" / "data.pt")
    config = campaign_config(
        dataset="HumanActivity",
        root="storage/datasets/HumanActivity",
        loader=loader.relative_to(tmp_path).as_posix(),
        counts={"train": 16, "validation": 2, "test": 2},
    )

    first = split_manifest("HumanActivity", dataset_root, config["datasets"]["HumanActivity"])
    second = split_manifest("HumanActivity", dataset_root, config["datasets"]["HumanActivity"])

    assert first == second
    assert first["splits"] == {
        name: {
            "count": count,
            "identities_sha256": first["splits"][name]["identities_sha256"],
        }
        for name, count in (("train", 16), ("validation", 2), ("test", 2))
    }
    assert len(first["split_sha256"]) == 64


def test_ushcn_split_counts_follow_the_retained_loader() -> None:
    config = campaign_config(
        dataset="USHCN",
        root="storage/datasets/USHCN",
        loader="data/data_provider/datasets/USHCN.py",
        counts={"train": 901, "validation": 101, "test": 112},
    )

    manifest = split_manifest(
        "USHCN", Path("storage/datasets/USHCN"), config["datasets"]["USHCN"]
    )
    observed = {
        name: item["count"] for name, item in manifest["splits"].items()
    }

    assert observed == {"train": 901, "validation": 101, "test": 112}
    assert sum(observed.values()) == 1114
    assert len(manifest["split_sha256"]) == 64


def test_noncanonical_manifest_is_rejected(tmp_path: Path) -> None:
    loader, dataset_root = prepare_tree(tmp_path, "P12")
    (dataset_root / "processed" / "task.bin").write_bytes(b"processed")
    config = campaign_config(
        dataset="P12",
        root="storage/datasets/P12",
        loader=loader.relative_to(tmp_path).as_posix(),
        counts={"train": 9703, "validation": 1079, "test": 1199},
    )
    manifest = build_dataset_manifest(config, "P12", repo_root=tmp_path)
    manifest_path = tmp_path / "storage" / "asoc_dataset_manifests" / "P12.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not canonical"):
        validate_dataset_manifest(
            manifest_path, config, "P12", repo_root=tmp_path
        )

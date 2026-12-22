from __future__ import annotations

from pathlib import Path

import pytest

from data.data_provider.tsdm_storage import configure_tsdm_storage


class FirstDataset:
    pass


class SecondDataset:
    pass


def test_relative_dataset_roots_are_resolved_and_isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    first_root = configure_tsdm_storage(
        FirstDataset, Path("storage/datasets/P12")
    )
    second_root = configure_tsdm_storage(
        SecondDataset, Path("storage/datasets/USHCN")
    )

    assert first_root == tmp_path / "storage/datasets/P12"
    assert FirstDataset.RAWDATA_DIR == first_root / "raw"
    assert FirstDataset.DATASET_DIR == first_root / "processed"
    assert second_root == tmp_path / "storage/datasets/USHCN"
    assert SecondDataset.RAWDATA_DIR == second_root / "raw"
    assert SecondDataset.DATASET_DIR == second_root / "processed"
    assert FirstDataset.RAWDATA_DIR != SecondDataset.RAWDATA_DIR


@pytest.mark.parametrize("invalid_root", [None, "", "   "])
def test_empty_dataset_root_is_rejected(invalid_root):
    with pytest.raises(ValueError, match="non-empty path"):
        configure_tsdm_storage(FirstDataset, invalid_root)

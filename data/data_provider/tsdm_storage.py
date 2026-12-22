"""Route bundled TSDM datasets through PyOmniTS dataset-root settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def configure_tsdm_storage(
    dataset_class: type[Any], dataset_root_path: str | Path
) -> Path:
    """Make ``dataset_root_path`` authoritative for one TSDM dataset class.

    The bundled TSDM defaults are class attributes rooted at ``~/.tsdm``.
    PyOmniTS exposes a per-run ``dataset_root_path`` instead, so configure the
    concrete dataset class before a task instantiates it. Raw downloads and
    processed frames are kept separately below the declared root.
    """
    if dataset_root_path is None or not str(dataset_root_path).strip():
        raise ValueError("dataset_root_path must be a non-empty path")

    root = Path(dataset_root_path).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    root = root.resolve()

    dataset_class.RAWDATA_DIR = root / "raw"
    dataset_class.DATASET_DIR = root / "processed"
    return root

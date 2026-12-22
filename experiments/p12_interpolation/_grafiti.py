"""Load the verified PyOmniTS GraFITi adapter and layers without redistributing them."""

from functools import cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch


UPSTREAM_REVISION = "47d8a2ff774ee12ccae451b3f11c5e778dca3902"
SOURCES = {
    "layers/GraFITi/GraFITi_layers.py": "28639149b9b9bcde8b647953640b6803640a12cd7422b6cd51c23cc1de93b894",
    "models/GraFITi.py": "7b246cde0298234f6fc3de052b075f55ad2b9749ccb126b20a06003cab1f2176",
}


def _load_source(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def grafiti_class():
    default_root = Path(__file__).resolve().parents[3] / "PyOmniTS"
    upstream = Path(os.environ.get("PYOMNITS_ROOT", default_root))
    with TemporaryDirectory(prefix="p12-grafiti-") as directory:
        root = Path(directory)
        for relative, expected in SOURCES.items():
            try:
                content = subprocess.check_output(
                    ["git", "-C", str(upstream), "show", f"{UPSTREAM_REVISION}:{relative}"],
                    stderr=subprocess.PIPE,
                )
            except subprocess.CalledProcessError as error:
                raise RuntimeError(
                    f"Set PYOMNITS_ROOT to a PyOmniTS clone containing {UPSTREAM_REVISION}."
                ) from error
            if hashlib.sha256(content).hexdigest() != expected:
                raise RuntimeError(f"Unexpected PyOmniTS source for {relative}")
            dest = root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)

        # The model imports this package by its original absolute name. Bind it
        # only while loading, so other experiments retain their normal imports.
        package = ModuleType("layers.GraFITi")
        package.GraFITi_layers = _load_source(
            "layers.GraFITi.GraFITi_layers", root / "layers/GraFITi/GraFITi_layers.py"
        )
        with patch.dict(sys.modules, {"layers.GraFITi": package}):
            adapter = _load_source("p12_pyomnits_grafiti", root / "models/GraFITi.py")
    return adapter.Model

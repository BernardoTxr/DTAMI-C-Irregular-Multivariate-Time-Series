from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "ASOC_MANIFEST.json"
SHA256_RE = re.compile(r"[0-9a-f]{40}\Z")
ALLOWED_LICENSES = {"BSD-3-Clause"}
LICENSE_SCAN_EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "log",
    "logs",
    "storage",
    "tests",
    "wandb",
}


def load_components() -> list[dict[str, object]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    licensing = manifest["licensing"]
    assert licensing["project_code"] == "MIT"
    assert (REPO_ROOT / licensing["root_license"]).is_file()
    assert (REPO_ROOT / licensing["third_party_attributions"]).is_file()
    components = licensing["third_party_components"]
    assert isinstance(components, list) and components
    return components


def covered(path: Path, license_id: str, components: list[dict[str, object]]) -> bool:
    relative = path.relative_to(REPO_ROOT).as_posix()
    return any(
        component["license"] == license_id
        and any(fnmatch.fnmatchcase(relative, pattern) for pattern in component["paths"])
        for component in components
    )


def is_audited_python_source(path: Path) -> bool:
    relative = path.relative_to(REPO_ROOT)
    return not any(part in LICENSE_SCAN_EXCLUDED_PARTS for part in relative.parts)


def test_component_inventory_is_complete_and_portable() -> None:
    components = load_components()
    names: set[str] = set()
    for component in components:
        assert set(component) >= {
            "name",
            "paths",
            "source_repository",
            "source_revision",
            "license",
            "license_file",
            "modifications",
        }
        name = component["name"]
        assert isinstance(name, str) and name and name not in names
        names.add(name)
        assert component["license"] in ALLOWED_LICENSES
        assert isinstance(component["source_repository"], str)
        assert component["source_repository"].startswith("https://")
        revision = component["source_revision"]
        assert revision == "not-recorded-by-upstream-snapshot" or (
            isinstance(revision, str) and SHA256_RE.fullmatch(revision)
        )
        license_path = Path(component["license_file"])
        assert not license_path.is_absolute() and ".." not in license_path.parts
        resolved_license = REPO_ROOT / license_path
        assert resolved_license.is_file() and not resolved_license.is_symlink()
        assert resolved_license.stat().st_size > 0
        if "additional_notices" in component:
            notice_path = Path(component["additional_notices"])
            assert not notice_path.is_absolute() and ".." not in notice_path.parts
            assert (REPO_ROOT / notice_path).is_file()
        patterns = component["paths"]
        assert isinstance(patterns, list) and patterns
        for pattern in patterns:
            assert isinstance(pattern, str) and pattern
            assert not Path(pattern).is_absolute() and ".." not in Path(pattern).parts
            matches = [
                path
                for path in REPO_ROOT.rglob("*")
                if path.is_file()
                and fnmatch.fnmatchcase(path.relative_to(REPO_ROOT).as_posix(), pattern)
            ]
            assert matches, f"component path matches no files: {pattern}"


def test_explicit_non_mit_markers_are_covered() -> None:
    components = load_components()
    for path in REPO_ROOT.rglob("*.py"):
        if not is_audited_python_source(path):
            continue
        if path.is_symlink():
            raise AssertionError(f"source file must not be a symlink: {path}")
        text = path.read_text(encoding="utf-8", errors="strict")
        if "SPDX-License-Identifier: Apache-2" in text or (
            "Licensed under the Apache License" in text
        ):
            assert covered(path, "Apache-2.0", components), path
        if "GNU Affero General Public License" in text:
            assert covered(path, "AGPL-3.0-or-later", components), path
        if "License: BSD-3-Clause" in text:
            assert covered(path, "BSD-3-Clause", components), path


def test_license_scan_excludes_runtime_trees_but_keeps_project_sources() -> None:
    assert not is_audited_python_source(
        REPO_ROOT / ".venv/lib/python3.12/site-packages/example.py"
    )
    assert not is_audited_python_source(REPO_ROOT / "storage/generated.py")
    assert not is_audited_python_source(REPO_ROOT / "tests/test_example.py")
    assert is_audited_python_source(REPO_ROOT / "models/DTAMI_C.py")


def test_manifest_matches_the_pruned_experimental_closure() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    scope = manifest["snapshot_scope"]
    models = sorted(
        path.stem
        for path in (REPO_ROOT / "models").glob("*.py")
        if path.name != "__init__.py"
    )
    layers = sorted(
        path.name for path in (REPO_ROOT / "layers").iterdir() if path.is_dir()
    )
    datasets = sorted(
        path.stem
        for path in (REPO_ROOT / "data/data_provider/datasets").glob("*.py")
        if path.name != "__init__.py"
    )
    assert models == sorted(scope["retained_models"])
    assert layers == sorted(scope["retained_layer_families"])
    assert datasets == sorted(scope["retained_datasets"])

    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert not re.search(r"(?m)^license\s*:", citation)


def test_notice_names_every_inventory_component_and_revision() -> None:
    components = load_components()
    notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    for component in components:
        assert component["name"] in notice
        assert component["source_repository"] in notice
        assert component["source_revision"] in notice

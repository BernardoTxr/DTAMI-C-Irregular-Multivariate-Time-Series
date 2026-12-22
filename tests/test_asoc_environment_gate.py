from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

import asoc.environment_gate as environment_gate
from asoc.environment_gate import (
    EnvironmentGateError,
    final_environment_signature,
    parse_requirements_lock,
    probe_target_cuda,
    require_uniform_final_environments,
    validate_final_environment,
)


def valid_metadata(repo_root: Path) -> dict[str, object]:
    lock_payload = b"# synthetic lock\nAlpha_Pkg==1.2\ntorch==2.9.1\n"
    (repo_root / "requirements.lock").write_bytes(lock_payload)
    lock_hash = hashlib.sha256(lock_payload).hexdigest()
    return {
        "dependency_lock_sha256": lock_hash,
        "hardware": {
            "machine": "x86_64",
            "execution_device_type": "cuda",
            "accelerator": "Test GPU",
            "accelerator_count": 1,
            "accelerator_total_memory_bytes": 24 * 1024**3,
            "accelerator_compute_capability": "8.9",
        },
        "software": {
            "python": "3.12.12",
            "pytorch": "2.9.1+cu128",
            "cuda": "12.8",
            "cudnn": 91002,
            "nvidia_driver": "580.65.06",
            "dependency_lock_sha256": lock_hash,
            "installed_packages": {
                "alpha-pkg": "1.2",
                "extra-package": "7.0",
                "torch": "2.9.1+cu128",
            },
            "torch_deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        },
    }


def valid_probe() -> dict[str, object]:
    return {
        "schema_version": 1,
        "cuda_available": True,
        "device_count": 1,
        "devices": [{
            "index": 0,
            "name": "Test GPU",
            "total_memory_bytes": 24 * 1024**3,
            "compute_capability": "8.9",
        }],
        "pytorch": "2.9.1+cu128",
        "cuda_runtime": "12.8",
        "cudnn": 91002,
        "nvidia_driver": "580.65.06",
    }


def test_valid_environment_torch_suffix_and_canonical_signature(tmp_path: Path) -> None:
    metadata = valid_metadata(tmp_path)
    validated = validate_final_environment(metadata, repo_root=tmp_path)
    assert validated["software"]["pytorch"] == "2.9.1+cu128"
    signature = final_environment_signature(metadata, repo_root=tmp_path)
    assert len(signature) == 64

    reordered = copy.deepcopy(metadata)
    reordered["hardware"] = dict(reversed(list(reordered["hardware"].items())))
    reordered["software"] = dict(reversed(list(reordered["software"].items())))
    assert final_environment_signature(reordered, repo_root=tmp_path) == signature
    assert require_uniform_final_environments(
        [metadata, reordered], repo_root=tmp_path
    ) == signature


def test_non_torch_lock_versions_remain_exact(tmp_path: Path) -> None:
    metadata = valid_metadata(tmp_path)
    metadata["software"]["installed_packages"]["alpha-pkg"] = "1.2+local"
    with pytest.raises(EnvironmentGateError, match="requirements.lock pins"):
        validate_final_environment(metadata, repo_root=tmp_path)


def test_lock_hash_and_all_pins_must_match(tmp_path: Path) -> None:
    metadata = valid_metadata(tmp_path)
    metadata["software"]["installed_packages"].pop("alpha-pkg")
    with pytest.raises(EnvironmentGateError, match="alpha-pkg==1.2"):
        validate_final_environment(metadata, repo_root=tmp_path)

    metadata = valid_metadata(tmp_path)
    metadata["dependency_lock_sha256"] = "0" * 64
    with pytest.raises(EnvironmentGateError, match="do not match"):
        validate_final_environment(metadata, repo_root=tmp_path)
    metadata["software"]["dependency_lock_sha256"] = "0" * 64
    with pytest.raises(EnvironmentGateError, match="current requirements.lock"):
        validate_final_environment(metadata, repo_root=tmp_path)


def test_lock_parser_accepts_comments_and_hash_continuations() -> None:
    lock = (
        "# generated\n"
        "Foo_Bar==1.0 \\\n"
        f"    --hash=sha256:{'a' * 64}\n"
        "zeta==2\n"
    )
    assert parse_requirements_lock(lock) == {"foo-bar": "1.0", "zeta": "2"}


@pytest.mark.parametrize("lock", [
    "foo>=1\n",
    "-r requirements.txt\n",
    "foo==1; python_version > '3'\n",
    "foo==1\nfoo==1\n",
    "Foo_Bar==1\nfoo-bar==2\n",
    "foo==1 \\\n",
    "foo==1 \\\n    --hash=md5:deadbeef\n",
])
def test_lock_parser_rejects_nonexact_duplicate_and_unfinished(lock: str) -> None:
    with pytest.raises(EnvironmentGateError):
        parse_requirements_lock(lock)


@pytest.mark.parametrize(("section", "field", "bad_value"), [
    ("hardware", "execution_device_type", "cpu"),
    ("hardware", "accelerator", ""),
    ("hardware", "accelerator_count", True),
    ("hardware", "accelerator_count", 0),
    ("hardware", "accelerator_count", 1.0),
    ("hardware", "accelerator_count", float("nan")),
    ("hardware", "accelerator_total_memory_bytes", False),
    ("hardware", "accelerator_total_memory_bytes", 0),
    ("hardware", "accelerator_compute_capability", "eight.nine"),
    ("software", "pytorch", ""),
    ("software", "cuda", None),
    ("software", "cudnn", True),
    ("software", "cudnn", 0),
    ("software", "cudnn", float("inf")),
    ("software", "nvidia_driver", " "),
    ("software", "torch_deterministic_algorithms", 1),
])
def test_invalid_final_values_are_rejected(
    tmp_path: Path, section: str, field: str, bad_value: object
) -> None:
    metadata = valid_metadata(tmp_path)
    metadata[section][field] = bad_value
    with pytest.raises(EnvironmentGateError):
        validate_final_environment(metadata, repo_root=tmp_path)


@pytest.mark.parametrize("packages", [
    {},
    {"torch": "2.9.1+cu128", "alpha-pkg": "1.2"},
    {"Alpha_Pkg": "1.2", "torch": "2.9.1+cu128"},
    {"alpha-pkg": True, "torch": "2.9.1+cu128"},
])
def test_inventory_is_nonempty_canonical_sorted_strings(
    tmp_path: Path, packages: dict[str, object]
) -> None:
    metadata = valid_metadata(tmp_path)
    metadata["software"]["installed_packages"] = packages
    with pytest.raises(EnvironmentGateError):
        validate_final_environment(metadata, repo_root=tmp_path)


def test_uniformity_detects_environment_difference_and_empty_input(tmp_path: Path) -> None:
    first = valid_metadata(tmp_path)
    second = copy.deepcopy(first)
    second["hardware"]["accelerator"] = "Different GPU"
    with pytest.raises(EnvironmentGateError, match="not uniform"):
        require_uniform_final_environments([first, second], repo_root=tmp_path)
    with pytest.raises(EnvironmentGateError, match="at least one"):
        require_uniform_final_environments([], repo_root=tmp_path)


def test_probe_invokes_exact_interpreter_and_validates_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "target-python"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs == {
            "check": False,
            "capture_output": True,
            "text": True,
            "timeout": 7.0,
        }
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(valid_probe()), stderr="")

    monkeypatch.setattr(environment_gate.subprocess, "run", fake_run)
    assert probe_target_cuda(str(executable), timeout_seconds=7) == valid_probe()
    assert calls[0][0] == str(executable)
    assert calls[0][1] == "-c"
    assert "import torch" in calls[0][2]
    assert "nvidia-smi" in calls[0][2]


def test_probe_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(EnvironmentGateError, match="absolute"):
        probe_target_cuda("python")
    executable = tmp_path / "target-python"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    monkeypatch.setattr(environment_gate.subprocess, "run", lambda *_a, **_kw:
        subprocess.CompletedProcess([], 3, stdout="", stderr="import failed"))
    with pytest.raises(EnvironmentGateError, match="exited with 3"):
        probe_target_cuda(executable)

    monkeypatch.setattr(environment_gate.subprocess, "run", lambda *_a, **_kw:
        subprocess.CompletedProcess([], 0, stdout="not json", stderr=""))
    with pytest.raises(EnvironmentGateError, match="valid JSON"):
        probe_target_cuda(executable)

    unavailable = valid_probe()
    unavailable.update(cuda_available=False, device_count=0, devices=[])
    monkeypatch.setattr(environment_gate.subprocess, "run", lambda *_a, **_kw:
        subprocess.CompletedProcess([], 0, stdout=json.dumps(unavailable), stderr=""))
    with pytest.raises(EnvironmentGateError, match="CUDA unavailable"):
        probe_target_cuda(executable)

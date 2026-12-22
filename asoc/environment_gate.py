#!/usr/bin/env python3
"""Validate the execution environment recorded for final ASOC runs.

This module has no GPU or PyTorch dependency.  It validates persisted runtime
metadata after a run and therefore remains testable on CPU-only audit hosts.
Callers must invoke this gate only for publication-campaign (``final``) runs;
preflight and controlled runs are intentionally outside this CUDA-only policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
COMPUTE_CAPABILITY_RE = re.compile(r"[0-9]+\.[0-9]+\Z")
PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;\\]+)"
    r"(?P<continued>\s+\\)?\Z"
)
HASH_CONTINUATION_RE = re.compile(
    r"--hash=sha256:[0-9a-f]{64}(?P<continued>\s+\\)?\Z"
)

CUDA_PROBE_SOURCE = r'''import json
import subprocess

import torch


def nvidia_driver_version():
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        raise RuntimeError("nvidia-smi driver query failed")
    versions = sorted(
        {line.strip() for line in completed.stdout.splitlines() if line.strip()}
    )
    if not versions:
        raise RuntimeError("nvidia-smi returned no driver version")
    return ",".join(versions)


available = torch.cuda.is_available()
count = torch.cuda.device_count() if available else 0
devices = []
for index in range(count):
    properties = torch.cuda.get_device_properties(index)
    devices.append(
        {
            "index": index,
            "name": str(properties.name),
            "total_memory_bytes": int(properties.total_memory),
            "compute_capability": f"{properties.major}.{properties.minor}",
        }
    )

print(
    json.dumps(
        {
            "schema_version": 1,
            "cuda_available": available,
            "device_count": count,
            "devices": devices,
            "pytorch": str(torch.__version__),
            "cuda_runtime": str(torch.version.cuda) if torch.version.cuda else None,
            "cudnn": (
                torch.backends.cudnn.version()
                if torch.backends.cudnn.is_available()
                else None
            ),
            "nvidia_driver": nvidia_driver_version() if available else None,
        },
        sort_keys=True,
        allow_nan=False,
    )
)
'''


class EnvironmentGateError(ValueError):
    """Final-run runtime metadata violates the frozen environment policy."""


def _require_object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EnvironmentGateError(f"{location} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise EnvironmentGateError(f"{location} keys must be strings")
    return value


def _required(mapping: dict[str, Any], key: str, location: str) -> Any:
    if key not in mapping:
        raise EnvironmentGateError(f"{location} is missing required field {key!r}")
    return mapping[key]


def _require_nonempty_string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise EnvironmentGateError(
            f"{location} must be a non-empty, whitespace-trimmed string"
        )
    return value


def _require_positive_int(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EnvironmentGateError(f"{location} must be a positive integer")
    return value


def _require_sha256(value: Any, location: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise EnvironmentGateError(
            f"{location} must be a lowercase SHA-256 hexadecimal digest"
        )
    return value


def _validate_json_tree(value: Any, location: str) -> None:
    """Reject non-JSON and non-finite values before canonical comparison."""
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EnvironmentGateError(f"{location} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _validate_json_tree(child, f"{location}[{index}]")
        return
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise EnvironmentGateError(f"{location} contains a non-string key")
        for key, child in value.items():
            _validate_json_tree(child, f"{location}.{key}")
        return
    raise EnvironmentGateError(
        f"{location} contains unsupported value type {type(value).__name__}"
    )


def _canonical_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _locked_version_matches(name: str, installed: str | None, locked: str) -> bool:
    """Allow PyTorch wheel-local tags while preserving their full evidence."""
    if installed is None:
        return False
    if name == "torch":
        return installed.split("+", 1)[0] == locked.split("+", 1)[0]
    return installed == locked


def _validate_packages(value: Any) -> dict[str, str]:
    packages = _require_object(value, "software.installed_packages")
    if not packages:
        raise EnvironmentGateError("software.installed_packages must not be empty")
    keys = list(packages)
    if keys != sorted(keys):
        raise EnvironmentGateError(
            "software.installed_packages keys must be lexicographically sorted"
        )
    for name, version in packages.items():
        if (
            not name
            or name != name.strip()
            or name != _canonical_package_name(name)
        ):
            raise EnvironmentGateError(
                "software.installed_packages contains a non-canonical package name: "
                f"{name!r}"
            )
        _require_nonempty_string(
            version, f"software.installed_packages[{name!r}]"
        )
    return packages


def parse_requirements_lock(text: str) -> dict[str, str]:
    """Parse a lock containing exact pins and optional SHA-256 continuations."""
    pins: dict[str, str] = {}
    original_names: dict[str, str] = {}
    continuation_active = False
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if continuation_active:
            if raw_line == raw_line.lstrip():
                raise EnvironmentGateError(
                    f"requirements.lock line {line_number} continuation must be indented"
                )
            match = HASH_CONTINUATION_RE.fullmatch(stripped)
            if match is None:
                raise EnvironmentGateError(
                    "requirements.lock line "
                    f"{line_number} is not a SHA-256 hash continuation"
                )
            continuation_active = bool(match.group("continued"))
            continue

        match = PIN_RE.fullmatch(stripped)
        if match is None:
            raise EnvironmentGateError(
                "requirements.lock line "
                f"{line_number} must be an exact name==version pin"
            )
        name = match.group("name")
        version = match.group("version")
        canonical_name = _canonical_package_name(name)
        if canonical_name in pins:
            prior_version = pins[canonical_name]
            qualifier = "duplicate" if prior_version == version else "conflicting"
            raise EnvironmentGateError(
                f"requirements.lock contains {qualifier} pins for "
                f"{original_names[canonical_name]!r} and {name!r}"
            )
        pins[canonical_name] = version
        original_names[canonical_name] = name
        continuation_active = bool(match.group("continued"))

    if continuation_active:
        raise EnvironmentGateError(
            "requirements.lock ends with an unfinished hash continuation"
        )
    if not pins:
        raise EnvironmentGateError("requirements.lock contains no exact pins")
    return dict(sorted(pins.items()))


def _requirements_lock(repo_root: Path) -> tuple[str, dict[str, str]]:
    lock_path = repo_root / "requirements.lock"
    if not lock_path.is_file():
        raise EnvironmentGateError(f"requirements lock is missing: {lock_path}")
    try:
        payload = lock_path.read_bytes()
        text = payload.decode("utf-8")
    except OSError as error:
        raise EnvironmentGateError(
            f"cannot read requirements lock {lock_path}: {error}"
        ) from error
    except UnicodeDecodeError as error:
        raise EnvironmentGateError(
            f"requirements lock is not valid UTF-8: {lock_path}"
        ) from error
    return hashlib.sha256(payload).hexdigest(), parse_requirements_lock(text)


def _validate_cuda_probe(value: Any) -> dict[str, Any]:
    probe = _require_object(value, "CUDA probe result")
    expected_fields = {
        "schema_version",
        "cuda_available",
        "device_count",
        "devices",
        "pytorch",
        "cuda_runtime",
        "cudnn",
        "nvidia_driver",
    }
    missing = expected_fields - set(probe)
    extra = set(probe) - expected_fields
    if missing:
        raise EnvironmentGateError(
            "CUDA probe result is missing fields: " + ", ".join(sorted(missing))
        )
    if extra:
        raise EnvironmentGateError(
            "CUDA probe result has unexpected fields: " + ", ".join(sorted(extra))
        )
    if probe["schema_version"] != 1 or isinstance(probe["schema_version"], bool):
        raise EnvironmentGateError("CUDA probe schema_version must be integer 1")
    if probe["cuda_available"] is not True:
        raise EnvironmentGateError("target interpreter reports CUDA unavailable")
    device_count = _require_positive_int(
        probe["device_count"], "CUDA probe device_count"
    )
    devices = probe["devices"]
    if not isinstance(devices, list) or len(devices) != device_count:
        raise EnvironmentGateError(
            "CUDA probe devices must contain exactly device_count entries"
        )
    for index, device_value in enumerate(devices):
        location = f"CUDA probe devices[{index}]"
        device = _require_object(device_value, location)
        if set(device) != {
            "index",
            "name",
            "total_memory_bytes",
            "compute_capability",
        }:
            raise EnvironmentGateError(f"{location} has an invalid shape")
        if (
            isinstance(device["index"], bool)
            or not isinstance(device["index"], int)
            or device["index"] != index
        ):
            raise EnvironmentGateError(f"{location}.index must equal {index}")
        _require_nonempty_string(device["name"], f"{location}.name")
        _require_positive_int(
            device["total_memory_bytes"], f"{location}.total_memory_bytes"
        )
        capability = _require_nonempty_string(
            device["compute_capability"], f"{location}.compute_capability"
        )
        if COMPUTE_CAPABILITY_RE.fullmatch(capability) is None:
            raise EnvironmentGateError(
                f"{location}.compute_capability must have '<major>.<minor>' format"
            )
    _require_nonempty_string(probe["pytorch"], "CUDA probe pytorch")
    _require_nonempty_string(probe["cuda_runtime"], "CUDA probe cuda_runtime")
    _require_positive_int(probe["cudnn"], "CUDA probe cudnn")
    _require_nonempty_string(probe["nvidia_driver"], "CUDA probe nvidia_driver")
    canonical = json.dumps(
        probe,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return json.loads(canonical)


def probe_target_cuda(
    python_executable: str | os.PathLike[str], *, timeout_seconds: float = 30.0
) -> dict[str, Any]:
    """Probe CUDA inside the exact absolute target Python executable.

    This function fails closed on path, subprocess, import, driver-query, JSON,
    and schema errors.  A dataset-free dry-run must bypass this function rather
    than invoking it speculatively.
    """
    executable_text = os.fspath(python_executable)
    executable = Path(executable_text)
    if not executable.is_absolute():
        raise EnvironmentGateError(
            "target Python executable must be an absolute path"
        )
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise EnvironmentGateError(
            f"target Python executable is missing or not executable: {executable}"
        )
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or timeout_seconds <= 0
    ):
        raise EnvironmentGateError("CUDA probe timeout must be a positive number")
    try:
        completed = subprocess.run(
            [executable_text, "-c", CUDA_PROBE_SOURCE],
            check=False,
            capture_output=True,
            text=True,
            timeout=float(timeout_seconds),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise EnvironmentGateError(f"target CUDA probe failed: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "no output"
        raise EnvironmentGateError(
            f"target CUDA probe exited with {completed.returncode}: {detail}"
        )
    try:
        value = json.loads(completed.stdout, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as error:
        raise EnvironmentGateError(
            "target CUDA probe did not emit one valid JSON object"
        ) from error
    return _validate_cuda_probe(value)


def validate_final_environment(
    metadata: Any, *, repo_root: Path | None = None
) -> dict[str, Any]:
    """Validate and return a canonical final-run environment record.

    The returned object includes the complete ``hardware`` and ``software``
    blocks, not merely the required subset, so signatures detect any recorded
    environment difference across final runs.
    """
    root = (repo_root or REPO_ROOT).resolve()
    metadata_object = _require_object(metadata, "runtime metadata")
    hardware = _require_object(
        _required(metadata_object, "hardware", "runtime metadata"), "hardware"
    )
    software = _require_object(
        _required(metadata_object, "software", "runtime metadata"), "software"
    )
    _validate_json_tree(hardware, "hardware")
    _validate_json_tree(software, "software")

    expected_lock_hash, expected_packages = _requirements_lock(root)
    top_lock_hash = _require_sha256(
        _required(metadata_object, "dependency_lock_sha256", "runtime metadata"),
        "dependency_lock_sha256",
    )
    software_lock_hash = _require_sha256(
        _required(software, "dependency_lock_sha256", "software"),
        "software.dependency_lock_sha256",
    )
    if top_lock_hash != software_lock_hash:
        raise EnvironmentGateError(
            "top-level and software dependency-lock hashes do not match"
        )
    if top_lock_hash != expected_lock_hash:
        raise EnvironmentGateError(
            "runtime dependency-lock hash does not match current requirements.lock"
        )

    device_type = _require_nonempty_string(
        _required(hardware, "execution_device_type", "hardware"),
        "hardware.execution_device_type",
    )
    if device_type != "cuda":
        raise EnvironmentGateError(
            "final runs require hardware.execution_device_type == 'cuda'"
        )
    _require_nonempty_string(
        _required(hardware, "accelerator", "hardware"), "hardware.accelerator"
    )
    _require_positive_int(
        _required(hardware, "accelerator_count", "hardware"),
        "hardware.accelerator_count",
    )
    _require_positive_int(
        _required(hardware, "accelerator_total_memory_bytes", "hardware"),
        "hardware.accelerator_total_memory_bytes",
    )
    compute_capability = _require_nonempty_string(
        _required(hardware, "accelerator_compute_capability", "hardware"),
        "hardware.accelerator_compute_capability",
    )
    if COMPUTE_CAPABILITY_RE.fullmatch(compute_capability) is None:
        raise EnvironmentGateError(
            "hardware.accelerator_compute_capability must have '<major>.<minor>' format"
        )

    pytorch_version = _require_nonempty_string(
        _required(software, "pytorch", "software"), "software.pytorch"
    )
    _require_nonempty_string(
        _required(software, "cuda", "software"), "software.cuda"
    )
    _require_positive_int(
        _required(software, "cudnn", "software"), "software.cudnn"
    )
    _require_nonempty_string(
        _required(software, "nvidia_driver", "software"),
        "software.nvidia_driver",
    )
    packages = _validate_packages(
        _required(software, "installed_packages", "software")
    )
    missing_or_mismatched = [
        f"{name}=={version}"
        for name, version in expected_packages.items()
        if not _locked_version_matches(name, packages.get(name), version)
    ]
    if missing_or_mismatched:
        preview = ", ".join(missing_or_mismatched[:5])
        suffix = " ..." if len(missing_or_mismatched) > 5 else ""
        raise EnvironmentGateError(
            "runtime package inventory does not match requirements.lock pins: "
            + preview
            + suffix
        )
    if not _locked_version_matches(
        "torch", packages.get("torch"), pytorch_version
    ):
        raise EnvironmentGateError(
            "software.installed_packages['torch'] must match software.pytorch "
            "after removing any local build suffix"
        )

    for field in (
        "torch_deterministic_algorithms",
        "cudnn_deterministic",
        "cudnn_benchmark",
    ):
        if field in software and not isinstance(software[field], bool):
            raise EnvironmentGateError(f"software.{field} must be boolean")

    canonical_payload = json.dumps(
        {
            "schema_version": 1,
            "dependency_lock_sha256": top_lock_hash,
            "hardware": hardware,
            "software": software,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return json.loads(canonical_payload)


def final_environment_signature(
    metadata: Any, *, repo_root: Path | None = None
) -> str:
    """Return a stable SHA-256 signature for one valid final environment."""
    canonical = validate_final_environment(metadata, repo_root=repo_root)
    payload = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_uniform_final_environments(
    metadata_records: Iterable[Any], *, repo_root: Path | None = None
) -> str:
    """Validate final records and return their one common environment signature."""
    signatures: list[str] = []
    for index, metadata in enumerate(metadata_records):
        try:
            signatures.append(
                final_environment_signature(metadata, repo_root=repo_root)
            )
        except EnvironmentGateError as error:
            raise EnvironmentGateError(
                f"final runtime metadata record {index} is invalid: {error}"
            ) from error
    if not signatures:
        raise EnvironmentGateError(
            "at least one final runtime metadata record is required"
        )
    unique = sorted(set(signatures))
    if len(unique) != 1:
        raise EnvironmentGateError(
            "final runtime environments are not uniform: " + ", ".join(unique)
        )
    return unique[0]


def _reject_json_constant(value: str) -> None:
    raise EnvironmentGateError(f"non-finite JSON constant is forbidden: {value}")


def _read_metadata(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, json.JSONDecodeError) as error:
        raise EnvironmentGateError(f"cannot read runtime metadata {path}: {error}") from error
    return _require_object(value, f"runtime metadata {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and compare final-run ASOC runtime metadata."
    )
    parser.add_argument("metadata", type=Path, nargs="+")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        signature = require_uniform_final_environments(
            [_read_metadata(path) for path in args.metadata],
            repo_root=args.repo_root,
        )
    except EnvironmentGateError as error:
        print(f"environment gate failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "passed",
                "final_run_count": len(args.metadata),
                "environment_sha256": signature,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Predeclare, evaluate, and verify the Human Activity beta-sweep trigger."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # Support both ``python -m asoc...`` and direct script execution.
    from .selection_gate import (
        GateError,
        canonical_sha256,
        file_reference,
        portable_path,
        read_json,
        reject_test_metric_fields,
        require_shape,
        resolve_portable,
        sha256_file,
        write_json_atomic,
    )
except ImportError:  # pragma: no cover - exercised by direct CLI use
    from selection_gate import (  # type: ignore[no-redef]
        GateError,
        canonical_sha256,
        file_reference,
        portable_path,
        read_json,
        reject_test_metric_fields,
        require_shape,
        resolve_portable,
        sha256_file,
        write_json_atomic,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORD = REPO_ROOT / "asoc" / "human_activity_beta_trigger.json"
OPERATORS = {"gt", "ge", "lt", "le", "eq", "ne"}


def _finite_scalar(value: Any) -> bool:
    return (
        value is None
        or isinstance(value, (str, bool))
        or (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    )


def validate_rule(rule: dict[str, Any]) -> dict[str, Any]:
    reject_test_metric_fields(rule, "trigger rule")
    require_shape(
        rule,
        required={"schema_version", "kind", "logic", "conditions"},
        allowed={"schema_version", "kind", "logic", "conditions"},
        location="trigger rule",
    )
    if rule["schema_version"] != 1:
        raise GateError("trigger rule schema_version must be 1")
    if rule["kind"] != "asoc-human-activity-beta-trigger-rule":
        raise GateError("trigger rule kind is invalid")
    if rule["logic"] not in {"all", "any"}:
        raise GateError("trigger rule logic must be 'all' or 'any'")
    if not isinstance(rule["conditions"], list) or not rule["conditions"]:
        raise GateError("trigger rule conditions must be a non-empty list")

    fields: set[str] = set()
    for index, condition in enumerate(rule["conditions"]):
        location = f"trigger rule.conditions[{index}]"
        require_shape(
            condition,
            required={"field", "operator", "value"},
            allowed={"field", "operator", "value"},
            location=location,
        )
        field = condition["field"]
        operator = condition["operator"]
        threshold = condition["value"]
        if not isinstance(field, str) or not field.strip():
            raise GateError(f"{location}.field must be a non-empty string")
        if field in fields:
            raise GateError(f"trigger rule repeats field {field!r}")
        fields.add(field)
        if operator not in OPERATORS:
            raise GateError(f"{location}.operator is invalid")
        if not _finite_scalar(threshold):
            raise GateError(f"{location}.value must be a finite JSON scalar")
        if operator in {"gt", "ge", "lt", "le"} and (
            not isinstance(threshold, (int, float)) or isinstance(threshold, bool)
        ):
            raise GateError(f"{location}.value must be numeric for {operator}")
    return rule


def read_trigger_evidence(path: Path) -> dict[str, Any]:
    evidence = read_json(path)
    reject_test_metric_fields(evidence, "trigger evidence")
    require_shape(
        evidence,
        required={"schema_version", "kind", "observations"},
        allowed={"schema_version", "kind", "observations"},
        location="trigger evidence",
    )
    if evidence["schema_version"] != 1:
        raise GateError("trigger evidence schema_version must be 1")
    if evidence["kind"] != "asoc-human-activity-beta-trigger-evidence":
        raise GateError("trigger evidence kind is invalid")
    observations = evidence["observations"]
    if not isinstance(observations, dict) or not observations:
        raise GateError("trigger evidence observations must be a non-empty object")
    for field, value in observations.items():
        if not isinstance(field, str) or not field:
            raise GateError("trigger evidence fields must be non-empty strings")
        if not _finite_scalar(value):
            raise GateError(f"trigger observation {field!r} is not a finite scalar")
    return evidence


def _compare(observed: Any, operator: str, expected: Any) -> bool:
    if operator in {"gt", "ge", "lt", "le"}:
        if (
            not isinstance(observed, (int, float))
            or isinstance(observed, bool)
            or not math.isfinite(float(observed))
        ):
            raise GateError("ordered trigger comparisons require numeric observations")
        if operator == "gt":
            return observed > expected
        if operator == "ge":
            return observed >= expected
        if operator == "lt":
            return observed < expected
        return observed <= expected
    return observed == expected if operator == "eq" else observed != expected


def evaluate_rule(rule: dict[str, Any], observations: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    validate_rule(rule)
    expected_fields = {condition["field"] for condition in rule["conditions"]}
    if set(observations) != expected_fields:
        missing = expected_fields - set(observations)
        extra = set(observations) - expected_fields
        details = []
        if missing:
            details.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            details.append(f"undeclared {', '.join(sorted(extra))}")
        raise GateError("trigger observations do not match the predeclaration: " + "; ".join(details))

    evaluations = []
    for condition in rule["conditions"]:
        field = condition["field"]
        passed = _compare(observations[field], condition["operator"], condition["value"])
        evaluations.append(
            {
                **condition,
                "observed": observations[field],
                "condition_met": passed,
            }
        )
    results = [item["condition_met"] for item in evaluations]
    return (all(results) if rule["logic"] == "all" else any(results)), evaluations


def build_frozen_trigger(
    *,
    repo_root: Path,
    rule_path: Path,
    rationale_path: Path,
    frozen_at_utc: str | None = None,
) -> dict[str, Any]:
    rule = validate_rule(read_json(rule_path))
    try:
        rationale = rationale_path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise GateError(f"cannot read trigger rationale {rationale_path}: {error}") from error
    if len(rationale) < 20:
        raise GateError("trigger rationale must contain at least 20 characters")
    predeclaration = {
        "dataset": "HumanActivity",
        "action": "run DTAMI-C beta sweep",
        "frozen_at_utc": frozen_at_utc or datetime.now(timezone.utc).isoformat(),
        "rule": rule,
        "rule_source": file_reference(rule_path, repo_root),
        "rationale": {
            "text": rationale,
            "source": file_reference(rationale_path, repo_root),
        },
        "input_policy": {
            "declared_fields_only": True,
            "test_results_permitted": False,
        },
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "asoc-human-activity-beta-trigger",
        "status": "frozen-not-evaluated",
        "predeclaration": predeclaration,
        "decision": None,
    }
    return {
        **payload,
        "integrity": {
            "canonicalization": "UTF-8 JSON, sorted keys, compact separators",
            "predeclaration_sha256": canonical_sha256(predeclaration),
            "payload_sha256": canonical_sha256(payload),
        },
    }


def _verify_integrity(record: dict[str, Any]) -> None:
    integrity = record.get("integrity")
    predeclaration = record.get("predeclaration")
    if not isinstance(integrity, dict) or not isinstance(predeclaration, dict):
        raise GateError("trigger integrity or predeclaration block is missing")
    payload = {key: value for key, value in record.items() if key != "integrity"}
    if integrity.get("predeclaration_sha256") != canonical_sha256(predeclaration):
        raise GateError("trigger predeclaration hash does not match")
    if integrity.get("payload_sha256") != canonical_sha256(payload):
        raise GateError("trigger record payload hash does not match")


def _verify_source(reference: Any, *, repo_root: Path, location: str) -> Path:
    require_shape(
        reference,
        required={"path", "sha256"},
        allowed={"path", "sha256"},
        location=location,
    )
    path = resolve_portable(reference["path"], repo_root)
    if sha256_file(path) != reference["sha256"]:
        raise GateError(f"referenced trigger artifact changed: {reference['path']}")
    return path


def evaluate_trigger(
    record: dict[str, Any],
    *,
    repo_root: Path,
    evidence_path: Path,
    evaluated_at_utc: str | None = None,
) -> dict[str, Any]:
    if record.get("status") != "frozen-not-evaluated" or record.get("decision") is not None:
        raise GateError("trigger must be frozen and not yet evaluated")
    _verify_integrity(record)
    evidence = read_trigger_evidence(evidence_path)
    rule = record["predeclaration"]["rule"]
    met, condition_results = evaluate_rule(rule, evidence["observations"])
    payload = {
        key: value for key, value in record.items() if key != "integrity"
    }
    payload["status"] = "evaluated-run" if met else "evaluated-skip"
    payload["decision"] = {
        "outcome": "run" if met else "skip",
        "evaluated_at_utc": evaluated_at_utc or datetime.now(timezone.utc).isoformat(),
        "evidence": file_reference(evidence_path, repo_root),
        "observations": evidence["observations"],
        "condition_results": condition_results,
    }
    return {
        **payload,
        "integrity": {
            "canonicalization": "UTF-8 JSON, sorted keys, compact separators",
            "predeclaration_sha256": canonical_sha256(payload["predeclaration"]),
            "payload_sha256": canonical_sha256(payload),
        },
    }


def freeze_record(output: Path, value: dict[str, Any]) -> None:
    if output.exists() and read_json(output).get("status") != "not-frozen":
        raise GateError(f"refusing to overwrite an already frozen trigger: {output}")
    write_json_atomic(output, value)


def verify_trigger(
    record_path: Path,
    repo_root: Path,
    *,
    required_outcome: str | None = None,
) -> dict[str, Any]:
    record = read_json(record_path)
    if record.get("status") not in {
        "frozen-not-evaluated",
        "evaluated-run",
        "evaluated-skip",
    }:
        raise GateError("Human Activity trigger is not frozen")
    _verify_integrity(record)
    predeclaration = record["predeclaration"]
    validate_rule(predeclaration.get("rule"))
    rule_path = _verify_source(
        predeclaration.get("rule_source"),
        repo_root=repo_root,
        location="predeclaration.rule_source",
    )
    rationale_path = _verify_source(
        predeclaration.get("rationale", {}).get("source"),
        repo_root=repo_root,
        location="predeclaration.rationale.source",
    )
    rebuilt = build_frozen_trigger(
        repo_root=repo_root,
        rule_path=rule_path,
        rationale_path=rationale_path,
        frozen_at_utc=predeclaration.get("frozen_at_utc"),
    )
    if record["status"] == "frozen-not-evaluated":
        if rebuilt != record:
            raise GateError("trigger predeclaration does not reproduce from sources")
    else:
        decision = record.get("decision")
        if not isinstance(decision, dict):
            raise GateError("evaluated trigger has no decision")
        evidence_path = _verify_source(
            decision.get("evidence"),
            repo_root=repo_root,
            location="decision.evidence",
        )
        reproduced = evaluate_trigger(
            rebuilt,
            repo_root=repo_root,
            evidence_path=evidence_path,
            evaluated_at_utc=decision.get("evaluated_at_utc"),
        )
        if reproduced != record:
            raise GateError("trigger decision does not reproduce from frozen inputs")
    if required_outcome is not None:
        outcome = (record.get("decision") or {}).get("outcome")
        if outcome != required_outcome:
            raise GateError(
                f"trigger outcome is {outcome!r}; required {required_outcome!r}"
            )
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze", help="freeze the trigger rule")
    freeze.add_argument("--rule-spec", type=Path, required=True)
    freeze.add_argument("--rationale-file", type=Path, required=True)
    freeze.add_argument("--output", type=Path, default=DEFAULT_RECORD)

    evaluate = subparsers.add_parser("evaluate", help="evaluate the frozen rule")
    evaluate.add_argument("--record", type=Path, default=DEFAULT_RECORD)
    evaluate.add_argument("--evidence", type=Path, required=True)

    verify = subparsers.add_parser("verify", help="verify trigger integrity")
    verify.add_argument("--record", type=Path, default=DEFAULT_RECORD)
    verify.add_argument("--require-outcome", choices=("run", "skip"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    record_path = getattr(args, "record", getattr(args, "output", DEFAULT_RECORD)).resolve()
    if args.command == "freeze":
        record = build_frozen_trigger(
            repo_root=repo_root,
            rule_path=args.rule_spec.resolve(),
            rationale_path=args.rationale_file.resolve(),
        )
        freeze_record(record_path, record)
        print(f"Frozen trigger: {portable_path(record_path, repo_root)}")
    elif args.command == "evaluate":
        current = verify_trigger(record_path, repo_root)
        evaluated = evaluate_trigger(
            current,
            repo_root=repo_root,
            evidence_path=args.evidence.resolve(),
        )
        write_json_atomic(record_path, evaluated)
        print(f"Human Activity beta-sweep decision: {evaluated['decision']['outcome']}")
    else:
        record = verify_trigger(
            record_path,
            repo_root,
            required_outcome=args.require_outcome,
        )
        print(f"Verified Human Activity trigger: {record['status']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error

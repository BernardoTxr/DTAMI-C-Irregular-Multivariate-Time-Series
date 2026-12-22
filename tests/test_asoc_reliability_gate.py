import json
from pathlib import Path

import pytest

from asoc.reliability_gate import (
    GateError,
    build_frozen_trigger,
    evaluate_trigger,
    verify_trigger,
)
from asoc.selection_gate import write_json_atomic


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def trigger_fixture(tmp_path: Path, observation: float = 2.0) -> dict[str, Path]:
    asoc_dir = tmp_path / "asoc"
    asoc_dir.mkdir()
    rule_path = asoc_dir / "human_activity_trigger_rule.json"
    rationale_path = asoc_dir / "human_activity_trigger_rationale.md"
    evidence_path = asoc_dir / "human_activity_trigger_evidence.json"
    record_path = asoc_dir / "human_activity_beta_trigger.json"
    write_json(
        rule_path,
        {
            "schema_version": 1,
            "kind": "asoc-human-activity-beta-trigger-rule",
            "logic": "any",
            "conditions": [
                {
                    "field": "failed_main_seed_count",
                    "operator": "ge",
                    "value": 2,
                }
            ],
        },
    )
    rationale_path.write_text(
        "Run the extra sweep only when main-run instability reaches this threshold.",
        encoding="utf-8",
    )
    write_json(
        evidence_path,
        {
            "schema_version": 1,
            "kind": "asoc-human-activity-beta-trigger-evidence",
            "observations": {"failed_main_seed_count": observation},
        },
    )
    return {
        "rule": rule_path,
        "rationale": rationale_path,
        "evidence": evidence_path,
        "record": record_path,
    }


def freeze(paths: dict[str, Path], repo_root: Path) -> dict:
    return build_frozen_trigger(
        repo_root=repo_root,
        rule_path=paths["rule"],
        rationale_path=paths["rationale"],
        frozen_at_utc="2026-10-26T10:00:00+00:00",
    )


def test_trigger_freeze_evaluate_and_verify_run(tmp_path: Path) -> None:
    paths = trigger_fixture(tmp_path)
    frozen = freeze(paths, tmp_path)
    write_json_atomic(paths["record"], frozen)

    evaluated = evaluate_trigger(
        verify_trigger(paths["record"], tmp_path),
        repo_root=tmp_path,
        evidence_path=paths["evidence"],
        evaluated_at_utc="2026-10-26T11:00:00+00:00",
    )
    write_json_atomic(paths["record"], evaluated)
    verified = verify_trigger(paths["record"], tmp_path, required_outcome="run")

    assert verified["status"] == "evaluated-run"
    assert verified["decision"]["outcome"] == "run"
    assert verified["predeclaration"]["input_policy"]["test_results_permitted"] is False
    assert not Path(verified["decision"]["evidence"]["path"]).is_absolute()


def test_trigger_deterministically_records_skip(tmp_path: Path) -> None:
    paths = trigger_fixture(tmp_path, observation=1)
    evaluated = evaluate_trigger(
        freeze(paths, tmp_path),
        repo_root=tmp_path,
        evidence_path=paths["evidence"],
        evaluated_at_utc="2026-10-26T11:00:00+00:00",
    )
    write_json_atomic(paths["record"], evaluated)

    verified = verify_trigger(paths["record"], tmp_path, required_outcome="skip")
    assert verified["status"] == "evaluated-skip"


@pytest.mark.parametrize("field", ["MSE", "MAE", "test_metric", "loss_test"])
def test_trigger_evidence_rejects_test_metric_fields(
    tmp_path: Path, field: str
) -> None:
    paths = trigger_fixture(tmp_path)
    evidence = json.loads(paths["evidence"].read_text(encoding="utf-8"))
    evidence["observations"][field] = 0.1
    write_json(paths["evidence"], evidence)

    with pytest.raises(GateError, match="forbidden test-metric field"):
        evaluate_trigger(
            freeze(paths, tmp_path),
            repo_root=tmp_path,
            evidence_path=paths["evidence"],
        )


def test_trigger_rejects_undeclared_observation(tmp_path: Path) -> None:
    paths = trigger_fixture(tmp_path)
    evidence = json.loads(paths["evidence"].read_text(encoding="utf-8"))
    evidence["observations"]["extra_signal"] = 1
    write_json(paths["evidence"], evidence)

    with pytest.raises(GateError, match="undeclared extra_signal"):
        evaluate_trigger(
            freeze(paths, tmp_path),
            repo_root=tmp_path,
            evidence_path=paths["evidence"],
        )


def test_trigger_integrity_detects_post_hoc_rule_change(tmp_path: Path) -> None:
    paths = trigger_fixture(tmp_path)
    frozen = freeze(paths, tmp_path)
    frozen["predeclaration"]["rule"]["conditions"][0]["value"] = 3
    write_json_atomic(paths["record"], frozen)

    with pytest.raises(GateError, match="predeclaration hash"):
        verify_trigger(paths["record"], tmp_path)

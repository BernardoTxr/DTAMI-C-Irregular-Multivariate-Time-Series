from copy import deepcopy
from pathlib import Path
import json

import pytest

from experiments.p12_interpolation.paper_table import make_tables, read_summary


def _reference():
    repo = Path(__file__).resolve().parents[1]
    result = json.loads((repo / "experiments/p12_interpolation/results/summary.json").read_text())
    result["methods"] = [next(m for m in result["methods"] if m["name"] == "linear")]
    return result


def test_reference_and_publication_requirements():
    summary = _reference()
    reference = make_tables(summary, reference_only=True)
    assert "18,410" in reference and "0.5117" in reference
    assert r"\begin{figure}" not in reference
    assert r"\textbf" not in reference and r"\underline" not in reference
    with pytest.raises(ValueError, match="Missing completed full-test results"):
        make_tables(summary)
    summary["protocol"] = "pilot"
    with pytest.raises(ValueError, match="full P12"):
        make_tables(summary, reference_only=True)


def test_full_render_ranks_learned_means_and_checks_coverage():
    summary = _reference()
    for i, name in enumerate(("dtami_c", "grafiti", "mtan"), 1):
        row = deepcopy(summary["methods"][0])
        row.update(name=name, seeds=list(range(2024, 2029)), trainable_parameters=i * 100)
        for value in row["by_gap"].values():
            for metric in ("mse", "mae"):
                value[metric].update(mean=0.1 * i, n=5, sd=0.01)
        for metric in row["resources"].values():
            metric.update(mean=10.0 * i, sd=1.0, n=5)
        summary["methods"].append(row)
    result = make_tables(summary)
    assert r"\textbf{0.1000 $\pm$ 0.0100}" in result
    assert r"\underline{0.2000 $\pm$ 0.0100}" in result
    assert 'tab:p12-resources' in result and "in progress" not in result
    assert "Eligible stays" not in result and "Scored targets" not in result
    assert r"\begin{figure}" not in result
    assert make_tables(summary, interim=True) == result
    partial = deepcopy(summary)
    partial["methods"] = [row for row in partial["methods"] if row["name"] != "grafiti"]
    partial["pending_parameters"] = {"grafiti": 200}
    interim = make_tables(partial, interim=True)
    assert "GraFITi & - & - & - & - & - & -" in interim
    assert r"GraFITi & \underline{200} & - & - & -" in interim
    assert "DTAMI-C &" in interim and "mTAN &" in interim
    assert r"\begin{figure}" not in interim
    with pytest.raises(ValueError, match="Missing completed full-test results"):
        make_tables(partial)
    partial["methods"][1]["seeds"].pop()
    with pytest.raises(ValueError, match="Unexpected seeds"):
        make_tables(partial, interim=True)
    summary["methods"][1]["by_gap"]["8"]["observed_targets"] += 1
    with pytest.raises(ValueError, match="Inconsistent test coverage"):
        make_tables(summary)


def test_interim_parameter_counts_are_independent_of_five_seed_estimates(tmp_path):
    summary = _reference()
    summary["pending"] = {"grafiti": [2024, 2025]}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary))
    for seed in summary["pending"]["grafiti"]:
        fit = tmp_path / "fits" / "grafiti" / str(seed) / "fit.json"
        fit.parent.mkdir(parents=True)
        fit.write_text(json.dumps(dict(name="grafiti", seed=seed, trainable_parameters=993409)))
    measured = read_summary(path, interim=True)
    assert measured["pending_parameters"] == {"grafiti": 993409}
    assert [row["name"] for row in measured["methods"]] == ["linear"]
    fit.write_text(json.dumps(dict(name="grafiti", seed=2025, trainable_parameters=993410)))
    with pytest.raises(ValueError, match="Parameter count changed"):
        read_summary(path, interim=True)

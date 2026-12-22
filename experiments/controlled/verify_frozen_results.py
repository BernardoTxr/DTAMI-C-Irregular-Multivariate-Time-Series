"""Validate frozen evidence and recompute the numerical manuscript claims."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "results" / "frozen"
MODEL_ORDER = ("last_observation", "dtami_c", "gru", "gru_time", "ode_rnn")


def aggregate(rows: list[dict]) -> list[dict]:
    """Recompute the mean/std fields needed by this dependency-free audit."""

    summaries = []
    for model_name in MODEL_ORDER:
        selected = [row for row in rows if row["model"] == model_name]
        if not selected:
            continue
        entry = {"model": model_name, "runs": len(selected)}
        for key in (
            "mse",
            "mae",
            "parameters",
            "train_seconds",
            "inference_ms_per_series",
            "orthogonality_error",
        ):
            values = [float(row[key]) for row in selected if key in row]
            if values:
                entry[f"{key}_mean"] = mean(values)
                entry[f"{key}_std"] = stdev(values) if len(values) > 1 else 0.0
        for prefix, source_key in (
            ("", "spectral_recovery"),
            ("initial_", "initial_spectral_recovery"),
        ):
            recovery = [row[source_key] for row in selected if source_key in row]
            for key in ("frequency_mae", "decay_rate_mae"):
                values = [float(item[key]) for item in recovery]
                if values:
                    entry[f"{prefix}{key}_mean"] = mean(values)
                    entry[f"{prefix}{key}_std"] = (
                        stdev(values) if len(values) > 1 else 0.0
                    )
        summaries.append(entry)
    return summaries


def require_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def verify_summary(payload: dict, label: str) -> None:
    recomputed = {row["model"]: row for row in aggregate(payload["runs"])}
    stored = {row["model"]: row for row in payload["summary"]}
    if set(recomputed) != set(stored):
        raise AssertionError(f"{label}: model sets differ")
    for model_name, row in recomputed.items():
        for key, value in row.items():
            if isinstance(value, (int, float)) and key in stored[model_name]:
                require_close(
                    float(stored[model_name][key]),
                    float(value),
                    f"{label}/{model_name}/{key}",
                )


def row_by_model(rows: list[dict]) -> dict[str, dict]:
    return {row["model"]: row for row in rows}


def main() -> None:
    main_results = json.loads((FROZEN / "main_results.json").read_text())
    verify_summary(main_results, "main")
    summary = row_by_model(main_results["summary"])
    expected_counts = {
        "last_observation": 1,
        "dtami_c": 5,
        "gru": 5,
        "gru_time": 5,
        "ode_rnn": 5,
    }
    if set(summary) != set(MODEL_ORDER):
        raise AssertionError("main results do not contain the declared model panel")
    for model_name, count in expected_counts.items():
        if summary[model_name]["runs"] != count:
            raise AssertionError(f"unexpected run count for {model_name}")

    expected_main = {
        "last_observation": (0.02342824386432767, 0.10427040476351976),
        "gru": (0.015692677958868445, 0.08702885624021292),
        "gru_time": (0.015617885198444129, 0.08676280237734317),
        "ode_rnn": (0.013082666965201495, 0.07928424891084433),
        "dtami_c": (0.011756894565187396, 0.07386533763259648),
    }
    for model_name, (mse, mae) in expected_main.items():
        require_close(summary[model_name]["mse_mean"], mse, f"{model_name}/mse")
        require_close(summary[model_name]["mae_mean"], mae, f"{model_name}/mae")

    by_model_seed = {
        model: {
            int(row["seed"]): row
            for row in main_results["runs"]
            if row["model"] == model
        }
        for model in ("dtami_c", "gru", "ode_rnn")
    }
    dtami_seeds = sorted(by_model_seed["dtami_c"])
    for baseline in ("gru", "ode_rnn"):
        if sorted(by_model_seed[baseline]) != dtami_seeds:
            raise AssertionError(f"paired seeds differ for {baseline}")
        for metric in ("mse", "mae"):
            if not all(
                by_model_seed["dtami_c"][seed][metric]
                < by_model_seed[baseline][seed][metric]
                for seed in dtami_seeds
            ):
                raise AssertionError(f"DTAMI-C does not win every {metric}/{baseline} pair")

    improvements = {}
    for baseline in ("ode_rnn", "gru"):
        for metric in ("mse", "mae"):
            improvements[(baseline, metric)] = sum(
                (
                    by_model_seed[baseline][seed][metric]
                    - by_model_seed["dtami_c"][seed][metric]
                )
                / by_model_seed[baseline][seed][metric]
                for seed in dtami_seeds
            ) / len(dtami_seeds)
    require_close(improvements[("ode_rnn", "mse")], 0.10125516863896855, "ODE-RNN MSE improvement")
    require_close(improvements[("ode_rnn", "mae")], 0.06831280819105023, "ODE-RNN MAE improvement")

    beta_payloads = {
        0.0: json.loads((FROZEN / "beta_0.json").read_text()),
        0.1: json.loads((FROZEN / "beta_0p1.json").read_text()),
        1.0: json.loads((FROZEN / "beta_1.json").read_text()),
    }
    for beta, payload in beta_payloads.items():
        verify_summary(payload, f"beta={beta}")
    beta_rows = {
        float(row["beta"]): row
        for row in json.loads((FROZEN / "beta_study.json").read_text())["rows"]
    }
    for beta, payload in beta_payloads.items():
        source = payload["summary"][0]
        for key in ("mse_mean", "mse_std", "orthogonality_error_mean", "orthogonality_error_std"):
            require_close(beta_rows[beta][key], source[key], f"beta={beta}/{key}")

    first_three = [
        row
        for row in main_results["runs"]
        if row["model"] == "dtami_c" and int(row["seed"]) in (2024, 2025, 2026)
    ]
    beta_half = aggregate(first_three)[0]
    for key in ("mse_mean", "mse_std", "orthogonality_error_mean", "orthogonality_error_std"):
        require_close(beta_rows[0.5][key], beta_half[key], f"beta=0.5/{key}")

    benchmark = json.loads((FROZEN / "inference_benchmark.json").read_text())
    benchmark_rows = row_by_model(benchmark["rows"])
    expected_parameters = {
        "last_observation": 0,
        "gru": 3489,
        "gru_time": 5025,
        "dtami_c": 4545,
        "ode_rnn": 5601,
    }
    if {name: row["parameters"] for name, row in benchmark_rows.items()} != expected_parameters:
        raise AssertionError("inference-benchmark parameter counts changed")
    speedup = 1.0 - (
        benchmark_rows["dtami_c"]["median_ms_per_series"]
        / benchmark_rows["ode_rnn"]["median_ms_per_series"]
    )
    require_close(speedup, 0.39965313083666076, "DTAMI-C inference speedup")

    provenance = json.loads((FROZEN / "provenance.json").read_text())
    for relative_path, expected_digest in provenance[
        "public_reproduction_source_sha256"
    ].items():
        digest = hashlib.sha256((HERE / relative_path).read_bytes()).hexdigest()
        if digest != expected_digest:
            raise AssertionError(f"source checksum mismatch for {relative_path}")
    for relative_path, expected_digest in provenance["frozen_artifact_sha256"].items():
        digest = hashlib.sha256((FROZEN / relative_path).read_bytes()).hexdigest()
        if digest != expected_digest:
            raise AssertionError(f"checksum mismatch for {relative_path}")

    serialized = "\n".join(
        path.read_text()
        for path in FROZEN.glob("*")
        if path.suffix in {".json", ".csv"}
    )
    if "complex_spectral" in serialized or "git_commit" in serialized:
        raise AssertionError("legacy identifier or source revision leaked into frozen results")

    print("frozen controlled evidence: OK")
    print(f"DTAMI-C vs ODE-RNN MSE improvement: {100 * improvements[('ode_rnn', 'mse')]:.1f}%")
    print(f"DTAMI-C vs ODE-RNN MAE improvement: {100 * improvements[('ode_rnn', 'mae')]:.1f}%")
    print(f"DTAMI-C inference speedup vs ODE-RNN: {100 * speedup:.1f}%")


if __name__ == "__main__":
    main()

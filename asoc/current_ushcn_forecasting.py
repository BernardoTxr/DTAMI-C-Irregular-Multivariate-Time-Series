"""Generate the USHCN table for the checked-out, guarded DTAMI-C implementation."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import generate_publication_artifacts as audit


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "asoc" / "current_ushcn_results"
SEEDS = list(range(2024, 2029))
MODEL_ORDER = (
    "LastObservation", "GRU_D", "mTAN", "Warpformer", "tPatchGNN",
    "HyperIMTS", "Latent_ODE", "APN", "DTAMI_C",
)
METRICS = (
    "MSE", "MAE", "training_peak_allocated_memory", "inference_peak_allocated_memory",
    "training_ms_per_iteration", "inference_ms_per_sample",
)
MEMORY = {"training_peak_allocated_memory", "inference_peak_allocated_memory"}


def current_beta_rows(bundle: dict, model_file: Path) -> list[dict]:
    gate = bundle["source_transition_gate"]
    if not gate or audit.sha256_file(model_file) != gate.get("corrected_model_sha256"):
        raise audit.ArtifactError("Current DTAMI-C file does not match the guarded source in the strict bundle")
    rows = [r for r in bundle["beta_rows"] if r["dataset"] == "USHCN"]
    expected = [(b, seed) for b in audit.EXPECTED_BETAS for seed in SEEDS]
    if sorted((r["beta"], r["seed"]) for r in rows) != expected:
        raise audit.ArtifactError("Missing, duplicate, or unexpected USHCN coefficient/seed combination")
    for r in rows:
        if (r["model"] != "DTAMI_C" or r["source_tree_sha256"] != gate["to_source_tree_sha256"]
            or r["source_transition_cohort"] != audit.SOURCE_TRANSITION_BETA_COHORT
            or r["run_kind"] != audit.expected_beta_run_kind(r["beta"])):
            raise audit.ArtifactError("Unverified source or run identity for a guarded USHCN result")
    return rows


def forecasting_rows(bundle: dict, guarded_rows: list[dict]) -> list[dict]:
    selected = [
        r for r in bundle["final_rows"]
        if r["dataset"] == "USHCN" and r["model"] != "DTAMI_C"
    ]
    selected.extend(r for r in guarded_rows if r["beta"] == 0.5)
    if {r["model"] for r in selected} != set(MODEL_ORDER):
        raise audit.ArtifactError("Incomplete or unexpected USHCN model panel")

    return selected


def summarize(bundle: dict, selected: list[dict]) -> dict:
    gate = bundle["source_transition_gate"]
    shared = {
        field: audit.uniform_value(selected, field, "USHCN task")
        for field in ("dataset_manifest_sha256", "split_sha256", "dependency_lock_sha256",
                      "hardware", "software", "context_length", "prediction_length",
                      "inference_samples", "timing_protocol", "peak_allocated_memory_unit")
    }
    if (shared["context_length"], shared["prediction_length"], shared["inference_samples"],
        shared["peak_allocated_memory_unit"]) != (150, 3, 112, "bytes"):
        raise audit.ArtifactError("Unexpected USHCN forecasting task, test count, or memory unit")
    shared["hardware"] = json.loads(shared["hardware"])
    shared["software"] = json.loads(shared["software"])

    groups = []
    for model in MODEL_ORDER:
        rows = sorted((r for r in selected if r["model"] == model), key=lambda r: r["seed"])
        expected_seeds = [SEEDS[0]] if model == "LastObservation" else SEEDS
        if [r["seed"] for r in rows] != expected_seeds:
            raise audit.ArtifactError(f"Missing, duplicate, or unexpected seeds for {model}")

        estimates = {}
        for field in METRICS:
            no_training = model == "LastObservation" and field.startswith("training_")
            values = [r[field] for r in rows]
            if no_training:
                if any(value not in (None, "") for value in values):
                    raise audit.ArtifactError(f"Unexpected training measurement for persistence: {field}")
                estimates[field] = None
                continue
            if any(value in (None, "") for value in values):
                raise audit.ArtifactError(f"Missing {field} for {model}")
            divisor = 2 ** 20 if field in MEMORY else 1
            estimates[field] = audit.estimate(value / divisor for value in values)
        groups.append({
            "model": model,
            "display": audit.plain_model_name(model),
            "estimates": estimates,
            "runs": [
                {field: r[field] for field in ("seed", "campaign", "run_kind", "launch_record_id",
                 "source_tree_sha256", "config_sha256", "checkpoint_sha256", "metric_sha256")}
                for r in rows
            ],
        })

    return {
        "dataset": "USHCN",
        "dtami_c_beta": 0.5,
        "dtami_c_model_sha256": gate["corrected_model_sha256"],
        "dtami_c_source_tree_sha256": gate["to_source_tree_sha256"],
        "strict_bundle_sha256": {name: audit.sha256_file(path) for name, path in bundle["files"].items()},
        "protocol": shared,
        "memory_unit": "MiB (2^20 bytes)",
        "time_unit": "ms",
        "estimator": "Arithmetic mean across seeds; sample SD for learned models. Persistence is deterministic.",
        "models": groups,
    }


def rank_styles(values, bold=r"\textbf"):
    """Map the two lowest distinct unrounded values to their LaTeX emphasis."""
    return dict(zip(sorted(set(values))[:2], (bold, r"\underline")))


def ranked_number(value, formatted, styles):
    command = styles.get(value)
    return f"{command}{{{formatted}}}" if command else formatted


def render_table(summary: dict, selected: list[dict], *, dataset: str = "USHCN",
                 label: str = "tab:ushcn-current") -> str:
    models = summary["models"]
    counts = {
        model["model"]: int(audit.uniform_value(
            [row for row in selected if row["model"] == model["model"]],
            "trainable_parameters", model["display"],
        ))
        for model in models
    }
    learned = {model["model"]: model for model in models if model["model"] != "LastObservation"}
    parameter_styles = rank_styles(counts[name] for name in learned)
    metric_styles = {
        field: rank_styles(model["estimates"][field]["mean"] for model in learned.values()
                           if model["estimates"][field] is not None)
        for field in METRICS
    }
    if dataset == "USHCN":
        task = r"USHCN forecasting for the next three timestamps after benchmark time 149.5. Mean squared error (MSE) and mean absolute error (MAE) score the observed test values."
        batch_size = 16
    else:
        task = r"Human Activity forecasting for the next 300\,ms after 3\,s of sensor observations. Mean squared error (MSE) and mean absolute error (MAE) score the observed test coordinates."
        batch_size = 32
    lines = [
        r"\begin{table}[pos=!htbp]", r"\centering", r"\scriptsize",
        r"\caption{" + task + " "
        + r"For learned models, errors are means \(\pm\) sample standard deviations over five seeds. Peak allocated GPU memory (MiB), training time (ms per iteration) and inference time (ms per series) are means across the same runs at batch size "
        + str(batch_size) + r". Parameter counts include all trainable tensors. Last-observation persistence was evaluated once. Dashes mark inapplicable training measures. Bold and underlined values indicate first and second place, respectively.}",
        rf"\label{{{label}}}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrrrrr}", r"\toprule",
        r" & & & & \multicolumn{2}{c}{Peak memory (MiB)} & \multicolumn{2}{c}{Time (ms)} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Model & Parameters & MSE & MAE & Train & Inference & Train/iter. & Infer./series \\", r"\midrule",
    ]
    for model in models:
        name = model["model"]
        count = counts[name]
        parameter_value = ranked_number(count, f"{count:,}", parameter_styles) if name in learned else f"{count:,}"
        cells = [audit.latex_escape(model["display"]), parameter_value]
        for field in METRICS:
            record = model["estimates"][field]
            if record is None:
                cells.append("---")
                continue
            mean = record["mean"]
            accuracy = field in ("MSE", "MAE")
            value = format(mean, ".4f" if accuracy else ".2f")
            if name in learned:
                value = ranked_number(mean, value, metric_styles[field])
            if accuracy and record["n"] > 1:
                value += r" $\pm$ " + f"{record['std']:.4f}"
            cells.append(value)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def render_beta_table(rows: list[dict], gate: dict) -> str:
    fields = (*audit.ACCURACY_METRICS, *audit.BETA_DIAGNOSTIC_METRICS)
    styles = {field: rank_styles((row[field]["mean"] for row in rows), bold=r"\mathbf") for field in fields}
    lines = [
        f"% DTAMI-C model SHA-256: {gate['corrected_model_sha256']}",
        f"% Experiment source tree SHA-256: {gate['to_source_tree_sha256']}",
        r"\begin{table}[pos=!tbp]", r"\centering", r"\small",
        r"\caption{Effect of the Parseval coefficient \(\beta\) on \dtami{} in USHCN forecasting. Mean squared error (MSE) and mean absolute error (MAE) score the observed test values. The basis residual and the relative composition error in Eq.~\eqref{eq:diagnostics} are multiplied by \(10^3\) for display. Each cell gives the mean \(\pm\) sample standard deviation over five seeds and the two-sided 95\% Student-\(t\) confidence interval for the mean. Bold and underlined means indicate the lowest and second-lowest values, respectively.}",
        r"\label{tab:ushcn-current-beta}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"$\beta$ & MSE & MAE & Basis error & Composition defect \\", r"\midrule",
    ]
    for row in rows:
        cells = [f"{row['beta']:.1f}"]
        for field in fields:
            estimate = row[field]
            scale = 1000 if field in audit.BETA_DIAGNOSTIC_METRICS else 1
            fmt = ".3g" if scale == 1000 else ".4f"
            mean, sd, low, high = (format(x * scale, fmt) for x in
                (estimate["mean"], estimate["std"], *estimate["ci95_interval"]))
            mean = ranked_number(estimate["mean"], mean, styles[field])
            cells.append(r"\shortstack[r]{" + "$" + f"{mean} \\pm {sd}$" + r"\\" + f"$[{low}, {high}]$" + "}")
        lines.append(" & ".join(cells) + r" \\[3pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    bundle = audit.load_and_validate_bundle(ROOT / "asoc" / "results")
    guarded_rows = current_beta_rows(bundle, ROOT / "models" / "DTAMI_C.py")
    selected = forecasting_rows(bundle, guarded_rows)
    summary = summarize(bundle, selected)
    beta = audit.build_beta_sensitivity(guarded_rows)
    outputs = {"beta.tex": render_beta_table(beta["rows"], bundle["source_transition_gate"]),
               "forecasting.tex": render_table(summary, selected),
               "forecasting.json": json.dumps(summary, indent=2, allow_nan=False) + "\n"}
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temporary:
        for name, contents in outputs.items():
            (Path(temporary) / name).write_text(contents, encoding="utf-8")
        for name in outputs:
            (Path(temporary) / name).replace(OUT / name)
    print(f"Generated the USHCN forecasting and coefficient-sensitivity tables in {OUT}")


if __name__ == "__main__":
    main()

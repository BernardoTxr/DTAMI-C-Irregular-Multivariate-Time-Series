"""Write the native LaTeX bubble plot's coordinates from audited forecasting measurements."""

import json
import math
from pathlib import Path


METHODS = {
    "APN": "apn", "DTAMI_C": "dtami", "GRU_D": "grud", "HyperIMTS": "hyper",
    "Latent_ODE": "ode", "mTAN": "mtan", "tPatchGNN": "tpatch", "Warpformer": "warp",
}


def write_efficiency_chart(outdir, summary_path, study="ushcn_efficiency"):
    """Export the two memory radii on the same square-root scale (TeX points)."""
    summary = json.loads(Path(summary_path).read_text())
    datasets = {"ushcn_efficiency": "USHCN", "human_activity_efficiency": "HumanActivity"}
    if study not in datasets or summary["dataset"] != datasets[study]:
        raise ValueError(f"{study} received measurements for {summary['dataset']}")
    records = summary["models"]
    by_name = {model["model"]: model for model in records}
    if set(by_name) != set(METHODS) or len(records) != len(METHODS):
        raise ValueError("Expected the eight trained forecasting methods.")
    radius_per_sqrt_mib = .36
    points = []
    for model, tag in METHODS.items():
        row = by_name[model]
        count = row["trainable_parameters"]
        estimates = row["estimates"]
        mse, train, infer = (estimates[k]["mean"] for k in (
            "MSE", "training_peak_allocated_memory", "inference_peak_allocated_memory"))
        if not isinstance(count, int) or count <= 0 or not all(math.isfinite(v) and v > 0 for v in (mse, train, infer)):
            raise ValueError(f"{model} has invalid trainable-count, MSE or memory data")
        style = "focal" if model == "DTAMI_C" else "other"
        train_radius = radius_per_sqrt_mib * math.sqrt(train)
        infer_radius = radius_per_sqrt_mib * math.sqrt(infer)
        command = (rf"\forecastbubble{{{tag}}}{{{count}}}{{{mse:.12g}}}"
                   rf"{{{train_radius:.7f}}}{{{infer_radius:.7f}}}{{{style}}}")
        points.append((train, command))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # Draw the largest training allocations behind smaller neighbors.
    points.sort(reverse=True)
    (outdir / f"{study}_points.tex").write_text("\n".join(line for _, line in points) + "\n")
    sizes = [25, 100, 400]
    symbols = [rf"\forecastkey{{{mem}}}{{{radius_per_sqrt_mib * math.sqrt(mem):.7f}}}" for mem in sizes]
    (outdir / f"{study}_sizes.tex").write_text(r"\hspace{9pt}".join(symbols) + "\n")

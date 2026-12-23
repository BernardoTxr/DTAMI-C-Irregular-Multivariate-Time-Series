"""Re-score the verified PhysioNet predictions by the target's position in each stay."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .data import DIM, load_cohort
from .reference import RESULTS, ROOT
from .report import atomic_text, verified


def score_groups(fits):
    benchmark = verified(fits)
    if benchmark is None:
        raise ValueError("The five completed DTAMI-C fits are required.")

    cohort = load_cohort()
    batch = cohort.splits["test"].numpy()
    context = cohort.eval_masks("test").numpy()
    times = batch[:, :, -1]
    measured = batch[:, :, DIM:2 * DIM].astype(bool)
    stay, timestamp, channel = np.nonzero(measured & ~context[:, :, None])
    target = batch[stay, timestamp, channel]

    first = np.min(times, where=context, initial=np.inf, axis=1)
    last = np.max(times, where=context, initial=-np.inf, axis=1)
    if not np.all(np.isfinite(first[stay])):
        raise ValueError("At least one scored stay lacks context.")
    query = times[stay, timestamp]
    interior = (first[stay] < query) & (query < last[stay])
    boundary = (query < first[stay]) | (last[stay] < query)
    if not np.all(interior ^ boundary) or target.size != benchmark["test_count"]:
        raise ValueError("The target groups must partition the official scoring mask.")

    groups = {"Both sides": interior, "One side": boundary,
              "All targets": np.ones_like(interior)}
    rows = {name: {"count": int(mask.sum()), "per_seed": []} for name, mask in groups.items()}
    for record in benchmark["per_seed"]:
        with np.load(fits / str(record["seed"]) / "predictions.npz", allow_pickle=False) as archive:
            residual = (archive["pred"] - target).astype(np.float64)
        for name, mask in groups.items():
            error = residual[mask]
            rows[name]["per_seed"].append({"seed": record["seed"],
                                          "mae": float(abs(error).mean()),
                                          "mse": float(np.square(error).mean())})
        for metric in ("mae", "mse"):
            pooled = rows["All targets"]["per_seed"][-1][metric]
            weighted = sum(rows[name]["count"] * rows[name]["per_seed"][-1][metric]
                           for name in ("Both sides", "One side")) / target.size
            np.testing.assert_allclose([pooled, weighted], record[metric], rtol=1e-10, atol=1e-12)

    for row in rows.values():
        for metric in ("mae", "mse"):
            values = [fit[metric] for fit in row["per_seed"]]
            row[metric] = {"mean": mean(values), "sample_sd": stdev(values)}
    return rows


def manuscript(rows):
    fraction = 100 * rows["Both sides"]["count"] / rows["All targets"]["count"]
    lines = [
        r"\section{PhysioNet interpolation by target position}",
        r"\label{app:physionet-context}",
        r"We grouped each withheld measurement by its timestamp relative to the visible timestamps in the same stay. "
        r"An interior target has visible timestamps both before and after it. An observation in any channel provides context at its timestamp. "
        r"A boundary target precedes the first visible timestamp or follows the last. "
        r"Both groups use the same five fitted models and the fixed masks of Section~\ref{sec:interpolation}. Table~\ref{tab:physionet-context} reports the errors by target position.",
        "",
        r"\begin{table}[pos=!htbp]",
        r"\centering\small",
        r"\caption{PhysioNet test errors by the position of each withheld target relative to the visible timestamps in its stay. Each withheld scalar contributes once. Mean absolute error (MAE) and mean squared error (MSE) are reported as means \(\pm\) sample standard deviations across five \dtami{} fits with the same test mask.}",
        r"\label{tab:physionet-context}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Visible timestamps & Scored measurements & MAE & MSE \\", r"\midrule",
    ]
    for name, row in rows.items():
        if name == "All targets":
            lines.append(r"\midrule")
        scores = [f"{row[key]['mean']:.4f} $\\pm$ {row[key]['sample_sd']:.4f}"
                  for key in ("mae", "mse")]
        lines.append(f"{name} & {row['count']:,} & " + " & ".join(scores) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
        f"Interior targets account for {fraction:.1f}\\% of the scored measurements. "
        r"The mean errors were higher at boundary targets. "
        r"The groups contain different measurements, so their error difference also reflects which targets fall near a boundary. "
        r"The pooled scores reproduce the \dtami{} row in Table~\ref{tab:shukla-physionet}. "
        r"The nine comparator rows in that table are the pooled scores reported by \citet{shukla2022hetvae}.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=ROOT / "storage/shukla_physionet/full")
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    rows = score_groups(args.fits)
    tex = manuscript(rows)
    atomic_text(RESULTS / "by_target_position.json", json.dumps(rows, indent=2, allow_nan=False) + "\n")
    atomic_text(RESULTS / "appendix_physionet.tex", tex)
    if args.paper_dir:
        atomic_text(args.paper_dir / "generated/appendix_physionet.tex", tex)

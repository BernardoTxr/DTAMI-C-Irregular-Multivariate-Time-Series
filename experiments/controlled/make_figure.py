"""Create the ASOC controlled-results figure from machine-readable outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = ("last_observation", "dtami_c", "gru", "gru_time", "ode_rnn")
MODEL_LABELS = {
    "last_observation": "Last observation",
    "dtami_c": "DTAMI-C",
    "gru": "GRU",
    "gru_time": "GRU + time encoding",
    "ode_rnn": "ODE-RNN",
}
COLORS = {
    "last_observation": "#777777",
    "dtami_c": "#0072B2",
    "gru": "#D55E00",
    "gru_time": "#E69F00",
    "ode_rnn": "#CC79A7",
}


def paper_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=HERE / "results" / "frozen" / "main_results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "figures" / "controlled_results.pdf",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    payload = json.loads(args.results.read_text())
    if payload.get("quick") or payload.get("settings", {}).get("quick"):
        raise ValueError("refusing to make a publication figure from a quick run")

    summary = {row["model"]: row for row in payload["summary"]}
    missing = set(ORDER) - set(summary)
    if missing:
        raise ValueError(f"results are missing required models: {sorted(missing)}")
    spectral_runs = [
        row["spectral_recovery"]
        for row in payload["runs"]
        if row["model"] == "dtami_c"
    ]
    initial_runs = [
        row["initial_spectral_recovery"]
        for row in payload["runs"]
        if row["model"] == "dtami_c"
    ]
    if not spectral_runs or len(spectral_runs) != len(initial_runs):
        raise ValueError("DTAMI-C spectral diagnostics are incomplete")

    paper_style()
    x = np.arange(len(ORDER))
    means = np.asarray([summary[name]["mse_mean"] for name in ORDER])
    standard_deviations = np.asarray(
        [summary[name]["mse_std"] for name in ORDER]
    )

    figure, axes = plt.subplots(1, 2, figsize=(7.3, 2.65))
    axes[0].bar(
        x,
        means,
        yerr=standard_deviations,
        color=[COLORS[name] for name in ORDER],
        capsize=3,
        width=0.72,
    )
    axes[0].set_xticks(
        x,
        [MODEL_LABELS[name] for name in ORDER],
        rotation=18,
        ha="right",
    )
    axes[0].set_ylabel("Test MSE")
    axes[0].set_title("In-distribution interpolation")
    axes[0].grid(axis="x", visible=False)

    true_frequencies = np.asarray(
        spectral_runs[0]["true_frequencies"], dtype=float
    )
    matched = np.asarray(
        [row["matched_frequencies"] for row in spectral_runs], dtype=float
    )
    matched_mean = matched.mean(axis=0)
    matched_std = matched.std(axis=0, ddof=1)
    initial = np.asarray(
        [row["matched_frequencies"] for row in initial_runs], dtype=float
    )
    initial_mean = initial.mean(axis=0)
    initial_std = initial.std(axis=0, ddof=1)
    lower = min(
        true_frequencies.min(),
        matched_mean.min() - matched_std.max(),
        initial_mean.min() - initial_std.max(),
    ) - 0.25
    upper = max(
        true_frequencies.max(),
        matched_mean.max() + matched_std.max(),
        initial_mean.max() + initial_std.max(),
    ) + 0.25
    axes[1].plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="0.55",
        linewidth=1,
    )
    axes[1].errorbar(
        true_frequencies,
        matched_mean,
        yerr=matched_std,
        fmt="o",
        color=COLORS["dtami_c"],
        capsize=3,
        markersize=5,
        label="After training",
    )
    axes[1].errorbar(
        true_frequencies,
        initial_mean,
        yerr=initial_std,
        fmt="s",
        markerfacecolor="white",
        color="0.4",
        capsize=3,
        markersize=4.5,
        label="Initialization",
    )
    axes[1].set_xlim(lower, upper)
    axes[1].set_ylim(lower, upper)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_xlabel("Simulator frequency\n(cycles per time unit)")
    axes[1].set_ylabel("Matched learned frequency")
    axes[1].set_title("Frequency diagnostic")
    axes[1].legend(frameon=False, fontsize=7)

    figure.tight_layout(w_pad=2.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output)
    png_output = args.output.with_suffix(".png")
    figure.savefig(png_output)
    plt.close(figure)
    print(f"wrote {args.output}")
    print(f"wrote {png_output}")


if __name__ == "__main__":
    main()

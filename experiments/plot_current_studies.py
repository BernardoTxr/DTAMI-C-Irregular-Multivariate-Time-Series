"""Export numerical data and native LaTeX artwork for the manuscript."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from figure_layout.build_figure_pdfs import FIGURES, build_figure_pdfs
from figure_layout.forecast_efficiency import write_efficiency_chart
from figure_layout.waveform_data import write_waveform_data

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def signed_modes(results):
    """Align the initial and fitted values by native parameter, then match the sources."""
    import torch

    summary = read(results.parent / "summary.json")
    truth_f = np.array(summary["frequency_truth"])
    truth_rho = -np.array(summary["decay_truth"])
    rows = []
    for seed in summary["seeds"]:
        fit = read(results / f"seed_{seed}.json")
        weights = results / f"seed_{seed}.pt"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != fit["checkpoint_sha256"]:
            raise ValueError(f"{seed} checkpoint differs from the evaluated fit")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        initial = read(results / f"seed_{seed}_fit.json")["initialization"]["theta_rad_per_time"]
        theta0 = np.abs(initial) / (2 * np.pi)
        theta = state["theta"].double().abs().numpy() / (2 * np.pi)
        rho = state["log_radius"].double().numpy()
        modes = sorted(fit["modes"], key=lambda mode: mode["true_frequency"])
        native = [m["native_mode"] for m in modes]
        if sorted(native) != list(range(len(truth_f))):
            raise ValueError(f"{seed} has incomplete native mode indices")
        np.testing.assert_allclose([m["true_frequency"] for m in modes], truth_f, rtol=0, atol=1e-6)
        np.testing.assert_allclose([m["true_decay"] for m in modes], -truth_rho, rtol=0, atol=1e-6)
        np.testing.assert_allclose([m["fitted_frequency"] for m in modes], theta[native], rtol=0, atol=1e-6)
        np.testing.assert_allclose([m["fitted_decay"] for m in modes], -rho[native], rtol=0, atol=1e-6)
        np.testing.assert_allclose([m["initial_frequency"] for m in modes], theta0[native], rtol=0, atol=1e-6)
        rho0 = [-m["initial_decay"] for m in modes]
        rows.append((seed, list(zip(theta0[native], theta[native])), list(zip(rho0, rho[native]))))
    return truth_f, truth_rho, rows


def parameter_table(path, truth, rows, pair_column):
    # The manuscript supplies the subcaption and type size. Flexible intercolumn
    # glue lets the same booktabs table use the width of its enclosing subpanel.
    lines = [r"\begingroup", r"\setlength{\tabcolsep}{0pt}",
             r"\renewcommand{\arraystretch}{1.13}",
             r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}rrr@{}}",
             r"\toprule"]
    columns = [fr"\multicolumn{{1}}{{c}}{{\({target:.3f}\)}}" for target in truth]
    lines.append("Seed & " + " & ".join(columns) + r" \\")
    lines.append(r"\midrule")
    for row in rows:
        pairs = [fr"\({{{initial:.3f}}}\,{{\to}}\,{{{fitted:.3f}}}\)" for initial, fitted in row[pair_column]]
        lines.append(str(row[0]) + " & " + " & ".join(pairs) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\endgroup"])
    path.write_text("\n".join(lines)+"\n")


def signal_study(outdir):
    base = HERE / "signal_recovery"
    results = base / "signed_latent/results/original"
    lo, hi = read(base / "protocol.json")["time_windows"][1]
    write_waveform_data(outdir, results, lo, hi)
    truth_f, truth_rho, rows = signed_modes(results)
    parameter_table(outdir / "signal_recovery_frequencies.tex", truth_f, rows, 1)
    parameter_table(outdir / "signal_recovery_rates.tex", truth_rho, rows, 2)


def mse_cell(mean, sd):
    def tex_number(value):
        s = f"{value:#.3g}"
        if "e" in s:
            coeff, exponent = s.split("e")
            return rf"{coeff}\mathbin{{\times}}10^{{{int(exponent)}}}"
        return s

    values = tex_number(mean)
    if sd is not None:
        values += r" \pm " + tex_number(sd)
    return rf"\({values}\)"


def spring_chain_study(outdir):
    summary = read(HERE / "extrapolation/spring_chain/results/benchmark_summary.json")
    methods = summary["methods"]
    keys = ["dtami", "gru", "ode", "tpatchgnn", "apn", "oracle_floor"]
    leads = summary["lead_times"]
    series = np.column_stack([leads] + [methods[k]["lead_mse"] for k in keys])
    if series.shape != (128, 7) or not np.isfinite(series).all() or np.min(series[:, 1:]) <= 0:
        raise ValueError("Invalid lead-profile data")
    np.savetxt(outdir / "spring_chain_leads.dat", series, fmt="%.12g",
               header="lead " + " ".join(keys), comments="")
    labels = {"dtami": "DTAMI-C", "gru": "Time-aware GRU", "ode": "ODE-RNN", "tpatchgnn": "t-PatchGNN",
              "apn": "APN", "zero": "Zero", "persistence": "Persistence",
              "oracle_realized": "Oracle prediction", "oracle_floor": "Oracle expected floor"}
    body = [r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}rrr@{}}", r"\toprule",
            r"Forecast & \((0,1]\) & \((1,2]\) & \((2,4]\) \\", r"\midrule"]
    for key, name in labels.items():
        if key in {"zero", "oracle_realized"}:
            body.append(r"\midrule")
        scores = methods[key]
        deviations = scores["band_sd"] if scores["band_sd"] is not None else (None,) * 3
        cells = [mse_cell(mean, sd) for mean, sd in zip(scores["band_mse"], deviations, strict=True)]
        body.append(" & ".join([name, *cells]) + r" \\")
    body.extend([r"\bottomrule", r"\end{tabular*}"])
    (outdir / "spring_chain_mse.tex").write_text("\n".join(body) + "\n")



def ushcn_horizon_study(outdir):
    results = HERE / "ushcn_horizon/results"
    summary = read(results / "summary.json")
    coverage = read(results / "coverage.json")
    models = summary["models"]
    horizons = summary["horizons"]
    ranks = np.arange(1, max(horizons) + 1)
    plot_methods = ["DTAMI_C", "GRU_D", "tPatchGNN", "APN", "LastObservation"]
    profiles = np.column_stack([ranks, *(models[m]["rank_mse_mean"] for m in plot_methods)])
    if not np.isfinite(profiles).all() or np.any(profiles[:, 1:] < 0):
        raise ValueError("The USHCN horizon profiles contain invalid MSEs")
    np.savetxt(outdir / "ushcn_horizon_ranks.dat", profiles, fmt="%.12g",
               header="rank dtami grud tpatch apn persistence", comments="")

    labels = {"DTAMI_C": "DTAMI-C", "GRU_D": "GRU-D", "mTAN": "mTAN",
              "Warpformer": "Warpformer", "tPatchGNN": "t-PatchGNN", "HyperIMTS": "HyperIMTS",
              "Latent_ODE": "Latent ODE", "APN": "APN", "LastObservation": "Persistence"}
    if set(models) - labels.keys():
        raise ValueError("Missing typeset method label")
    coverage_rows = [coverage["cumulative"][str(h)] for h in horizons]
    counts = [r["observed_entries"] for r in coverage_rows]
    medians = [r["elapsed_at_last_rank"]["median"] for r in coverage_rows]
    body = [r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}" + "r" * len(horizons) + "@{}}",
            r"\toprule", "Future timestamps & " + " & ".join(map(str, horizons)) + r" \\",
            r"\midrule", "Median elapsed time to last target & " + " & ".join(f"{n:.1f}" for n in medians) + r" \\",
            "Observed values scored & " + " & ".join(f"{n:,}" for n in counts) + r" \\", r"\midrule"]
    for metric, title in [("mse", "Mean squared error"), ("mae", "Mean absolute error")]:
        if metric == "mae":
            body.append(r"\midrule")
        body.append(r"\multicolumn{" + str(len(horizons) + 1) + r"}{@{}l}{\emph{" + title + r"}} \\")
        for key, name in labels.items():
            if key not in models:
                continue
            cells = []
            for horizon, count in zip(horizons, counts, strict=True):
                score = models[key]["cumulative"][str(horizon)]
                if score["n_observed"] != count:
                    raise ValueError(f"{name} has a different number of targets at H={horizon}")
                cell = f"{score[metric + '_mean']:.3f}"
                if key != "LastObservation":
                    cell += rf" \pm {score[metric + '_sd']:.3f}"
                cells.append(r"\(" + cell + r"\)")
            body.append(" & ".join([name, *cells]) + r" \\")
    body.extend([r"\bottomrule", r"\end{tabular*}"])
    (outdir / "ushcn_horizon_scores.tex").write_text("\n".join(body) + "\n")


def ushcn_efficiency_study(outdir):
    write_efficiency_chart(outdir, HERE / "ushcn_efficiency/summary.json")


def human_activity_efficiency_study(outdir):
    write_efficiency_chart(outdir, HERE / "human_activity_forecasting/summary.json", "human_activity_efficiency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--study", choices=("all", *FIGURES, "ushcn_horizon", "extrapolation"), default="all")
    parser.add_argument("--panels-only", action="store_true", help="Export the data and LaTeX without compiling PDFs.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    studies = {"signal_recovery": signal_study, "ushcn_efficiency": ushcn_efficiency_study,
               "human_activity_efficiency": human_activity_efficiency_study,
               "ushcn_horizon": ushcn_horizon_study,
               "extrapolation": spring_chain_study}
    figures = FIGURES if args.study == "all" else [args.study]
    for name in figures:
        studies[name](args.output_dir)
    build_figure_pdfs(args.output_dir, figures, compile_pdfs=not args.panels_only)


if __name__ == "__main__":
    main()

"""Generate the P12 LaTeX tables from verified full-test results."""
import argparse
import json
from pathlib import Path

GAPS = ("2", "4", "8")
NAMES = {"linear": "Linear interpolation", "mtan": "mTAN", "grafiti": "GraFITi", "dtami_c": "DTAMI-C"}
SEEDS = list(range(2024, 2029))


def ranked(values, display, *, pending=()):
    order = sorted(set(v for k, v in values.items() if k != "linear" and v is not None))
    result = {}
    for key, value in values.items():
        if value is None:
            result[key] = "-" if key in pending else r"\textemdash"
            continue
        cell = display(key, value)
        if key != "linear" and value in order[:2]:
            command = "textbf" if value == order[0] else "underline"
            cell = "\\" + command + "{" + cell + "}"
        result[key] = cell
    return result


def read_summary(path, *, interim=False):
    """Keep structural counts available even while a method's five fits are pending."""
    summary = json.loads(path.read_text())
    fits = path.parent / "fits"
    if not interim or not fits.is_dir():
        return summary
    counts = {}
    for name, seeds in summary.get("pending", {}).items():
        for seed in seeds:
            fit = json.loads((fits / name / str(seed) / "fit.json").read_text())
            n = fit["trainable_parameters"]
            if fit["name"] != name or fit["seed"] != seed or not isinstance(n, int) or n < 0:
                raise ValueError(f"Invalid parameter count source for {name}, seed {seed}")
            if counts.setdefault(name, n) != n:
                raise ValueError(f"Parameter count changed across fits for {name}")
    summary["pending_parameters"] = counts
    return summary


def make_tables(summary, reference_only=False, *, interim=False):
    if summary["protocol"] != "publication":
        raise ValueError("The paper requires the full P12 evaluation protocol.")
    rows = {r["name"]: r for r in summary["methods"] if r["complete"]}
    keys = ["linear"] if reference_only else list(NAMES)
    missing = [k for k in keys if k not in rows]
    if missing and (not interim or "linear" in missing):
        raise ValueError(f"Missing completed full-test results for {missing[0]}")
    for k in keys:
        if k not in rows:
            continue
        expected = [] if k == "linear" else SEEDS
        if sorted(rows[k]["seeds"]) != expected:
            raise ValueError(f"Unexpected seeds for {k}")
    audit = summary["source"]["splits"]["test"]["by_gap_hours"]
    for g in GAPS:
        for k in keys:
            if k not in rows:
                continue
            row = rows[k]["by_gap"][g]
            if (row["eligible_stays"], row["observed_targets"]) != (audit[g]["eligible_stays"], audit[g]["scored_observations"]):
                raise ValueError(f"Inconsistent test coverage for {k}, {g} h")
            for m in ["mse", "mae"]:
                if row[m]["n"] != (1 if k == "linear" else 5):
                    raise ValueError(f"Incomplete {m} for {k}, {g} h")

    def accuracy(k, g, m):
        item = rows[k]["by_gap"][g][m]
        label = f"{item['mean']:.4f}"
        if k != "linear":
            label += r" $\pm$ " + f"{item['sd']:.4f}"
        return label

    endrow = r" \\"
    out = [r"\begin{table}[pos=!htbp]", r"\centering", r"\small"]
    if reference_only:
        out += [r"\caption{Linear interpolation of five vital signs on held-out P12 stays. Errors pool measured, bracketed targets after training-set standardization.}",
                r"\label{tab:p12-gaps}", r"\begin{tabular}{rrrrr}", r"\toprule",
                r"Gap (h) & Stays & Targets & MSE & MAE" + endrow, r"\midrule"]
        for g in GAPS:
            info = audit[g]
            out.append(" & ".join([g, f"{info['eligible_stays']:,}", f"{info['scored_observations']:,}",
                                   accuracy("linear", g, "mse"), accuracy("linear", g, "mae")]) + endrow)
    else:
        interim_note = " A hyphen indicates a pending five-fit result. Ranks are provisional." if missing else ""
        out += [r"\caption{Two-sided interpolation on P12. Errors pool measured, bracketed targets. Learned methods report the mean and sample SD over five fits." + interim_note + "}",
                r"\label{tab:p12-gaps}", r"\setlength{\tabcolsep}{3.5pt}", r"\scriptsize",
                r"\begin{tabular}{lrrrrrr}", r"\toprule",
                r" & \multicolumn{2}{c}{2 h} & \multicolumn{2}{c}{4 h} & \multicolumn{2}{c}{8 h}" + endrow,
                r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
                "Method & MSE & MAE & MSE & MAE & MSE & MAE" + endrow, r"\midrule"]
        columns = []
        for g in GAPS:
            for m in ("mse", "mae"):
                values = {k: rows[k]["by_gap"][g][m]["mean"] if k in rows else None for k in keys}
                columns.append(ranked(values, lambda k, v: accuracy(k, g, m), pending=missing))
        for k in keys:
            out.append(" & ".join([NAMES[k]] + [col[k] for col in columns]) + endrow)
    close = [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out += close
    if not reference_only:
        out += ["", r"\begin{table}[pos=!htbp]", r"\centering", r"\small",
                r"\caption{Trainable parameters and mean peak GPU allocation during two-sided P12 interpolation. Inference time is measured per stay and gap." + interim_note + "}",
                r"\label{tab:p12-resources}", r"\begin{tabular}{lrrrr}", r"\toprule",
                "Method & Parameters & Train (MiB) & Infer (MiB) & Infer (ms)" + endrow, r"\midrule"]
        pending_counts = summary.get("pending_parameters", {})
        parameters = {k: rows[k]["trainable_parameters"] if k in rows else pending_counts.get(k)
                      for k in keys}
        columns = [ranked(parameters, lambda k, v: f"{v:,}", pending=missing)]
        for m in ("peak_training_mib", "peak_inference_mib", "inference_ms_per_window"):
            values = {k: rows[k]["resources"][m]["mean"] if k in rows else None for k in keys}
            if any(values[k] is None for k in keys if k in rows and k != "linear"):
                raise ValueError(f"Missing learned-model resource measure {m}")
            columns.append(ranked(values, lambda k, v: f"{v:.2f}", pending=missing))
        for k in keys:
            out.append(" & ".join([NAMES[k]] + [col[k] for col in columns]) + endrow)
        out += close
    if reference_only:
        description = (
            f"Linear interpolation yielded a standardized MSE of {accuracy('linear','2','mse')} "
            f"for 2-hour gaps and {accuracy('linear','8','mse')} for 8-hour gaps "
            r"(Table~\ref{tab:p12-gaps}). The five-seed learned-model comparison is in progress."
        )
    elif "dtami_c" in rows:
        row = rows["dtami_c"]
        mse_2 = row["by_gap"]["2"]["mse"]["mean"]
        mse_8 = row["by_gap"]["8"]["mse"]["mean"]
        train = row["resources"]["peak_training_mib"]["mean"]
        inference = row["resources"]["peak_inference_mib"]["mean"]
        description = (
            r"\dtami{} achieved mean standardized MSEs of "
            f"{mse_2:.4f} for 2-hour gaps and {mse_8:.4f} for 8-hour gaps "
            r"(Table~\ref{tab:p12-gaps}). Its mean peak GPU allocation was "
            f"{train:.2f}\\,MiB during training and {inference:.2f}\\,MiB during inference "
            r"(Table~\ref{tab:p12-resources})."
        )
    else:
        description = r"Tables~\ref{tab:p12-gaps} and~\ref{tab:p12-resources} report the completed measurements."
    if missing:
        labels = ", ".join(NAMES[k] for k in missing)
        description += f" Five-fit estimates are pending for {labels}."
    return description + "\n\n" + "\n".join(out) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path)
    cli.add_argument("output", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--reference-only", action="store_true", help="Render the completed linear reference only.")
    mode.add_argument("--interim", action="store_true", help="Use hyphens until each learned method has all five fits.")
    args = cli.parse_args()
    summary = read_summary(args.summary, interim=args.interim)
    args.output.write_text(make_tables(summary, args.reference_only, interim=args.interim))

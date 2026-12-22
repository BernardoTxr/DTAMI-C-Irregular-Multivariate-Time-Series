"""Generate the manuscript appendix from the signed-latent fits and the guarded USHCN runs."""
import argparse
import csv
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from export_mode_table import export

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "asoc"))
import current_ushcn_forecasting as ushcn


def mode_table():
    # The exporter verifies each selected checkpoint and its native frequency/radial-rate pair.
    with export(HERE / "results").open(newline="") as stream:
        modes = list(csv.DictReader(stream))
    keys = [(int(r["training_seed"]), int(r["native_mode_zero_based"])) for r in modes]
    if sorted(keys) != [(s, k) for s in ushcn.SEEDS for k in range(3)]:
        raise ValueError("Expected three distinct spectral blocks for each of the five seeds.")
    lines = [r"""\begin{table}[pos=!htbp]
\centering
\small
\caption{Generating, initial and fitted mode parameters for the signal in Section~\ref{sec:controlled_results}. Frequency is in cycles per unit time. The signed forward radial rate $\rho$ is in inverse time units. Modes are matched in order of increasing fitted frequency. Initial and fitted values on a row refer to the same learned block.}
\label{tab:app-modes}
\begin{tabular}{@{}rrrrrrrr@{}}
\toprule
 & & \multicolumn{3}{c}{Frequency $|\theta|/(2\pi)$} & \multicolumn{3}{c}{Radial rate $\rho$} \\
\cmidrule(lr){3-5}\cmidrule(l){6-8}
Seed & Mode & Generating & Initial & Fitted & Generating & Initial & Fitted \\
\midrule"""]
    fields = ("true_frequency", "initial_frequency", "fitted_frequency",
              "true_forward_rho", "initial_forward_rho", "fitted_forward_rho")
    for seed in ushcn.SEEDS:
        if seed != ushcn.SEEDS[0]:
            lines.append(r"\addlinespace[2pt]")
        ordered = sorted((m for m in modes if int(m["training_seed"]) == seed),
                         key=lambda m: float(m["fitted_frequency"]))
        for rank, mode in enumerate(ordered, start=1):
            cells = [str(seed) if rank == 1 else "", str(rank)]
            cells.extend("$" + format(float(mode[field]), ".3f") + "$" for field in fields)
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def beta_table():
    bundle = ushcn.audit.load_and_validate_bundle(ROOT / "asoc" / "results")
    rows = ushcn.current_beta_rows(bundle, ROOT / "models" / "DTAMI_C.py")
    by_seed_beta = {(r["seed"], r["beta"]): r for r in rows}
    lines = [r"""\begin{table}[pos=!htbp]
\centering
\small
\caption{USHCN test MSE and relative composition error for each training seed. Column headers within each metric give the Parseval coefficient $\beta$. The composition error uses $a=0.37$ and $b=0.61$ in Eq.~\eqref{eq:diagnostics}. Bold and underlined entries indicate the two lowest values of each metric within a seed.}
\label{tab:app-beta}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}rrrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{Forecast MSE} & \multicolumn{4}{c}{$10^3 E_{\mathrm{comp}}$} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Seed & 0.0 & 0.1 & 0.5 & 1.0 & 0.0 & 0.1 & 0.5 & 1.0 \\
\midrule"""]
    for seed in ushcn.SEEDS:
        cells = [str(seed)]
        for field, scale, precision in (("MSE", 1, ".4f"), ("normalized_composition_defect", 1000, ".3g")):
            values = [by_seed_beta[seed, beta][field] * scale for beta in ushcn.audit.EXPECTED_BETAS]
            styles = ushcn.rank_styles(values, bold=r"\mathbf")
            for value in values:
                cells.append("$" + ushcn.ranked_number(value, format(value, precision), styles) + "$")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "appendix_recovery.tex")
    output = parser.parse_args().output
    sections = [
        r"""\section{Learned spectral modes and basis regularization}
\label{app:recovery}
Table~\ref{tab:app-modes} gives the mode parameters underlying Fig.~\ref{fig:current-signal}. The mode with generating rate $-0.150$ had fitted rates between $-0.356$ and $-0.170$ across the five seeds, all corresponding to faster decay than the generating signal.""",
        mode_table(),
        r"""Table~\ref{tab:app-beta} separates the individual fits summarized in Table~\ref{tab:ushcn-current-beta}. At $\beta=0.5$, the relative composition error ranged from $4.71\times10^{-5}$ to $5.08\times10^{-5}$. At $\beta=0.1$ it ranged from $4.69\times10^{-5}$ to $2.18\times10^{-3}$, although this coefficient gave the lowest mean forecast MSE.""",
        beta_table(),
        r"\FloatBarrier",
    ]
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as tmp:
        tmp.write("\n\n".join(sections) + "\n")
    Path(tmp.name).replace(output)


if __name__ == "__main__":
    main()

"""Generate the manuscript appendix from the guarded USHCN runs."""
import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "asoc"))
import current_ushcn_forecasting as ushcn


def seed_table(rows):
    by_seed_beta = {(r["seed"], r["beta"]): r for r in rows}
    lines = [r"""\begin{table}[pos=!htbp]
\centering
\small
\caption{USHCN sensitivity to the Parseval coefficient \(\beta\) by training seed. MSE is mean squared test error over observed targets. \(E_{\mathrm{comp}}\) is the relative composition error in Eq.~\eqref{eq:diagnostics}, evaluated with \(a=0.37\) and \(b=0.61\) in normalized time and multiplied by \(10^3\) for display. Bold and underlined values mark the lowest and second-lowest values of each metric within a seed.}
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
    bundle = ushcn.audit.load_and_validate_bundle(ROOT / "asoc" / "results")
    rows = ushcn.current_beta_rows(bundle, ROOT / "models" / "DTAMI_C.py")
    summary = ushcn.audit.build_beta_sensitivity(rows)
    aggregate = ushcn.render_beta_table(summary["rows"], bundle["source_transition_gate"])
    sections = [
        r"""\section{Basis regularization on USHCN}
\label{app:recovery}
\label{sec:regularization}
We varied the strength of the Parseval correction to measure its effect on forecast error and on the agreement between one time advance and two successive advances over the same interval. We used the USHCN forecasting task in Section~\ref{sec:forecasting} and trained five seeds (2024--2028) at each \(\beta\in\{0,0.1,0.5,1.0\}\), keeping the spectral-norm cap active throughout. We measured the basis residual and relative composition error in Eq.~\eqref{eq:diagnostics}, using intervals \(a=0.37\) and \(b=0.61\) in normalized time.""",
        r"""Table~\ref{tab:ushcn-current-beta} summarizes the 20 fits. The mean relative composition error fell from 0.0816 at \(\beta=0\) to \(4.87\times10^{-5}\) at \(\beta=0.5\), which also yielded the smallest mean basis residual. Forecast MSE and MAE were lowest at \(\beta=0.1\) (0.1796 and 0.2864, respectively).""",
        aggregate.rstrip(),
        r"""Table~\ref{tab:app-beta} gives the forecast MSE and relative composition error for each seed. At \(\beta=0.5\), the relative composition error ranged from \(4.71\times10^{-5}\) to \(5.08\times10^{-5}\). At \(\beta=0.1\), it ranged from \(4.69\times10^{-5}\) to \(2.18\times10^{-3}\).""",
        seed_table(rows),
    ]
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as tmp:
        tmp.write("\n\n".join(sections) + "\n")
    Path(tmp.name).replace(output)


if __name__ == "__main__":
    main()

"""Typeset the same panel layouts used in the CAS manuscript as standalone artwork."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile


LAYOUT = Path(__file__).resolve().parent
FIGURES = ("signal_recovery", "ushcn_efficiency", "human_activity_efficiency")
# CAS single-column text measure, also used for the editable numerical panels.
TEX_DOCUMENT = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\IfFileExists{stix.sty}{\usepackage{stix}}{}
\IfFileExists{t1lmss.fd}{\renewcommand{\sfdefault}{lmss}}{}
\usepackage{graphicx,booktabs,pgfplots}
\pgfplotsset{compat=1.18}
\input{study_panel_style.tex}
\renewcommand{\studyfigdir}{.}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\pdfinfoomitdate=1
\pdftrailerid{}
\begin{document}
\setbox0=\hbox{\begin{minipage}{468.3324pt}
\input{FIGURE_panels.tex}
\end{minipage}}
\pdfhorigin=3pt
\pdfvorigin=3pt
\pdfpagewidth=\dimexpr\wd0+6pt\relax
\pdfpageheight=\dimexpr\ht0+\dp0+6pt\relax
\shipout\vbox{\offinterlineskip\box0}
\end{document}
"""


def build_figure_pdfs(outdir: Path, figures=FIGURES, *, compile_pdfs=True) -> None:
    outdir = Path(outdir).resolve()
    sources = ["study_panel_style.tex", *(f"{fig}_panels.tex" for fig in figures)]
    if any(fig.endswith("_efficiency") for fig in figures):
        sources.append("forecast_efficiency_layout.tex")
    for filename in sources:
        shutil.copyfile(LAYOUT / filename, outdir / filename)

    if not compile_pdfs:
        return

    engine = shutil.which("pdflatex")
    if not engine:
        tinytex_bins = sorted((Path.home() / ".TinyTeX/bin").glob("*/pdflatex"))
        if not tinytex_bins:
            raise RuntimeError("Building the standalone figures requires pdflatex. Use --panels-only to export the components.")
        engine = str(tinytex_bins[0])

    env = os.environ.copy()
    env["PATH"] = str(Path(engine).parent) + os.pathsep + env["PATH"]
    with tempfile.TemporaryDirectory() as work:
        for figure in figures:
            job = f"{figure}_current"
            src = Path(work) / f"{job}.tex"
            src.write_text(TEX_DOCUMENT.replace("FIGURE", figure))
            run = subprocess.run(
                [engine, "-halt-on-error", "-interaction=nonstopmode", f"-output-directory={work}", str(src)],
                cwd=outdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
            )
            if run.returncode:
                raise RuntimeError(f"Could not typeset {job}:\n" + "\n".join(run.stdout.splitlines()[-25:]))
            shutil.copyfile(Path(work) / f"{job}.pdf", outdir / f"{job}.pdf")

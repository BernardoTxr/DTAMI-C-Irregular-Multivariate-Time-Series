"""Generate a standalone PGFPlots figure from the audited short-gap trajectories."""
import argparse
import csv
import math
from pathlib import Path


STYLES = {
    "context": ("Visible measurement", "draw=black!57,thin,mark=*,mark size=1.6pt,mark options={draw=black!80,fill=black!80}"),
    "truth": ("Withheld measurement", "black,only marks,mark=o,mark size=3.0pt,mark options={solid,line width=1.0pt}"),
    "linear": ("Linear", "draw=black!65,densely dashed,mark=+,mark size=2.5pt,line width=.9pt,mark options={solid}"),
    "dtami_c": ("DTAMI-C", "draw=dtblue,mark=diamond*,mark size=2.25pt,line width=1.15pt,mark options={solid}"),
    "grafiti": ("GraFITi", "draw=grgreen,mark=square,mark size=1.8pt,line width=.9pt,mark options={solid}"),
    "mtan": ("mTAN", "draw=mtorange,mark=triangle,mark size=2.0pt,line width=.9pt,mark options={solid}"),
}
SIGNALS = (("Temp", r"Temperature ($^{\circ}$C)"), ("HR", "Heart rate (bpm)"))

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{pgfplots}
\usetikzlibrary{calc,plotmarks}
\pgfplotsset{compat=1.18}
\definecolor{dtblue}{HTML}{205994}
\definecolor{grgreen}{HTML}{13725B}
\definecolor{mtorange}{HTML}{B45322}
\definecolor{gapfill}{HTML}{EBEFF4}
\begin{document}
\newsavebox{\figbox}
\sbox{\figbox}{%
\begin{tikzpicture}[font=\sffamily]
\pgfplotsset{panel/.style={scale only axis,width=58mm,height=34mm,axis lines*=left,
axis line style={black!42,thin}, tick align=outside,major tick length=2pt,
tick style={black!50},grid=none, title style={font=\sffamily\bfseries\small, yshift=2pt},
tick label style={font=\sffamily\footnotesize},label style={font=\sffamily\small},
scaled ticks=false,unbounded coords=jump,clip=true,filter discard warning=false,
xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=0},
yticklabel style={/pgf/number format/fixed,/pgf/number format/1000 sep={}}}}
"""
POSTAMBLE = r"""
\end{tikzpicture}}
\pdfpagewidth=\dimexpr\wd\figbox+20pt\relax
\pdfpageheight=\dimexpr\ht\figbox+\dp\figbox+16pt\relax
\hoffset=-1in\voffset=-1in
\shipout\vbox{\kern8pt\hbox{\kern10pt\usebox{\figbox}}}
\end{document}
"""


def coords(rows, col):
    return " ".join(f"({r['hour']},{float(r[col]):.8f})" for r in rows if r[col] != "")


def addplot(key, points):
    return rf"\addplot[{STYLES[key][1]},forget plot] coordinates {{{points}}};"


def limits(values, temp):
    low, high = min(values), max(values)
    step = next(s for s in ((.1,.2,.25,.5,1,2,5,10) if temp else (1,2,5,10,20,25,50,100))
                if (high-low) / s <= 4.7)
    return math.floor((low-.1*step)/step)*step, math.ceil((high+.1*step)/step)*step, step


def panel(rows, case, signal, ylabel, row):
    start = int(next(r["hour"] for r in rows if int(r["offset"]) == 0))
    left = [r for r in rows if int(r["offset"]) < 0]
    hidden = [r for r in rows if r["role"] == "hidden"]
    right = [r for r in rows if int(r["offset"]) > 1]
    if [int(r["hour"]) for r in hidden] != [start, start + 1]:
        raise ValueError("Expected both withheld hours.")
    keys = ("linear","mtan","grafiti","dtami_c")
    values = [float(r[k]) for r in rows for k in ("observed", *keys) if r[k] != ""]
    low, high, step = limits(values, signal == "Temp")
    letter = "abcdef"[row*3 + case-1]
    title = f"({letter}) Stay {case}"
    xticks = ",".join(str(start+delta) for delta in range(-3,5))
    options = [
        f"panel,name=p{letter},anchor=south west,at={{({(case-1)*73}mm,{-row*55}mm)}}",
        f"ymin={low:g},ymax={high:g},ytick distance={step:g},xmin={start-3.35:g},xmax={start+4.35:g}",
        f"xtick={{{xticks}}},title={{{title}}}",
    ]
    if case == 1:
        options.append(f"ylabel={{{ylabel}}}")
    out = [r"\begin{axis}[" + ",".join(options) + "]"]
    out.append(rf"\path[fill=gapfill] (axis cs:{start-.5},{low}) rectangle (axis cs:{start+1.5},{high});")
    # Keep visible segments on opposite sides separate. Blank hourly bins are left unconnected.
    for side in (left, right):
        for r in side:
            val = r["observed"] or "nan"
            r["visible"] = val
        out.append(addplot("context",coords(side,"visible")))
    # Extend the straight-line reference to its two observed anchors.
    linepoints = coords(left[-1:],"observed")+" "+coords(hidden,"linear")+" "+coords(right[:1],"observed")
    out.append(rf"\addplot[black!65,densely dashed,line width=.9pt,no marks,forget plot] coordinates {{{linepoints}}};")
    out.append(rf"\addplot[only marks,{STYLES['linear'][1]},forget plot] coordinates {{{coords(hidden,'linear')}}};")
    for key in ("mtan","grafiti","dtami_c"):
        out.append(addplot(key,coords(hidden,key)))
    out.append(addplot("truth",coords(hidden,"observed")))
    out.append(r"\end{axis}")
    return "\n".join(out)


def draw(rows):
    parts = [PREAMBLE]
    for i, (signal, ylabel) in enumerate(SIGNALS):
        for case in range(1,4):
            matched = sorted((r for r in rows if r["case"] == str(case) and r["signal"] == signal
                              and -3 <= int(r["offset"]) <= 4), key=lambda r:int(r["hour"]))
            parts.append(panel(matched,case,signal,ylabel,i))
    parts.extend([
        r"\node[font=\sffamily\small] at ([yshift=-18pt]pe.south) {ICU hour};",
        r"\node[anchor=north,inner sep=0pt] at ([yshift=-31pt]pe.south) {%",
        r"\begin{tabular}{@{}c@{\quad}c@{\quad}c@{\quad}c@{\quad}c@{\quad}c@{}}",
    ])
    icons = []
    for key, (name, style) in STYLES.items():
        marks = style.replace("only marks,", "")
        markerstyle = marks[marks.index("mark="):]
        linestyles = marks.split("mark=")[0].rstrip(",")
        line = "" if key == "truth" else rf"\draw[{linestyles}] (0,0)--(15pt,0);"
        icon = rf"\tikz[baseline=-2pt]{{{line}\draw[{linestyles},{markerstyle}] plot[only marks] coordinates {{(7.5pt,0)}};}}"
        icons.append(rf"{icon}\,{{\footnotesize {name}}}")
    parts += [" & ".join(icons),r"\end{tabular}};", POSTAMBLE]
    return "\n".join(parts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("examples",type=Path)
    cli.add_argument("tex",type=Path)
    args = cli.parse_args()
    with args.examples.open(newline="") as stream:
        args.tex.write_text(draw(list(csv.DictReader(stream))))

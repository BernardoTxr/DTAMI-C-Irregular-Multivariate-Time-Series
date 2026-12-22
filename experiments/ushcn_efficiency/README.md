# USHCN forecast accuracy, model size and GPU memory

On the three-timestamp USHCN task, DTAMI-C achieved mean MSE **0.1872** with **19,077 trainable parameters**. Among the eight learned models it had the second-lowest mean MSE, the second-smallest parameter count and the lowest mean peak allocated GPU memory in both training (**38.13 MiB**) and inference (**18.56 MiB**). The measurements use the same RTX 2080 SUPER, task, data split and training seeds. [Forecast scores, timing and memory](../../asoc/current_ushcn_results/forecasting.json) · [Parameter and resource measurements](summary.json)

Warpformer had the lowest mean MSE, 0.1817, with 103,592 trainable parameters and memory peaks of 361.88 MiB during training and 120.11 MiB during inference. It also took less time per training iteration (41.01 ms) than DTAMI-C (458.67 ms). APN had the fewest trainable parameters (1,970), with MSE 0.1954 and memory peaks of 102.89 and 51.37 MiB. The table gives MAE, accuracy variation across seeds and runtimes for every method. [Forecasting table](../../asoc/current_ushcn_results/forecasting.tex)

## Reading the figure

Both panels plot trainable parameter count on the horizontal log scale and five-seed mean MSE on the vertical linear scale. Each circle represents one learned model. Its **area** is proportional to mean peak allocated GPU memory in MiB, on the same scale in both panels. Panel (a) shows training memory and panel (b) shows inference memory. A lower point indicates lower forecast MSE. A smaller circle indicates less measured memory. The nine-method table also reports parameter-free persistence. [Figure data](summary.json)

## Reproduction

From the public repository root, render the figure from its archived measurements with the repository Python environment and a LaTeX installation with PGFPlots. This step runs without the original weights or climate data.

```bash
.venv/bin/python experiments/plot_current_studies.py --study ushcn_efficiency --output-dir /tmp/ushcn-efficiency-figures
```

The command writes the standalone `ushcn_efficiency_current.pdf` and its editable LaTeX. `ushcn_efficiency_panels.tex` uses the generated `ushcn_efficiency_points.tex` and `ushcn_efficiency_sizes.tex` files and the shared panel style. Add `--panels-only` to write the LaTeX sources alone. [Publication generator](../plot_current_studies.py)

On the experiment host, verify the archived figure measurements against the 40 original checkpoints, run metadata and source records. Each USHCN row comes from the same five runs used in the paper’s three-timestamp forecasting comparison. The five DTAMI-C checkpoints are the guarded fits at β = 0.5. [Original run inventory](../../asoc/results/runs.csv) · [Measurement exporter](export.py)

```bash
.venv/bin/python experiments/ushcn_efficiency/export.py --verify
```

The resource comparison uses phase-specific peak allocated memory. The coefficient study separately reports all five seeds at β = 0, 0.1, 0.5 and 1.0, including their forecasting error, basis error and time-composition defect. [Coefficient-sensitivity table](../../asoc/current_ushcn_results/beta.tex)

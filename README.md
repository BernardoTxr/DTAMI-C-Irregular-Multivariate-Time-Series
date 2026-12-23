# DTAMI-C

Code and results for *DTAMI-C: A Lightweight Spectral Recurrent Model for Irregular Multivariate Time Series*.

DTAMI-C (Decoupled Time Advancement and Measurement Ingestion with Complex modes) uses a GRU to update the latent state when measurements arrive. Between observations, each pair of latent coordinates rotates and scales according to the elapsed time. For interpolation, the model transports the two boundary states to the query time, averages them, and decodes once. [Forecasting model](models/DTAMI_C.py) · [Two-sided interpolator](models/DTAMI_C_Interpolation.py)

In the PyOmniTS forecasting comparisons, DTAMI-C had the lowest peak allocated GPU memory of eight learned models during both training and inference. On USHCN it achieved MSE 0.1872 with 19,077 parameters and 38.13 MiB of peak training memory. On Human Activity the 22,220-parameter model achieved MSE 0.1341, while last-observation persistence achieved 0.0605. Under the released HeTVAE PhysioNet interpolation protocol, DTAMI-C achieved MSE 0.5651 and MAE 0.4016 over five fits.

## Citation

Use the manuscript entry to cite the model and the software entry to cite this implementation. Both are available in BibTeX. [Paper and software BibTeX](CITATION.bib) · [GitHub citation metadata](CITATION.cff)

## Paper experiments

The forecasting scores come from our PyOmniTS runs. For PhysioNet interpolation, we fitted DTAMI-C and compared it with the nine published baselines in Table 1 of Shukla and Marlin.

| Paper section | Data and task | Results | Reproduction |
| --- | --- | --- | --- |
| 4.1 · Local frequency refinement in two-sided interpolation | Refine three frequencies initialized near training-set peaks, estimate decay rates and interpolate an unobserved interval | [Gap errors](experiments/signal_recovery/signed_latent/results/summary.json) · [Initial and fitted frequencies and decay rates](experiments/signal_recovery/signed_latent/results/mode_parameters.csv) | [Generator, fitting and Figure 2](experiments/signal_recovery/signed_latent/README.md) |
| 4.2 · USHCN forecasting | Predict observations at the next three timestamps | [Forecasting table](asoc/current_ushcn_results/forecasting.tex) · [Accuracy and resource measurements](experiments/ushcn_efficiency/summary.json) | [Protocol and Figure 3](experiments/ushcn_efficiency/README.md) |
| 4.3 · Human Activity forecasting | Predict the next 300 ms from three seconds of sensor positions | [Forecasting table](experiments/human_activity_forecasting/forecasting.tex) · [Accuracy and resource measurements](experiments/human_activity_forecasting/summary.json) · [Errors after a recent spike](experiments/human_activity_forecasting/results/spike_comparison.json) | [Protocol, fitting and Figure 4](experiments/human_activity_forecasting/README.md) |
| 4.4 · PhysioNet interpolation | Reconstruct recorded values at withheld timestamps in 1,600 ICU stays | [Measured and published results](experiments/shukla_physionet/results/comparison.json) | [HeTVAE data, masks, fitting and scoring](experiments/shukla_physionet/README.md) |

Appendix A covers [parameter counts](scripts/asoc/audit_model_size.py) and the [forecast width study](experiments/forecast_width/README.md). The [width results](experiments/forecast_width/results.json) contain all 40 verified fits across two datasets, four widths and five seeds. Appendix B compares four basis regularization coefficients on USHCN across five training seeds. [Aggregate and per-seed tables](experiments/signal_recovery/signed_latent/results/appendix_recovery.tex) · [Reproduction](experiments/signal_recovery/signed_latent/README.md#ushcn-basis-regularization). Appendix C reports [PhysioNet errors by target position](experiments/shukla_physionet/results/by_target_position.json). Appendix D documents the real-data protocols linked above.

## Installation

The experiments use CPython 3.12 on Linux. From the repository root, install the pinned dependencies and check the model’s component counts on CPU.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -r requirements-dev.txt
python -m scripts.asoc.audit_model_size
```

## Reproducing results

The forecasting charts can be regenerated directly from the repository’s measurement summaries. To generate the LaTeX inputs for the USHCN figure, run the following command in the activated environment. Omit `--panels-only` to compile the PDF with a LaTeX installation providing PGFPlots.

```bash
python experiments/plot_current_studies.py --study ushcn_efficiency --panels-only --output-dir /tmp/dtami-c-ushcn-figure
```

The bundled five signal checkpoints reproduce the [mode table](experiments/signal_recovery/signed_latent/results/mode_parameters.csv) with `python experiments/signal_recovery/signed_latent/export_mode_table.py`. The [USHCN summary tables](asoc/current_ushcn_results) can be rebuilt from the released run summaries with `python asoc/current_ushcn_forecasting.py`.

For fresh fits, follow the study-specific data instructions. The PyOmniTS forecasting loaders and the HeTVAE interpolation loader use different data preparations. Exact replay of the archived forecasting fits, including the width study, and their full checkpoint audits require original run records and source snapshots under `storage/` on the experiment host. The resource measurements in the forecasting tables were taken on an NVIDIA GeForce RTX 2080 SUPER, with batch sizes 16 (USHCN) and 32 (Human Activity). [Forecast dataset preparation](docs/DATASETS.md) · [PhysioNet interpolation setup](experiments/shukla_physionet/README.md)

## Source and archived studies

The forecasting code is derived from PyOmniTS revision `47d8a2ff774ee12ccae451b3f11c5e778dca3902`. The repository includes the MIT license, third-party notices, and a description of the retained source. [License](LICENSE) · [Attribution](NOTICE) · [Snapshot scope](docs/PRUNING.md)

Earlier forecasting and interpolation studies and the original campaign runbook are indexed separately. [Study archive](docs/ARCHIVED_CAMPAIGN.md) · [Documentation index](docs/README.md)

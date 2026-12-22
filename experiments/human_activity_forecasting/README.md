# Human Activity forecasting

PyOmniTS forecasts 300 ms of body-position measurements from 3,000 ms of irregular observations. Four sensors each supply three coordinates. The ordered recording split yields 949 training, 193 validation and 218 test windows. The test windows contain 5,910 observed coordinates. [Dataset loader](../../data/data_provider/datasets/HumanActivity.py) · [Split identities and counts](summary.json)

The eight learned models use seeds 2024–2028. Persistence uses one deterministic evaluation. DTAMI-C uses the same guarded implementation and coefficient (β = 0.5) as the current USHCN experiment. Human Activity uses a batch size of 32 for every model. The seven learned comparator rows and persistence come from the original PyOmniTS campaign on the same split. [Forecast protocol](../../asoc/real_data_campaign.json) · [Baseline run ledger](../../asoc/results/runs.csv)

DTAMI-C had the fewest trainable parameters (22,220) and the lowest peak allocated GPU memory of the eight learned methods, averaging 33.66 MiB in training and 20.01 MiB in inference. Its mean MSE was 0.1341 (sample SD 0.0083), sixth among the learned methods. HyperIMTS achieved the lowest mean MSE (0.0415), and last observation obtained 0.0605. [Forecasting table](forecasting.tex)

The forecasting table reports MSE and MAE over observed targets, with mean and sample SD over training seeds. The chart plots mean test MSE against the number of trainable parameters. Bubble area gives the mean peak allocated GPU memory in MiB for training and inference on one NVIDIA GeForce RTX 2080 SUPER. Runtime is measured per training iteration and per test series, using one warm-up batch before the synchronized test loop. [Forecasting table](forecasting.tex) · [Figure data and run provenance](summary.json)

## Reproduction

From the repository root, render the vector chart from its released measurements with the repository Python environment and PGFPlots.

```bash
.venv/bin/python experiments/plot_current_studies.py --study human_activity_efficiency --output-dir /tmp/human-activity-figures
```

The standalone output is `human_activity_efficiency_current.pdf`. The output directory also contains the editable LaTeX inputs. The figure can be regenerated from the summary alone using the public plotting code. [Figure generator](../plot_current_studies.py)

On the experiment host, rebuild the estimates from the original native artifacts and verify both published files.

```bash
.venv/bin/python experiments/human_activity_forecasting/export.py --verify
```

For each run, the exporter checks the evaluation and launch records, task configuration, dataset identity, evaluation software, hardware, timing protocol and recorded allocation units. It compares parameter counts after independently loading each learned model's best-validation checkpoint on CPU against its matching source snapshot. It also recomputes the observed target count from the released loader's time windows. Run artifact paths under `archive` are relative to `storage/results`. Those under `current` are relative to `storage/human_activity_forecasting/source/storage/results`. Launch record paths are relative to the corresponding source tree. [Exporter](export.py)

To collect five new DTAMI-C fits and regenerate the measurements into a separate directory, run the following from the repository root with the archived source, benchmark data and baseline checkpoints available.

```bash
.venv/bin/python experiments/human_activity_forecasting/train.py --output /tmp/human-activity-rerun
.venv/bin/python experiments/human_activity_forecasting/export.py --training-output /tmp/human-activity-rerun --output-dir /tmp/human-activity-measurements
```

The trainer uses the native early-stopping, checkpoint selection and test routines. The checkpoint, model configuration, test metrics and measurement metadata for each seed are retained in the chosen output directory. [Training entry point](train.py)

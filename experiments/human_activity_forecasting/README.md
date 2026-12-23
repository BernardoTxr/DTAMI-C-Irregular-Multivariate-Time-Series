# Human Activity forecasting

PyOmniTS forecasts 300 ms of body-position measurements from 3,000 ms of irregular observations. Four sensors each supply three coordinates. The ordered recording split yields 949 training, 193 validation and 218 test windows. The test windows contain 5,910 observed coordinates. [Dataset loader](../../data/data_provider/datasets/HumanActivity.py) · [Split identities and counts](summary.json)

The eight learned models use seeds 2024–2028. Persistence uses one deterministic evaluation. DTAMI-C uses the same guarded implementation and coefficient (β = 0.5) as the current USHCN experiment. Human Activity uses a batch size of 32 for every model. The seven learned comparator rows and persistence come from the original PyOmniTS campaign on the same split. [Forecast protocol](../../asoc/real_data_campaign.json) · [Baseline run ledger](../../asoc/results/runs.csv)

DTAMI-C had the fewest trainable parameters (22,220) and the lowest peak allocated GPU memory of the eight learned methods, averaging 33.66 MiB in training and 20.01 MiB in inference. Its mean MSE was 0.1341 (sample SD 0.0083), sixth among the learned methods. HyperIMTS achieved the lowest mean MSE (0.0415), and last observation obtained 0.0605. [Forecasting table](forecasting.tex)

The forecasting table reports MSE and MAE over observed targets, with mean and sample SD over training seeds. The chart plots mean test MSE against the number of trainable parameters. Bubble area gives the mean peak allocated GPU memory in MiB for training and inference on one NVIDIA GeForce RTX 2080 SUPER. Runtime is measured per training iteration and per test series, using one warm-up batch before the synchronized test loop. [Forecasting table](forecasting.tex) · [Figure data and run provenance](summary.json)

## Forecast errors after a recent spike

The [aggregate results](results/spike_comparison.json) give Section 4.3's counts, per-seed and mean squared errors, and mean absolute observed and forecast changes. An input spike is a step larger in magnitude than its coordinate's training 95th percentile, immediately followed by a return to within one quarter of that step size of the starting position. Of 5,910 observed test targets, 1,007 had a completed spike on the same coordinate in their three-second input. Mean DTAMI-C MSE was 0.1882 for those targets and 0.1230 for the other 4,903. The JSON keys `history_spike` and `no_history_spike` give these two groups. The separate `spike_target` group concerns a spike at the target itself.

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

## Inspect the held-out forecasts

On the experiment host, run the following from the repository root using the recorded datasets, archived source snapshots and saved native forecasting checkpoints under `storage/`. Replay the checkpoints and build an offline viewer. The export scripts verify the scored predictions against the original per-seed errors. The USHCN tab uses Warpformer as its learned comparator and the Human Activity tab uses HyperIMTS, each the lowest-MSE learned model on that benchmark.

```bash
.venv/bin/python experiments/human_activity_forecasting/diagnostic_export.py
.venv/bin/python experiments/ushcn_efficiency/diagnostic_export.py --device cuda
.venv/bin/python experiments/forecast_diagnostics/build.py
```

Open `storage/forecast_diagnostics/forecast-diagnostics.html` in a browser. Use the seed selector to view a single fitted model and the vertical-scale selector to compare displacement from the last observed value. The aggregate statistics average individual fits. To reproduce the Human Activity error analysis, run:

```bash
.venv/bin/python experiments/human_activity_forecasting/diagnostic_analysis.py storage/human_activity_forecasting/diagnostics/forecast.json
```

The channel-level diagnostic compares the coordinates with the highest and lowest spike rates in the 949 training histories. Selection uses only training triples. Test MSE includes every observed target on each selected coordinate. To reproduce the comparison from the replay above, run these commands on the experiment host.

```bash
.venv/bin/python experiments/human_activity_forecasting/diagnostic_channel_spikes.py
.venv/bin/python experiments/human_activity_forecasting/diagnostic_recurrent_replay.py
.venv/bin/python experiments/human_activity_forecasting/diagnostic_spike_scores.py --by-channel
```

The files `channel_spike_rates.json` and `channel_spike_comparison.json` under `storage/human_activity_forecasting/diagnostics` contain the training rates, eligible counts and thresholds, and the comparison includes test MSEs for all 12 coordinates. The scoring script checks target alignment and the original per-seed test MSEs.

To rebuild the published spike comparison on the experiment host, first run the Human Activity forecast export and recurrent replay above. Generate the threshold files from the original training data, then label and score the test targets.

```bash
diagnostics=storage/human_activity_forecasting/diagnostics
.venv/bin/python experiments/human_activity_forecasting/diagnostic_excursions.py > "$diagnostics/excursion_sensitivity.json"
.venv/bin/python experiments/human_activity_forecasting/diagnostic_displacement.py > "$diagnostics/displacement.json"
.venv/bin/python experiments/human_activity_forecasting/diagnostic_spike_groups.py
.venv/bin/python experiments/human_activity_forecasting/diagnostic_spike_scores.py
cmp "$diagnostics/spike_comparison.json" experiments/human_activity_forecasting/results/spike_comparison.json
```

The final comparison checks the recomputed aggregate against the file supplied in the public checkout. The excursion diagnostic also evaluates the effect of smoothing isolated input spikes. The displacement diagnostic groups forecasts by the distance from the last observation and includes an exploratory calibration fitted on two test recordings and evaluated on the third. The separate `diagnostic_translation.py` and `diagnostic_readout.py` scripts probe sensitivity to a common position shift and the decoded state at the end of the observation history. These analyses use fixed model weights.

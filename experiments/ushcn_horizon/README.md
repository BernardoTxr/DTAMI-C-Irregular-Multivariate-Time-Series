# Archived USHCN forecast-horizon ablation

This archived ablation tests how far the USHCN forecasters trained for the next three measurements can predict when given no further observations. The same 112 held-out records, observation cutoff at benchmark time 149.5 and five channels are used for every method and horizon. Each trained model runs a fresh forward pass for the next 3, 6, 12 and 24 recorded timestamps with its original weights. A horizon counts recorded timestamps. At rank 24 the elapsed time ranges from 9.2 to 27.9 benchmark units, with median 14.4. One test record has no observations before the cutoff and remains in every comparison. [Data protocol and coverage](DATA.md)

The manuscript reports accuracy and resource measurements for the original three-timestamp USHCN task. [Current forecasting comparison](../ushcn_efficiency/README.md)

## Results

The table gives cumulative MSE on observed channel values. Each learned model's score is the mean over the five original training seeds, 2024–2028. Persistence is deterministic. The archive gives MSE and MAE with sample standard deviations across seeds, plus the same metrics for the disjoint bands 1–3, 4–6, 7–12 and 13–24 and for each individual rank. [Full results](results/summary.json)

| Method | First 3 | First 6 | First 12 | First 24 |
| --- | ---: | ---: | ---: | ---: |
| DTAMI-C | 0.1872 | 0.2926 | 0.5706 | 0.5614 |
| APN | 0.1954 | 0.2895 | 0.5921 | 0.6157 |
| GRU-D | 0.2695 | 0.3721 | 0.5420 | 0.5534 |
| t-PatchGNN | 0.2486 | 0.3667 | 0.5602 | 0.5761 |
| Persistence | 0.7364 | 0.7898 | 1.0893 | 0.9977 |
| Observed scalar targets | 369 | 743 | 1,477 | 2,955 |

DTAMI-C had the lowest mean MSE among the matched methods through three timestamps. APN had the lowest through six, and GRU-D had the lowest through 12 and 24. Scoring only ranks 13–24 gave 0.5522 for DTAMI-C and 0.5649 for GRU-D. MSE and MAE weigh large errors differently. At 24 timestamps GRU-D's cumulative MAE was 0.3946 and DTAMI-C's was 0.4230. The comparison measures forecast performance on this cohort. Its design cannot attribute the errors to an individual architectural property. [Per-method results](results/)

## Input and scoring protocol

The loader uses the native training-era collator for each model's history, then supplies a compact array of actual future query times. All methods use the same observed channels for scoring. Masked future values and the evaluation mask are kept out of prediction. Within each horizon the metric pools all measured channel entries over stations and timestamps. The denominator is the number of measured scalars. For a disjoint band, the denominator and numerator are both restricted to its ranks. [Evaluation code](evaluate.py) · [PyOmniTS metric definitions](../../utils/metrics.py)

| Model | Extending the three-target forecast |
| --- | --- |
| DTAMI-C | The guarded transition advances the hidden state by each elapsed interval. Future positions have no measurement update. |
| APN | The history is encoded once per forward pass. The native decoder uses the timestamp of each requested future measurement. |
| GRU-D | The recurrent loop advances over the longer sequence of missing future observations and their elapsed times. Only its integer loop length changes. |
| t-PatchGNN | The native graph encoder retains its 15 history patches. Its decoder receives every requested timestamp directly from the compact query array. |
| Persistence | The last observed value of each channel is repeated. The fallback for a channel without any observation is zero. |

Warpformer's fitted prediction layer has three output positions independent of the requested future timestamps. Its original five runs are replayed at three timestamps as a reference. The broader nine-method forecasting panel reports the original three-target task. [Original table and checkpoint identities](../../asoc/current_ushcn_results/forecasting.json)

At horizon three the archived t-PatchGNN future-patch collator ends its patch at benchmark time 160, dropping two observed scalars from record 298 at times 160.8 and 160.9. Its original metric therefore uses 367 scalar targets. The native replay checks that score. The matched horizon comparison includes both measurements and scores all five methods on 369 targets, giving t-PatchGNN mean MSE 0.2486 here and 0.2490 in the original table. The other matched methods use 369 targets in both evaluations. [Coverage and collator audit](results/coverage.json) · [Original forecasting table](../../asoc/current_ushcn_results/forecasting.tex)

## Checkpoints and archive

The fitted weights come from the October 2026 USHCN `150_3` campaign. GRU-D, APN, t-PatchGNN, persistence and the Warpformer reference use the final panel launched under `20261028T063208915882Z`. For DTAMI-C the five final guarded fits at β = 0.5 come from the coefficient study launched under `20261029T092919832612Z`. These are the same fitted models used for Section 4.2. The independent β study retains all 20 guarded runs over four coefficient settings. The horizon experiment fits no additional parameters. [Run inventory](../../asoc/results/runs.csv) · [Coefficient-sensitivity table](../../asoc/current_ushcn_results/beta.tex)

| Archive | Contents |
| --- | --- |
| [test_targets.npz](results/test_targets.npz), [coverage.json](results/coverage.json) | Ordered record IDs, original benchmark times, zero-filled targets, observation masks and coverage independently reconstructed from the processed dataset |
| [cohort.npz](results/cohort.npz) | Forecast evaluation order, scaled query times, targets and masks for all 112 records |
| [DTAMI-C](results/DTAMI_C/), [APN](results/APN/), [GRU-D](results/GRU_D/), [t-PatchGNN](results/tPatchGNN/), [persistence](results/LastObservation/), [Warpformer](results/Warpformer/) | `seed_<seed>_predictions.npz` stores `prediction_<horizon>` arrays and `native_H3_mask`. `seed_<seed>.json` records per-rank and band errors, the selected checkpoint and configuration paths relative to `storage/results`, hashes and native three-target replay. |
| [summary.json](results/summary.json) | Cumulative and disjoint band errors and per-rank profiles aggregated over seeds, plus the three-timestamp Warpformer reference |

## Reproduction

Run from the public repository root. To recompute the reported MSE and MAE, only Python, NumPy and the retained release files are required. The rescoring script verifies the two target archives, all forecast checksums, native and common three-target supports, per-seed errors, aggregate means and sample standard deviations. This command works without the training weights or the external climate dataset.

```bash
.venv/bin/python experiments/ushcn_horizon/rescore.py
```

To repeat the model forward passes, use the repository environment and the retained dataset, manifests, campaign outputs and source snapshots under `storage/`. The public inventory records the required checkpoint paths and hashes. The preparation step compares the original native short-horizon batches with independently reconstructed targets. The evaluator strictly reloads the weights, verifies the source snapshots and replays the original three-target errors. A temporary destination keeps the archived release files intact. [Dataset preparation](../../docs/DATASETS.md) · [Data verification](prepare_data.py) · [Evaluation](evaluate.py)

```bash
study=experiments/ushcn_horizon
out=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python "$study/prepare_data.py" --output "$out"
.venv/bin/python "$study/evaluate.py" --device cuda --output "$out"
.venv/bin/python "$study/rescore.py" --results "$out"
```

To generate the editable LaTeX table and PGFPlots figure from the release summary, run the publication script with the horizon study selected. The output contains `ushcn_horizon_scores.tex`, `ushcn_horizon_panels.tex`, `ushcn_horizon_ranks.dat`, `ushcn_horizon_current.pdf` and the shared LaTeX style. [Publication generator](../plot_current_studies.py)

```bash
.venv/bin/python experiments/plot_current_studies.py --study ushcn_horizon --output-dir /tmp/ushcn-horizon-figures
```

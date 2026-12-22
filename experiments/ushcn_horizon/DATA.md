# Data for the archived USHCN forecast-horizon ablation

The evaluation starts after benchmark time 149.5 at each of the 112 original USHCN test stations. It scores the next 3, 6, 12 and 24 distinct recorded timestamps. All horizons use the same history and station cohort. At each timestamp the metric includes each observed channel once. The longer horizons introduce no intervening measurements to the input. All 112 stations have at least 39 recorded timestamps after the cutoff. Station 298 has an empty input history and remains in the evaluation.

| Cumulative target count | Distinct station/time queries | Observed scalar targets | Median elapsed time at last rank | Range at last rank |
|---:|---:|---:|---:|---:|
| 3 | 336 | 369 | 1.7 | 0.4–11.4 |
| 6 | 672 | 743 | 3.8 | 1.4–14.0 |
| 12 | 1,344 | 1,477 | 7.1 | 4.2–17.3 |
| 24 | 2,688 | 2,955 | 14.4 | 9.2–27.9 |

Elapsed times are differences from 149.5 in the released benchmark coordinate. The USHCN preprocessing standardizes each variable in the larger historical data collection, scales days from its origin to 2,500 units, rounds to one decimal place and retains the final 200 units. The PyOmniTS task divides these timestamps by 200. It uses the preprocessed observation values directly. The recorded values, flags and timestamps used by the original short-horizon experiment are preserved. [Original climate preprocessing](https://github.com/edebrouwer/gru_ode_bayes/blob/ddd0b34e884dbee1c09b6a3927d1e9ab10443af8/data_preproc/Climate/process.py) · [Bundled USHCN task](../../data/dependencies/tsdm/tasks/ushcn_debrouwer2019.py)

## Split and input alignment

The source contains 1,114 station records. The native split uses 10% for testing and 10% of the remainder for validation, with scikit-learn `random_state=1` in both calls. The resulting train, validation and test counts are 901, 101 and 112. The TSDM task iterates the held-out records in original station order. The PyOmniTS batch field `sample_ID` follows the shuffled split index. The extension includes the original station identifier as `station_id` and preserves `sample_ID` for checkpoint replay. The verification compares each indexed history and future against the corresponding station in the processed parquet. [Frozen campaign dataset manifest](../../storage/asoc_dataset_manifests/USHCN.json)

`horizon_loader(configs, horizon=24, batch_size=None)` accepts a three-target training configuration and returns the dataset and an ordered test loader. It applies the method's original three-target collator to the context and supplies future values, masks and query timestamps in chronological order. `dataset.configs` contains the native padding dimensions for reconstructing the checkpoint model. Pass the original context fields and future timestamps into prediction. The returned `y` values and `y_mask` identify measurements for scoring. [Loader](horizon_data.py)

The ordinary native collator retains all 369 observed scalar targets in the first three events. The original t-PatchGNN target patch ended at time 160 and excluded station 298's events at 160.8 and 160.9, each with one observed channel. Replaying that checkpoint on its original mask scores 367 entries. Common-grid results include 369 entries for every model, with the original patch-formatted input preserved. The source checks compare each overlapping value, timestamp and mask exactly. [Coverage and parity checks](results/coverage.json)

## Regeneration

Run the following from the public repository root to verify the two source data file hashes, the frozen split, both native PyOmniTS collators, and the archived targets and coverage against the processed records.

```bash
.venv/bin/python experiments/ushcn_horizon/prepare_data.py --verify
```

To regenerate these two files in a separate directory, run the following.

```bash
.venv/bin/python experiments/ushcn_horizon/prepare_data.py --output /tmp/ushcn-horizon-data
```

The target archive stores `station_id`, `native_sample_id`, `n_context` and `n_future_available` as 112-element vectors, `time` as a 112-by-24 array in the original benchmark coordinate, and `y` and `y_mask` as 112-by-24-by-5 arrays. `y_mask` identifies observed entries and `y` uses zero padding elsewhere. The JSON reports target counts, elapsed-time quartiles by rank band, split and data hashes, and an inventory of native patch omissions. [Target archive](results/test_targets.npz) · [Reconstruction and verification](prepare_data.py)

# Two-sided interpolation on PhysioNet Challenge 2012

This archived experiment evaluates contiguous gaps in the P12 records. The manuscript’s interpolation comparison uses the [HeTVAE protocol](../shukla_physionet/README.md). The P12 records cover the first 48 hours of intensive care. We retain PyOmniTS's stay split and hourly aggregates and define a separate interpolation task. [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) · [PyOmniTS snapshot](https://github.com/Ladbaby/PyOmniTS/tree/47d8a2ff774ee12ccae451b3f11c5e778dca3902)

## Task

The A, B and C processed archives supply 11,981 stays, split in benchmark order into 9,703 training, 1,079 validation and 1,199 test stays. The model sees 36 dynamic channels. We score heart rate (HR), invasive mean arterial pressure (MAP), respiratory rate (RespRate), temperature (Temp) and arterial oxygen saturation (SaO2). Standardization uses the mean and population standard deviation of each channel's observed training values. Negative unknown-value codes are treated as missing. Time is expressed in hours for gap selection and divided by 47 for input to the models.

For each duration of 2, 4 and 8 hours, we select one interior interval uniformly from the eligible starts for each stay. The random generator is keyed by the mask seed (2026), record ID and duration. An eligible interval contains a measured target with a visible observation of that variable on each side. Every input channel is hidden throughout the interval. We save the original target values and score only the qualifying measured coordinates. Every method and training seed uses the same gaps. A stay may contribute at more than one duration.

We compare same-variable linear interpolation, mTAN, GraFITi and the Section 3.4 DTAMI-C interpolator. DTAMI-C shares weights between the forward and reverse passes, transports their boundary states to the query time, averages the latent states and decodes once. Linear interpolation uses the nearest visible observations of the target variable. The mTAN and GraFITi adapters use their PyOmniTS imputation paths. [Methods](methods.py) · [Data and masks](data.py)

## Reproduction

Run from the public repo root with its Python environment. The data loader reads the existing `Physionet2012-set-{A,B,C}-sparse.tar` files in `storage/datasets/P12/processed`. Point `--data` at another prepared P12 directory if needed. [Dataset preparation](../../docs/DATASETS.md)

GraFITi reads its two verified source files from the pinned PyOmniTS git revision. The default clone is `../PyOmniTS`. For another location, set `PYOMNITS_ROOT` to a clone of the upstream repository that contains commit `47d8a2ff774ee12ccae451b3f11c5e778dca3902`.

```bash
.venv/bin/python -m experiments.p12_interpolation.run \
  --device cuda --output storage/p12_interpolation/full
```

The runner evaluates linear interpolation once and fits each learned method from scratch at seeds 2024–2028. Each fit pools all gap durations during training. Adam starts at 0.001, with 16 windows per batch. A checkpoint is saved after every epoch. Patience is ten consecutive validation checks without improvement in pooled MSE, with a cap of 300 epochs. Repeating the command resumes from the last completed epoch and preserves completed fits. For the deterministic reference alone, append `--methods linear`. Shortened training or limited windows produce a separate pilot protocol and require a separate output directory.

Standardized MSE and MAE pool scalar errors within each gap duration. The reported uncertainty is the sample standard deviation across five fits. The resource metrics count shared parameters once and measure peak allocated GPU memory separately for training and inference. Inference time covers model prediction after one warm-up batch, with device synchronization.

The full-test linear reference uses 1,183 stays per duration and 4,745, 9,430 and 18,410 held-out measurements. The error and resource tables are generated from the saved measurements. The complete comparison requires five fits of every learned method. With `--interim`, the tables show five-seed results for finished methods and a hyphen for each pending aggregate. A trainable parameter count can be reported as soon as a full-protocol fit verifies it. Use `--reference-only` for the deterministic result. [Reported measurements](results/summary.json) · [LaTeX output](results/current_p12.tex)

```bash
.venv/bin/python -m experiments.p12_interpolation.paper_table \
  storage/p12_interpolation/full/summary.json \
  experiments/p12_interpolation/results/current_p12.tex
```

Figure 5 shows three separate benchmark gaps in the same held-out stay. The selection uses the first stay in test order with measured heart rate throughout all three gaps and at the two hours on either side. Predictions come from the deterministic reference and the seed-2024 checkpoints. The plotting command replays the original test batches and checks each method's pooled MSE and target count against its saved fit before writing heart rates in beats/min. The public figure data include relative times, measurements and predictions. Heart-rate measurements are adapted from [PhysioNet Challenge 2012, version 1.0.0](https://physionet.org/content/challenge-2012/1.0.0/) under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).

```bash
.venv/bin/python -m experiments.p12_interpolation.trajectory_examples
.venv/bin/python -m experiments.p12_interpolation.linear_diagnostics
```

The second command counts scored values with a visible same-channel measurement one hour before or after and summarizes the median and 95th percentile of absolute standardized errors on the identical test masks. Percentiles for DTAMI-C are obtained within each fit, then averaged over seeds. [Figure source](p12_trajectories.tex) · [2-hour data](results/trajectory_2h.dat) · [4-hour data](results/trajectory_4h.dat) · [8-hour data](results/trajectory_8h.dat) · [Aggregate diagnostic results](results/linear_diagnostics.json)

# Two-hour PhysioNet 2012 interpolation

The task predicts heart rate and temperature during a two-hour interruption. The model receives all 36 dynamic channels elsewhere in the 48-hour stay. Both target variables must be measured at both hidden hours, at the immediate endpoints, and in at least four of the nearest six hours on each side.

The data loader reconstructs numeric hourly means from the PhysioNet raw A/B/C archives. It takes the stay order from the corresponding PyOmniTS processed archives and computes scaling on training stays. Prepare the P12 data under `storage/datasets/P12` with its `raw` and `processed` directories.

From the repository root, run the publication comparison with the repository Python environment and the pinned PyOmniTS checkout used by the GraFITi adapter.

```bash
.venv/bin/python -u -m experiments.p12_interpolation.short_gap_design.run \
    --device cuda --output storage/p12_short_gap/full
```

The runner evaluates the endpoint linear reference once and trains DTAMI-C, mTAN and GraFITi at seeds 2024–2028. It selects the minimum validation pooled standardized MSE, with patience ten. Running the same command after an interruption resumes from the most recent completed epoch and skips verified completed fits. The data, settings, code and environment fingerprints must match.

The output directory holds `protocol.json` with split counts and source fingerprints, `summary.json` with completed and pending fits, and `fits/<method>/<seed-or-reference>/fit.json` with errors and resource measurements. HR and temperature MAEs use bpm and °C. Change MAE compares the predicted hour-to-hour change with the measured change in the same units. Every method scores the same four entries per test stay.

After all five seeds finish for each learned model, compute paired intervals with

```bash
.venv/bin/python -m experiments.p12_interpolation.short_gap_design.paired \
    storage/p12_short_gap/full
```

The resulting `paired_intervals.json` reports DTAMI-C minus comparator differences. The calculation averages seed-specific losses within each stay, then resamples stays together across models. Its pointwise 95% intervals quantify test-stay sampling uncertainty conditional on the fitted models.

# PhysioNet Challenge 2012 interpolation

Section 4.5 follows Shukla and Marlin’s HeTVAE benchmark. The nine reference rows are transcribed from their published Table 1, with the original NLL, MAE, MSE and dispersions. Only the DTAMI-C row comes from new fits. The USHCN and Human Activity **forecasting** tables in this repository instead use measurements from the recorded PyOmniTS benchmark runs. [Published PhysioNet table, p. 8](https://arxiv.org/pdf/2107.11350#page=8) · [HeTVAE pipeline](https://github.com/reml-lab/hetvae/tree/78296e28f0daa592b4bfa63076d23fd6d75b1c9f) · [Forecasting run inventory](../../asoc/results/runs.csv)

## Data and scoring

The official file `data/physionet_compressed.npz` contains 6,400 development and 1,600 held-out ICU stays. Use its 41 value channels, masks, order and time coordinates directly. The upstream validation loader samples 1,280 stays from the development set with split seed 11. These stays are also in the training pool. Their evaluation context masks are fixed. The test stays are disjoint from training. [Released loader](https://github.com/reml-lab/hetvae/blob/78296e28f0daa592b4bfa63076d23fd6d75b1c9f/src/utils.py#L206-L228)

For each stay, retain half of its nonempty timestamps, rounding down. Every measured channel at a selected timestamp is visible. Pool errors over every measured scalar at the remaining timestamps. The released test sampler resets NumPy’s random seed to zero per batch of five stays. The fixed test mask scores 351,694 measurements. Of those, 331,985 have visible timestamps on both sides, and 19,709 use a single available side. Ten development stays have only one observed timestamp and consequently have an empty training context; DTAMI-C decodes its initial state for those stays. [Released evaluator](https://github.com/reml-lab/hetvae/blob/78296e28f0daa592b4bfa63076d23fd6d75b1c9f/src/utils.py#L60-L109) · [Timestamp sampling](https://github.com/reml-lab/hetvae/blob/78296e28f0daa592b4bfa63076d23fd6d75b1c9f/src/utils.py#L301-L322)

The five DTAMI-C fits use fresh initializations (seeds 1–5), state width 64, 35,241 trainable parameters, basis coefficient 0.5, Adam with learning rate 0.001 and batches of 128 stays. Each fit selects the lowest pooled validation MSE with patience ten epochs and a cap of 300. Only the selected checkpoint is scored on the test partition. The two-direction encoder shares the measurement update and time-advance parameters and averages the available states before one readout. Reported DTAMI-C errors use the mean and sample SD over the five fits. A deterministic point predictor has no NLL.

Parity checks compare all validation and test masks with the upstream functions, compare epoch-specific training masks, and check model outputs and gradients against the original signed-time implementation. An independent check applying observed training-channel means at the withheld test entries reproduces the published mean-imputation reference (0.7396 MAE, 1.1634 MSE).

## Reproduction

From the repository root, clone the upstream repository if it is not already present and select the audited revision. Then use the project environment to test the pipeline and run the five DTAMI-C fits.

```bash
git clone https://github.com/reml-lab/hetvae.git storage/source_snapshots/hetvae
git -C storage/source_snapshots/hetvae checkout 78296e28f0daa592b4bfa63076d23fd6d75b1c9f
.venv/bin/python -m pytest -q tests/test_shukla_physionet_data.py tests/test_shukla_physionet_fit.py
.venv/bin/python -u -m experiments.shukla_physionet.run --device cuda --seeds 1 2 3 4 5
.venv/bin/python -m experiments.shukla_physionet.report --require-complete
```

Per-seed checkpoints, validation histories, prediction vectors and scores are under `storage/shukla_physionet/full/<seed>`. The report verifies those predictions against the test targets and joins them to the published values. To regenerate the [source rows](results/published_table1.json) from the PDF, run `.venv/bin/python -m experiments.shukla_physionet.reference /path/to/2107.11350.pdf`. The [comparison data](results/comparison.json) and [LaTeX table](results/table.tex) preserve the distinction between source-reported and newly measured results.

Run `.venv/bin/python -m experiments.shukla_physionet.export_appendix` to reproduce the [test errors by target position](results/by_target_position.json) and the [appendix table](results/appendix_physionet.tex). The exporter classifies each withheld measurement by the available context in its stay and checks that the two groups recover the pooled MAE and MSE for each training seed. Pass `--paper-dir /path/to/paper/asoc` to write the manuscript include as well.

# Classical three-mode signal recovery

This diagnostic asks whether the visible noisy measurements identify the simulated frequencies when the estimator is given the correct parametric family. It fits an explicit sum of three damped sinusoids. The reference receives the mode count, physical timestamps, a frequency search interval and a range of nonnegative decay rates. It estimates the three frequencies and rates jointly across 384 training trajectories and all three observed channels. Amplitudes, phases, the mixing matrix, simulator frequencies and simulator rates are unknown to the estimator. The [Section 4.1 experiment](../signed_latent/README.md) perturbs the frequency centers from the two-sided fit to initialize the recurrent model. It initializes its own radial rates separately.

## Fit and prediction

For trajectory i, channel c and timestamp t, the predictor has the form

    y_ic(t) = sum_k exp(-d_k t) [A_ick cos(2π f_k t) + B_ick sin(2π f_k t)].

Variable projection solves the six linear coefficients by QR least squares independently in each trajectory and channel. The outer objective profiles those coefficients out and minimizes the mean squared residual over the noisy visible training observations. The channels have separate coefficients, so fitting does not require the mixing matrix. At test time, shared frequencies and decay rates remain fixed. The same least-squares solve estimates 18 nuisance coefficients for each new three-channel trajectory using only its visible measurements. These per-trajectory solves use no hidden query value.

Two fits use separate access rules. The causal reference uses the 24 prefix measurements in both training and prediction. The two-sided reference uses those measurements and the 12 suffix measurements on either side of the eight queries. The deterministic initializer scans 137 evenly spaced frequencies over 0.07–6 cycles/unit on the first 64 training trajectories and adds three candidates sequentially. Bounded L-BFGS-B then optimizes all six shared parameters using the complete visible training set, analytic derivatives and decay bounds of 0–3 per time unit. Three starts compete on training residual. The recurrent benchmark knows the mode count but learns its own recurrent observation mapping and latent basis and can learn growing modes. It trains by supervised prediction of the noisy gap; the classical estimator fits the explicit oscillatory observation law to visible samples.

## Held-out gap reconstruction

Clean MSE averages all eight query times and three channels for each of 192 trajectories per cohort. The same fitted classical parameters and the same five original, validation-selected guarded DTAMI-C checkpoints are used in both cohorts. Neural values are the arithmetic mean across those five checkpoints. The second cohort uses the independent data seed 44004.

| Visible observations | Original classical | Original DTAMI-C | Independent classical | Independent DTAMI-C |
| --- | ---: | ---: | ---: | ---: |
| Prefix | 0.00040715 | 0.082783 | 0.00040211 | 0.080699 |
| Prefix and suffix | 0.00031736 | 0.026913 | 0.00031234 | 0.025791 |

For the prefix fit the estimated frequencies were 1.000745, 2.249911 and 3.749785 cycles/unit (MAE 0.000350). For the two-sided fit they were 1.000120, 2.249959 and 3.749976 (MAE 0.0000617). Decay-rate MAEs were 0.00825 and 0.00326 per time unit, respectively. All frequency and decay errors use one-to-one sorted frequency matching after fitting. The clean gap and parameter estimates show that the designed observations support accurate reconstruction and parameter identification under this explicit signal family. Performance on other physical systems requires its own test.

The [machine-readable summary](results/summary.json) includes the complete estimates, five nonoverlapping training-subset fits' ranges, held-out errors, and 95% percentile bootstrap intervals. Each bootstrap resamples whole paired test trajectories 5,000 times and conditions on the fitted estimators. Per-series archives retain the MSE for each neural training seed and the classical reference. [Protocol](protocol.json) and [estimator](estimator.py)

## Independently drawn spectra

The shifted-spectrum reference reuses the [sibling corpus generator and split definition](../spectrum_shift/experiment.py). It fits the identical two-sided estimator anew in each corpus using only the 36 visible times and noisy measurements on 384 training trajectories. The same three shared frequencies and rates are then held fixed across that corpus's 192 test series. Both corpora meet the prespecified 0.125 cycles/unit absolute tolerance for all three matched frequencies.

| Corpus | Frequency MAE (cycles/unit) | Decay MAE (per unit) | Classical clean gap MSE | Linear interpolation MSE |
| --- | ---: | ---: | ---: | ---: |
| A | 0.000195 | 0.00111 | 0.00047447 | 0.41217 |
| B | 0.000230 | 0.00231 | 0.00052671 | 0.18260 |

The [shifted-corpus summary](results/spectrum_shift/summary.json) includes true and fitted frequencies, errors in each mode, bootstrap intervals and source hashes. These two corpora test two additional well-separated spectra from the specified generator.

## Reproduce

From the public repository root, choose a fresh output directory and run:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
    reference_dir=experiments/signal_recovery/classical_reference
    run_dir=$(mktemp -d)
    .venv/bin/python "$reference_dir/run_reference.py" --output "$run_dir"
    .venv/bin/python "$reference_dir/spectrum_reference.py" --output "$run_dir/spectrum_shift"

The original-corpus command supports separate fit and score stages via --stage. It checks analytic derivatives against centered finite differences, reads the parent simulator directly, verifies each neural checkpoint hash and reproduces all original archived neural predictions bit for bit before scoring the independent cohort. The shifted-corpus command uses the same estimator module and stores both fitted parameter records before generating its test data.

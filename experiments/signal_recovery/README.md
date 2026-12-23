# Recovery of three damped oscillations from noisy prefixes

Section 4.1 and Figure 2 of the journal manuscript use the [two-sided, peak-initialized experiment](signed_latent/README.md). This directory documents the earlier prefix-only experiment.

This experiment trains the current PyOmniTS DTAMI-C adapter from scratch and asks two separate questions. Can its forecast recover the noise-free signals inside a held-out block, and do the fitted modes recover the simulator frequencies and decay rates? The model receives mixed channels. The known mixing matrix is used by the evaluator to score individual components in physical coordinates. It is never supplied to the model. This design does not establish blind source separation.

## Protocol

The source signals are `s_k(t) = a_k exp(-d_k t) cos(2π f_k t + φ_k)`. Every trajectory shares frequencies of 1, 2.25, and 3.75 cycles per time unit and decay rates of 0.15, 0.45, and 0.75 per time unit. Amplitudes are independent uniform draws on [0.6, 1.4] and phases are independent uniform draws on [0, 2π). A fixed orthogonal three-by-three matrix mixes the sources into three observed channels. Additive independent Gaussian measurement noise has standard deviation 0.05 in channel units. The generator and matrix are specified in `protocol.json` and `run.py`. Inputs and scores use raw simulator units without fitting any normalization.

Every trajectory has 24 irregular prefix measurements on [0, 0.8), eight interior queries on [0.8, 1.2) and 12 later observations on [1.2, 2.0). Each point is sampled uniformly inside its own equal-width time stratum. Each model sees only the 24 noisy prefix values with their times and the eight query times. The subsequent observations, simulator coefficients, clean channels and latent sources are withheld. The queries cover up to 0.4 time units after the context window ends. This is causal recovery across an interior block. Two-sided smoothing and extrapolation beyond training-time support are separate tasks.

The fixed train, validation and test splits contain 384, 96 and 192 independently generated trajectories. The five training seeds share those splits, including 1,536 test query vectors. Model initializations and minibatch shuffles vary across seeds. Targets for training and checkpoint selection include measurement noise. Final test errors compare predictions with the simulator's noise-free signals. Fit decisions use only training and validation observations.

The adapter uses six hidden units, exactly one conjugate pair per true mode. This supplies the correct mode count in advance. The model learns its own frequencies and radii with the unmodified public defaults, including 0–6 cycles/unit for initialization and beta 0.5. The loss is the repository's `loss_fns/MSE.py` masked MSE plus the adapter's Parseval penalty, with its guarded `post_step()` applied after every Adam update. Adam uses learning rate 0.003 with batches of 48 for at most 100 epochs. Patience is 15. The first epoch attaining minimum noisy validation MSE determines the checkpoint. Each training process uses one CPU thread. Width and budget are specific to this synthetic experiment.

## Scores and controls

- Clean channel MSE is averaged over all held-out values. Zero prediction and persistence of the most recent noisy observation serve as reference forecasts. Model output is verified to be invariant to query labels and query masks.
- Multiplying predictions by the known inverse mixing transform yields source estimates. For each of the three named components, report clean waveform MSE and Pearson correlation over the same held-out trajectories and query times.
- Match all three learned absolute frequencies to all three true frequencies by sorting both lists, which minimizes the total absolute frequency distance in one dimension. The same matching fixes the decay assignments. Report frequency MAE and decay MAE at initialization and after training. No choice among excess modes is possible.
- `results/summary.json` reports mean and sample SD over independent training seeds. All five seeds are retained. The spread reflects training randomness on this fixed test sample.

## Reproduction on sigma

From the repository root, run the following to reproduce into a separate output directory. Set `run_dir` to an empty destination for a fresh run.

```bash
run_dir=/tmp/asoc-signal-recovery-reproduction
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 2024 2025 2026 2027 2028; do
    .venv/bin/python experiments/signal_recovery/run.py --seed "$seed" --output "$run_dir"
done
.venv/bin/python experiments/signal_recovery/summarize.py --output "$run_dir"
```

Per-seed JSON files include all validation scores, selected epochs, initial and fitted spectra, metrics, and hashes of the protocol, driver, model and loss. Each seed has a strict-loadable state dictionary and the complete test prediction array. The fixed first trajectory for seed 2024 is in `first_test_trajectory.npz` with its raw measurements, clean mixture, underlying sources, timestamps and predicted query values. The summary script regenerates the first trajectory and checks every initialization, reloaded checkpoint, test prediction archive, reported score and fitted spectrum before writing the aggregate.

## Results from the fixed protocol

All five DTAMI-C fits beat persistence on the 192 test trajectories. Mean clean-channel MSE was 0.08278 (sample SD 0.06069), against 0.49758 for persistence and 0.24614 for the zero predictor. After applying the known inverse mixing transform, the mean correlations with true components were 0.649, 0.797, and 0.807 in order of increasing frequency. Their seed-to-seed SDs were 0.447, 0.391, and 0.403.

The mean one-to-one frequency MAE changed from 0.9800 at initialization to 0.8694 cycles/unit after training, improving in four seeds. Mean decay MAE changed from 0.5511 to 0.4460 per time unit, improving in three seeds. Clean waveforms therefore contain recoverable information under this task, but physical mode recovery varies strongly by seed. The validation-selected epochs were 100, 100, 100, 100, and 99 under the limit of 100. The experiment does not establish convergence of the optimizer or exact parameter identification.

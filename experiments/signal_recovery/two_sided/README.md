# Two-sided interpolation of a contiguous missing block

Each trajectory contains 24 noisy three-channel observations on [0, 0.8), eight queries on [0.8, 1.2), and 12 noisy observations on [1.2, 2.0). Both sides are visible in this experiment. All eight interior vectors are withheld from both encoders. Physical timestamps are irregular and strictly ordered. All sides, splits, queries, true sources, noise realizations and seeds coincide with the parent signal-recovery study.

## Model and baselines

One freshly initialized instance of the public, guarded DTAMI-C adapter uses six hidden units (three conjugate pairs). The first pass ingests the left observations in increasing time and predicts each query. The second pass ingests the right observations in reverse order using negated physical timestamps, predicts the reversed queries and restores their physical ordering. If the nearest observed bracket endpoints are L and R, the weight of the forward prediction at t is (R−t)/(R−L); the reverse prediction receives the complementary weight. The two passes share all weights. The model learns to interpolate directly by differentiating the loss of the blended predictions. The Parseval basis penalty and guarded optimizer hook each apply once per update. Time reversal here changes the direction of the input clock. It does not impose the exact physical inverse dynamics; fitted decay rates in particular need not identify the simulator.

The deterministic linear control uses the same weights on the noisy endpoint observations. The causal control reloads the public adapter trained only on prefixes in the parent directory and reproduces its exact stored predictions on these same targets. It has access to the left side only. In both learned methods six hidden units and the correct number of modes are supplied in advance. With two passes the two-sided rule uses additional computation and observations.

## Evaluation and reproduction

Training, validation and test contain 384, 96 and 192 independently generated trajectories. The five fresh training seeds share fixed splits; the common training and validation values include noise. The first epoch attaining minimum noisy validation MSE determines the checkpoint under the fixed budget of 100 epochs and patience of 15. Test labels enter the evaluator only. Inputs and outputs use raw simulator units.

Clean channel MSE, constituent waveform MSE and correlation, and complete one-to-one frequency and corresponding decay matches follow the parent protocol. Component scoring uses the simulator's known orthogonal inverse mixing matrix in the evaluator. Descriptive mean and sample SD summarize the five training seeds on the same held-out trajectories. Differences between a two-sided estimate and each comparator are also reported per paired seed. The two-sided estimate is required to remain unchanged under dummy query labels and query masks, and to change when another trajectory's observed values replace either context. Strictly ordered context/query times are checked throughout.

From the public repository root, use a fresh output directory to reproduce the five runs. The parent causal study's matching checkpoints are required for its paired control.

```bash
output_dir=/tmp/asoc-two-sided-reproduction
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 2024 2025 2026 2027 2028; do
    .venv/bin/python experiments/signal_recovery/two_sided/fit.py --seed "$seed" --output "$output_dir"
done
.venv/bin/python experiments/signal_recovery/two_sided/summarize.py --output "$output_dir"
```

The verifier reloads all ten learned checkpoints, reproduces the combined prediction arrays and all three models' reported scores, checks target exclusion and dependence on both contexts, and verifies the first-trajectory figure data. Each seed has its own checkpoint, all test predictions, initial and fitted spectra, epoch trace, and source hashes. The fixed first test example from training seed 2024 has complete raw and clean tracks, component tracks, query times, both directional predictions, their weighted combination, linear interpolation and the past-only model prediction.

## Observed results

Mean clean-channel test MSE was 0.02691 (seed SD 0.02840), versus 0.28378 for linear interpolation and 0.08278 (SD 0.06069) for the matched one-sided fits. All five two-sided fits beat linear interpolation and four beat their paired one-sided fit. The mean paired difference from the one-sided control was −0.05587 (SD 0.04879).

The three mean component correlations were 0.928, 0.973 and 0.918. One-to-one frequency MAE fell from 0.9800 to 0.7127 cycles/unit and improved in all five fits. Decay MAE increased from 0.5511 to 1.0905 per time unit on average and improved in only two fits. Accurate interpolation of these known waveforms does not establish recovery of their physical damping. Validation-selected epochs were 99, 100, 100, 98 and 100.

Replacing the observed values on either side with values from another trajectory changed the predictions on each seed. The mean absolute changes were 0.359 for the left context and 0.291 for the right context; replacing query labels and query masks left every prediction bitwise identical.

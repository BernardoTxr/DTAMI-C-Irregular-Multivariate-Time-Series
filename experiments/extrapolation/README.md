# Archived synthetic extrapolation studies

These experiments preserve earlier synthetic comparisons of forecast extrapolation. The repository also retains a separate [USHCN horizon archive](../ushcn_horizon/README.md). The manuscript's current USHCN experiment measures accuracy, model size and GPU memory on the three-timestamp forecasting task. [Current USHCN comparison](../ushcn_efficiency/README.md)

## Undamped spring-chain benchmark

The archived benchmark compares DTAMI-C, a time-aware GRU, ODE–RNN, t-PatchGNN and APN on four coupled undamped masses against an analytic conditional error floor. Training ends at one slow period and testing extends to four periods. The data generator, five-seed checkpoints and publication commands remain available. [Spring-chain results and reproduction](spring_chain/README.md)

## Historical single-frequency pilot

This study trains the public repository's native guarded forecasting adapter on a weakly damped circular oscillator. The training and validation forecast leads end at one physical time unit. Test forecasts extend from the same observation cutoff to four time units. The generator uses independent training, validation and test series with random amplitude, phase, sampling jitter, missing coordinates and observation noise. All synthetic trajectories share one underlying frequency and damping rate. The clean future coordinates are labels. Each method sees exactly the same noisy prefix through time zero and subsequent query schedule.

The time-aware GRU receives observed coordinates, masks and elapsed time. At each future query its inputs are elapsed time and zero values/masks. The ODE–RNN alternates GRU measurement updates with a tanh neural vector field integrated by classical four-stage RK4, one step per irregular gap. At future times it integrates without measurement updates. Both learned comparators and guarded DTAMI-C have width 24. The exact trainable counts and selected epochs are in the summary. Persistence repeats the final noisy observed pair. Zero predicts the origin. No method receives future measurements. The experiment is conditional on one simulator and one fixed query spacing.

The protocol, model source and training/evaluation script are bound by frozen_sources.json. Native DTAMI-C supplies its training regularization, optimizer post-step, causal forward pass and analytic state propagation. Each checkpoint was selected on in-range validation error. Every fit finished before the held-out evaluations. Five seeds measure training variation on the same series splits, so inference across seeds is conditional on this dataset.

### Reproduce the pilot

From this directory, activate the repository Python environment and set PYTHONDONTWRITEBYTECODE=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, and CUDA_VISIBLE_DEVICES="". Use the source and dependency versions in the recorded metadata. The study already has a frozen source record; reuse it. In a separate reproduction checkout run:

    for seed in 2024 2025 2026 2027 2028; do
      ../../.venv/bin/python run.py fit --seed "$seed"
    done
    for seed in 2024 2025 2026 2027 2028; do
      ../../.venv/bin/python run.py evaluate --seed "$seed"
    done
    ../../.venv/bin/python summarize.py

Per-seed results include validation histories and selected checkpoint hashes, test MSE/NMSE, latent and decoded endpoint discrepancies, and per-trajectory errors. The summary in results/summary.json aggregates per-seed scores and paired differences with a 95% Student-t interval (4 df). Deterministic baselines do not vary across training seeds. The example in results/example.json contains the first held-out trajectory and the five predictions for seed 2024, selected by index before inspecting its outputs. Zero-normalized MSE divides each trajectory's MSE by its clean target energy in the same lead band. The state-composition test compares one native analytic update against two, four or eight equal substeps from the identical final prefix state. It supplies empirical discrepancies for the tested horizons, checkpoints and states.

### Pilot results

Mean test NMSE across the five training seeds is shown below. The windows are forecast leads in physical time units after the last observation.

| Method | (0, 1] | (1, 2] | (2, 4] |
| --- | ---: | ---: | ---: |
| Guarded DTAMI-C | 0.00397 | 4.602 | 23.925 |
| Time-aware GRU | 0.00279 | 0.00468 | 0.0240 |
| ODE–RNN | 0.00408 | 0.07499 | 1.216 |
| Persistence | 2.547 | 2.237 | 2.161 |
| Zero | 1.000 | 1.000 | 1.000 |

DTAMI-C fits the training-range leads. Its long-range error is highly seed dependent. In seed order 2024–2028 its far-band NMSE is 0.424, 94.891, 2.447, 16.318, and 5.545. The time-aware GRU has smaller far-band error in each matched training seed. The seed-2024 trajectory plotted from example.json belongs to the lowest far-band DTAMI-C seed.

At a lead of four, eight native substeps and one direct step disagree by a mean relative latent-state error of 0.0000447. Their decoded RMS discrepancy is 0.000278 times the clean endpoint RMS. This experiment distinguishes accurate composition of a learned temporal rule from recovery of the simulator's future trajectory. The data cover one underlying frequency and damping factor, fixed target spacing, and a common training budget.

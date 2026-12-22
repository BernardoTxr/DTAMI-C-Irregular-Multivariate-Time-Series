# Peak-initialized recovery on two independently drawn spectra

This replication trains a fresh guarded two-sided DTAMI-C model on each of the two previously defined synthetic corpora. Each corpus has an independently drawn shared frequency triplet, 384 training trajectories, 96 validation trajectories, and 192 test trajectories. The three seeds 2024–2026 are paired across corpora. [Corpus generation and splits](../../spectrum_shift/protocol.json)

The classical variable-projection estimator supplies three spectral centers for each corpus, using its own 36 visible noisy timestamps per training trajectory. Its shared frequencies and decay rates were fit across all 384 training series. Only its three fitted frequencies enter the neural initialization. The simulator's physical parameters define the data and the final recovery scores. The initialization factory receives solely the training-derived centers and an independent jitter RNG. [Classical fitted centers](../../classical_reference/results/spectrum_shift/)

Each native mode starts at its estimated center plus independent uniform jitter within ±0.5 cycles per unit. The three draws use NumPy PCG64 seeded with the training seed plus 84171, and recur exactly for that paired seed across corpora. The model stores angular rates in radians per unit. Every other initial parameter, including the modal radii, matches the original unmodified native initialization under that seed. The two directions share model weights. All trainable parameters can change during training, including the three angular rates. [Frozen intervention](protocol.json)

The shared Adam learning rate, shuffled minibatches, two-sided interpolation rule, post-optimizer safeguard, validation-triggered learning rate reduction, second plateau stop and earliest minimum-validation checkpoint match the original peak-based corpus fits. The same [training engine](../../validation_patience/engine.py) is imported. Both-sided visible observations are used to predict eight interior queries. Each user-specified corpus contributes only the three new peak-initialized fits to this replication.

## Reproduce

From the repository root:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
    driver=experiments/signal_recovery/frequency_initialization/shifted/run_shift.py
    run_dir=$(mktemp -d)
    for corpus in A B; do
      for seed in 2024 2025 2026; do
        .venv/bin/python "$driver" fit --corpus "$corpus" --seed "$seed" --output "$run_dir"
      done
    done
    .venv/bin/python "$driver" evaluate --output "$run_dir"

Evaluation reads all six completed fits before generating test data. It verifies the source and checkpoint hashes, validation traces, the native initialization hashes and equality of paired jitters. It independently reloads each checkpoint and checks prediction equality, dependence on both visible contexts, and invariance to perturbing hidden query values and masks. Each run stores its validation history, checkpoint, complete test predictions and per-trajectory MSE.

The [summary](results/summary.json) groups results by corpus and seed. Both initial and selected records carry the original native parameter order in frequency_by_mode and the sorted frequencies in frequency. Follow the same native index for visualizing individual mode motion. Use sorted one-to-one matching for error against the three generating frequencies. A fit passes the threshold only if all three absolute errors are no greater than 0.125 cycles per time unit.

## Verified results

Frequency MAE fell from 0.22670 to 0.11087 cycles/unit on corpus A and from 0.22650 to 0.10454 on corpus B. No fit started with all three modes inside the tolerance. One of three fits reached it on each corpus (seed 2025 in both). Mean clean gap MSE was 0.001524 (sample SD 0.000575) on A and 0.001728 (SD 0.000601) on B. Linear interpolation scored 0.412169 and 0.182603, respectively.

The table follows each of the three native mode parameters from initialization to its validation-selected checkpoint. Values are cycles per time unit.

| Corpus | Seed | Initial modes (1, 2, 3) | Selected modes (1, 2, 3) | All three within 0.125 | Clean gap MSE |
| --- | ---: | --- | --- | --- | ---: |
| A | 2024 | 1.7272, 2.7741, 3.1802 | 1.7236, 2.6322, 3.2126 | No | 0.002178 |
| A | 2025 | 1.6652, 2.9812, 3.9318 | 1.7716, 2.7668, 3.7271 | Yes | 0.001296 |
| A | 2026 | 1.9443, 3.1487, 3.5125 | 1.7833, 2.8708, 3.6168 | No | 0.001098 |
| B | 2024 | 0.7545, 1.6012, 3.4373 | 0.4638, 1.4459, 3.7818 | No | 0.002402 |
| B | 2025 | 0.6925, 1.8083, 4.1888 | 0.6896, 1.5953, 3.9176 | Yes | 0.001245 |
| B | 2026 | 0.9716, 1.9758, 3.7695 | 0.8182, 1.7227, 3.8941 | No | 0.001539 |

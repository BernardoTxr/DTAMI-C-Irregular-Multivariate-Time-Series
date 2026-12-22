# Recovery across two independently drawn spectra

This study asks whether fitted modal frequencies follow a change in the generating spectrum. Each corpus has one spectrum shared across trajectories. Every model is trained from scratch in its own corpus. See [the pre-fit protocol](protocol.json) for the sampling, stopping and scoring rules.

Using NumPy PCG64 seed 726581, the first two uniform triplets on [0.6, 4.4] with adjacent gaps of at least 0.65 were (1.7211, 2.6837, 3.6632) and (0.7482, 1.5115, 3.9203) cycles per time unit. They were obtained after nine candidate draws. Data seeds are distinct across the six train/validation/test splits. The generator reproduces the parent [signal-recovery simulation](../run.py) bit-for-bit on all three original splits when supplied its original frequencies and seeds.

Both corpora use three conjugate pairs, shared weights in the two directions and the parent's distance-weighted interpolation. Fit seeds 2024–2026 are paired across corpora. Each fit uses one CPU thread. The [shared training routine](../validation_patience/engine.py) receives the observations and noisy targets, with one common Adam learning rate initially set to 0.003. Eight full-epoch validation checks without 1% improvement halve this rate once. A second such plateau stops fitting. The selected checkpoint has the lowest recorded validation MSE. The simulator's frequencies enter the data generation and post-fit scoring.

To rerun from the public repository root on sigma (six independent fits, up to four workers):

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
printf '%s\n' 'A 2024' 'B 2024' 'A 2025' 'B 2025' 'A 2026' 'B 2026' |
    xargs -P 4 -n 2 .venv/bin/python -u experiments/signal_recovery/spectrum_shift/experiment.py
.venv/bin/python experiments/signal_recovery/spectrum_shift/summarize.py
```

The [summary](results/summary.json) reports individual fits and corpus means. It verifies source hashes, strict checkpoint reloads, clean and linear interpolation errors, the validation trace including the reduction and stopping events, the absence of target leakage, and identical initial states for paired seeds. Each fit's JSON preserves all three initial and selected frequencies, frequency and decay errors, and its complete validation history. The primary recovery criterion requires all three frequencies to be within 0.125 cycles per unit time. This tolerance was specified in advance as a reporting threshold. The two corpora and three fits per corpus limit conclusions about other spectra or optimization seeds.

## Results

| Corpus | Initial frequency MAE | Fitted frequency MAE | All three within tolerance | Clean gap MSE | Linear interpolation MSE |
|---|---:|---:|---:|---:|---:|
| A | 0.8622 | 0.2806 | 0/3 fits | 0.001675 | 0.412169 |
| B | 1.3070 | 0.4984 | 0/3 fits | 0.005165 | 0.182603 |

Means cover the three paired initialization seeds. All six fits improved on linear interpolation of the waveform. Five of the 18 individual frequency estimates met the prespecified tolerance. Of the nine paired frequency changes between corpora (three modes and three shared initializations), seven moved in the direction of the true change. Because each model was fitted to its own corpus, these comparisons measure whether independently estimated spectra track the generator. They do not measure zero-shot transfer. The [verified summary](results/summary.json) contains every per-mode error and seed result.

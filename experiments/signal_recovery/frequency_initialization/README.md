# Training-data-informed frequency initialization

This experiment asks whether seeding the three angular frequencies from a training-data spectral estimate improves frequency identification or gap predictions at the same validation-driven training schedule. It uses the two-sided guarded DTAMI-C model on the original synthetic signal corpus. Its matched control is the [ordinary initialization with the same validation stopping rule](../validation_patience/README.md).

## Spectral prior

The [classical reference](../classical_reference/README.md) jointly estimated three frequencies and decay rates from the visible, noisy time series in the 384-trajectory training split, using both the left and right contexts. It assumed three shared damped sinusoids and fit a separate set of linear coefficients for each trajectory and observed channel. Its frequency estimates were 1.000120, 2.249959 and 3.749976 cycles per physical time unit. The initialization driver reads the three entries under model.f from the hashed [training-fit record](../classical_reference/results/fit_two_sided.json). The simulator frequencies, known mixing matrix, true rates and held-out examples are absent from this initialization input.

Each training seed creates the native model under its ordinary PyTorch seed before changing only theta. For each of the three centers, a separate NumPy PCG64 stream seeded with the training seed plus 84171 adds independent uniform jitter in [−0.5, 0.5] cycles per unit. The half-width equals 1/T for the two-unit record. The model stores 2π times each resulting frequency in radians per unit. It starts with the original latent basis, radii, recurrent weights, readout, and all other tensors. Angular rates remain free to move during training. Hash checks compare every other tensor to the paired blind initialization and verify that the intervention preserves the PyTorch RNG state. [Frozen protocol](protocol.json)

## Training and evaluation

The intervention reuses the established validation-patience training function without changing it. The five paired seeds are 2024–2028. The architecture, noisy supervision and split, shuffle order, batch size, Adam learning rate, gradient updates including the guarded post-step, and checkpoint rule match between conditions. The initial common learning rate is 0.003. Eight validation checks without a cumulative 1% improvement halve it once. A second such plateau stops training. The earliest absolute validation-MSE minimum selects the checkpoint, with no epoch ceiling. This measures a data-informed initialization under the same stopping rule; paired methods may stop after different numbers of updates.

All five fits are required before the driver scores the independent 192-trajectory cohort with data seed 44004. It compares all three matched frequencies at initialization and at the selected checkpoint, absolute errors against a tolerance of 0.125 cycles/unit for every mode, and clean held-out channel MSE. Reported paired intervals refer to training-seed differences on this fixed test cohort. The classical estimator supplies a separate identifiability reference with an explicit damped-sinusoid observation law. It estimates each test trajectory's linear coefficients from its visible observations.

## Reproduce

From the public artifact root, with the classical fit and blind control results available, use an empty output directory:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
    driver=experiments/signal_recovery/frequency_initialization/run_initialization.py
    run_dir=$(mktemp -d)
    for seed in 2024 2025 2026 2027 2028; do
      .venv/bin/python "$driver" fit --seed "$seed" --output "$run_dir"
    done
    .venv/bin/python "$driver" evaluate --output "$run_dir"

Each seed stores its learned weights, original and modified initialization hashes, initial angular rates and jitters, training trace, selected epoch, and artifact hashes. The summary includes the raw per-seed metrics, paired estimates and the standalone classical result on the identical test cohort.

## Results

| Initialization | Initial frequency MAE | Selected frequency MAE | Initially within tolerance on all three | Selected within tolerance on all three | Clean gap MSE on seed 44004 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary random initialization | 0.98001 | 0.41925 | 0/5 | 1/5 | 0.005244 |
| Jittered training-fit centers | 0.27232 | 0.10333 | 0/5 | 1/5 | 0.001318 |

Frequency MAEs are in cycles per time unit. The selected checkpoint with informed starts improves both scores in every matched seed. Its MSE is about 75% lower on average. Only seed 2025 places all three modes within tolerance in each arm. With informed starts, the lowest-frequency mode satisfies the tolerance in all five fits; the middle and upper modes each satisfy it in three and two fits, respectively. The 95% Student-t intervals across five paired seeds are [−0.6641, 0.0323] for informed minus blind frequency MAE and [−0.00832, 0.00047] for the corresponding MSE difference.

The standalone classical reference achieves frequency MAE 0.0000617 and MSE 0.000312 on the same held-out cohort. Its solution quantifies identifiability under the specified oscillator family. Jittering its estimated centers by half a cycle per time unit and optimizing the recurrent model improves average frequency estimation and waveform prediction while leaving the strict all-modes success count unchanged. The informed fits' trained frequency MAEs also fall below their own jittered starts in every seed. Selected informed checkpoints occur at epochs 166, 196, 174, 185 and 194. All five blind prediction arrays replay bit for bit against the independent validation-patience artifacts. [Full per-seed estimates and paired uncertainty](results/summary.json)

## Decay in the learned diagonal blocks

The simulator gives the three modes decay rates of 0.15, 0.45 and 0.75 per time unit in increasing frequency order. For an elapsed time Δ, each DTAMI-C rotation block scales the latent amplitude by exp(ρΔ), where ρ is the saved `log_radius` of that mode. The table therefore reports the fitted damping coefficient −ρ in the simulator’s convention, exp(−dΔ). Negative fitted damping indicates growth in the clock used by that pass.

| Observation access | Mixture | Mean fitted damping, low / middle / high frequency | Growing modes | Damping MAE |
| --- | --- | ---: | ---: | ---: |
| Two-sided | Original | −0.271 / −0.368 / −0.579 | 14/15 | 0.856 |
| Two-sided | A | −0.177 / −0.304 / −0.968 | 8/9 | 0.933 |
| Two-sided | B | −0.587 / −0.468 / −0.543 | 9/9 | 0.983 |
| Past-only control | Original | 0.055 / 0.359 / 0.611 | 2/15 | 0.110 |

Each checkpoint contributes three modes, matched by ascending fitted frequency. The two-sided model applies the same rates to positive elapsed intervals from each end of the gap. A physical oscillator that decays forward grows under exact time reversal. In the three two-sided fits that recovered all frequencies within the declared tolerance, all nine fitted blocks grew in their respective model clocks.

From the public artifact root, reproduce the [per-mode results](results/diagonal_decay.json) with the following command. The output includes the starting and selected decay for each native mode, generator targets, checkpoint hashes and mixture-level summaries.

    .venv/bin/python experiments/signal_recovery/frequency_initialization/diagonal_decay.py > /tmp/diagonal_decay.json

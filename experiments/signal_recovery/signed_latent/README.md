# Spectral refinement and two-sided interpolation

Section 4.1 tests whether DTAMI-C can refine three perturbed frequency estimates, fit their decay rates and interpolate a gap. The simulator mixes three damped oscillations with generating frequencies 1, 2.25 and 3.75 cycles per unit time and forward decay rates 0.15, 0.45 and 0.75 per unit time. Within each 2-unit trajectory, 24 observations precede the gap, 12 follow it and eight query timestamps fall inside it. The model receives the noisy observations and query times. The loss uses the noisy query values from the training trajectories as labels.

The model ingests the prefix in chronological order and the suffix in reverse chronological order using signed physical-time differences. For each query it independently transports both boundary states to the same physical time. The arithmetic mean of those two states passes through one linear readout. Both directions share parameters. The basis guard uses a coefficient of 0.5. The latent width is six, giving one spectral pair per generating mode. Before neural training, a three-component variable-projection fit on the visible, noisy training observations estimates frequency centers of 1.00012, 2.24996 and 3.74998 cycles per unit time. For each seed, an independent offset drawn uniformly from [−0.5, 0.5] cycles per unit time is added to each center. The radial rates are initialized independently of this spectral fit. [Saved training-set spectrum](../classical_reference/results/fit_two_sided.json)

The training and validation cohorts contain 384 and 96 independent trajectories. After each full epoch the shared validation engine calculates noisy gap MSE. Eight consecutive checks without at least 1% improvement relative to the most recent qualifying value halve the initial Adam learning rate of 0.003. A second such plateau stops training. Each fit restores the epoch with the globally lowest validation MSE. Five initializations use seeds 2024–2028. The 192 held-out trajectories use seed 44004.

From the repository root, the following commands reproduce the five fresh fits and score their checkpoints. Set the output to an empty directory for a new run.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
    driver=experiments/signal_recovery/signed_latent/run_signed.py
    run_dir=$(mktemp -d)
    for seed in 2024 2025 2026 2027 2028; do
      .venv/bin/python "$driver" fit --seed "$seed" --output "$run_dir"
    done
    .venv/bin/python "$driver" evaluate --output "$run_dir"

The [protocol](protocol.json) records the comparison and evaluation criteria. The [source checksums](frozen_before_fit.sha256) were recorded before training. Each fit record preserves the validation trajectory, starting-state hash, input hashes, checkpoint hash and model/driver provenance. Evaluation reloads each selected checkpoint, reproduces its validation loss, checks the latent mean and readout, changes each visible context independently, and verifies that replacing gap labels leaves predictions unchanged. It pairs each native mode with a generating mode by the ascending fitted frequencies. The learned forward decay rate equals minus the log-radius. Per-seed files report initial and final values using native IDs. The clean and noisy waveform errors are MSEs over all 192 test series, eight interior queries and three observed channels.

Figure 2 selects the 10th- and 90th-percentile channel-1 gap RMSE across the 192 test trajectories for training seed 2024, using nearest ranks and breaking ties by trajectory index. The adjacent tables pair starting and fitted frequencies and signed forward radial rates by mode for all five training seeds. From the repository root, reproduce the examples and figure with the following commands.

    .venv/bin/python experiments/signal_recovery/signed_latent/figure_examples.py
    .venv/bin/python experiments/plot_current_studies.py --study signal_recovery --output-dir /tmp/asoc-figures

The plot command uses `pdflatex` on the executable search path to assemble the standalone figures. To regenerate only the plots and LaTeX table data, append `--panels-only`.

## Gap interpolation and parameter estimates

The five signed-latent fits achieved a mean clean gap MSE of 0.000939 (sample SD 0.000160), compared with 0.278378 for linear interpolation. Mean noisy gap MSE was 0.003395 (SD 0.000176).

The three training-set frequency centers had mean absolute error 0.000062 cycles per unit time before perturbation. Across the 15 seed–mode pairs, mean absolute frequency error was 0.27232 after perturbation and 0.01482 after DTAMI-C training. All five fits placed all three modes within 0.125 cycles per unit time of their generating frequencies. Mean absolute decay error fell from 0.49004 to 0.04966 per unit time. All 15 fitted modes decayed in the forward direction. The mean fitted forward radial rates at increasing frequencies were −0.230, −0.480 and −0.712, against generating rates of −0.150, −0.450 and −0.750.

The [native mode table](results/mode_parameters.csv) contains all 15 starting and fitted frequencies and signed forward radial rates (ρ). Positive ρ indicates growth and negative ρ indicates decay. The [checkpoint summary](results/summary.json) instead expresses decay as −ρ, so that a damped source has positive decay. From the repository root, regenerate the native mode table with the following command.

    .venv/bin/python experiments/signal_recovery/signed_latent/export_mode_table.py

## USHCN basis regularization

Appendix B reports aggregate forecast and structural metrics across five USHCN training seeds for each of four regularization coefficients. It also gives test MSE and relative composition error for each individual fit. Rebuild the appendix tables from the repository root with the following command.

    .venv/bin/python experiments/signal_recovery/signed_latent/export_appendix.py

The result is [appendix_recovery.tex](results/appendix_recovery.tex). Use `--output PATH` to write the manuscript include directly.

# Archived experiment on forecasting an undamped four-mass spring chain

How far beyond its training horizon can a model forecast four coupled oscillations from partial, noisy position measurements? The system conserves energy and has four distinct frequencies. Their superposition produces position trajectories that continue oscillating throughout the test window. [Data-generating equations and oracle](DATA.md)

Training and validation use 384 and 96 independent trajectories with target times through one period of the slowest mode. The test set contains 256 new trajectories with target times through four periods. Every method receives the same 64 irregular timestamps in the three-period history and two noisy mass positions per timestamp. Velocities are hidden. The 128 future queries are equally spaced and receive no observations. [Protocol](protocol.json) · [Data generator](data.py)

## Results

Clean position MSE is averaged over test trajectories, all four masses and the query times in each band. Parentheses give the sample standard deviation over five training seeds on the same splits. The reference forecasts are deterministic. [Verified scores at all 128 leads and in each band](results/benchmark_summary.json)

| Method | (0, 1] periods | (1, 2] periods | (2, 4] periods |
| --- | ---: | ---: | ---: |
| DTAMI-C | 0.0153 (0.0105) | 0.451 (0.521) | 2.519 (2.492) |
| Time-aware GRU | 0.480 (0.119) | 0.494 (0.115) | 0.534 (0.109) |
| ODE–RNN | 0.748 (0.004) | 1.238 (0.285) | 8.675 (5.612) |
| t-PatchGNN | 0.160 (0.089) | 3.393 (1.306) | 6.567 (3.196) |
| APN | 0.99674 (0.00006) | 0.99390 (0.00019) | 0.99187 (0.00106) |
| Persistence | 2.004 | 1.959 | 1.986 |
| Zero | 0.997 | 0.994 | 0.991 |
| Oracle posterior mean, realized test MSE | 0.0006481 | 0.0006488 | 0.0006485 |
| Oracle minimum conditional expected MSE | 0.0006471 | 0.0006471 | 0.0006468 |

DTAMI-C had the lowest mean MSE among the five learned models in the first two bands, with substantial variability across seeds in the second band. The time-aware GRU gave the lowest mean MSE in the farthest band. APN's mean MSE was within 0.002 of the zero predictor in each band. Across the five DTAMI-C fits, splitting a forecast into two, four or eight transitions gave a relative endpoint state discrepancy below 0.00020 at the tested horizons. This measures agreement between propagation schedules for the same fitted dynamics. Accurate extrapolation also requires those dynamics to track the physical trajectory. [Recurrent results and per-seed diagnostics](results/recurrent/)

The oracle uses the true modes, coefficient prior and noise variance, and conditions on the same measurements as the predictors. Its floor averages conditional posterior variance, whereas its realized MSE uses the sampled clean test trajectories. The mean squared distance between a model's prediction and the oracle mean gives its conditional excess expected MSE. [Learned model specifications](learned_baselines.md) · [Oracle calculations](oracle.py)

## Reproduction

Start a Bash shell in the public repository root with its Python dependencies installed in `.venv`. The three recurrent models use the CPU. The t-PatchGNN and APN runs used CUDA. The editable table and figure use LaTeX with `booktabs` and PGFPlots. To verify the archived predictions and regenerate the publication assets directly, run the following.

```bash
study=experiments/extrapolation/spring_chain
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python "$study/summarize_benchmark.py"
.venv/bin/python experiments/plot_current_studies.py --study extrapolation --output-dir /tmp/spring-chain-figures
```

The output contains the standalone figure `extrapolation_current.pdf`, the editable figure source `extrapolation_panels.tex`, its lead profiles `spring_chain_leads.dat` and the editable table `spring_chain_mse.tex`. Pass `--panels-only` to write the sources without compiling the PDF.

To regenerate the data, fit all models and evaluate them from scratch, create a working copy with an empty benchmark results directory. This retains the published checkpoints in the original repository. The shell commands below start at the original repository root and use its installed environment.

```bash
study=experiments/extrapolation/spring_chain
artifact=$(pwd)
run_root=$(mktemp -d)
rsync -a --exclude='/.git/' --exclude='/.venv/' --exclude="/$study/results/" "$artifact/" "$run_root/"
ln -s "$artifact/.venv" "$run_root/.venv"
cd "$run_root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

.venv/bin/python "$study/oracle.py"
for model in dtami gru ode; do
  for seed in 2024 2025 2026 2027 2028; do
    .venv/bin/python "$study/recurrent.py" fit --model "$model" --seed "$seed"
  done
done
.venv/bin/python "$study/recurrent.py" evaluate
for seed in 2024 2025 2026 2027 2028; do
  .venv/bin/python "$study/train_tpatchgnn.py" train --device cuda --seed "$seed"
done
.venv/bin/python "$study/train_tpatchgnn.py" evaluate --device cuda
.venv/bin/python "$study/train_apn.py" train --device cuda
.venv/bin/python "$study/train_apn.py" evaluate --device cuda
.venv/bin/python "$study/summarize_benchmark.py"
.venv/bin/python experiments/plot_current_studies.py --study extrapolation --output-dir "$run_root/figures"
```

The neural training runs check validation MSE after every epoch. A cumulative 1% relative improvement resets patience. Eight checks without that improvement halve the learning rate once. A second such plateau stops fitting. Final evaluation reloads the earliest checkpoint attaining the minimum validation MSE. [Recurrent training protocol](recurrent_protocol.json) · [t-PatchGNN training adapter](train_tpatchgnn.py) · [APN protocol](apn_protocol.json)

## Files

| Files | Contents |
| --- | --- |
| [data.py](data.py), [protocol.json](protocol.json), [DATA.md](DATA.md) | Deterministic split generation, observed inputs, clean targets and physical units |
| [oracle.py](oracle.py), [oracle scores](results/oracle.json), [oracle forecasts](results/oracle_test.npz) | Conditional mean and variance, realized oracle MSE, zero and persistence references |
| [recurrent.py](recurrent.py), [recurrent results](results/recurrent/) | DTAMI-C, time-aware GRU and ODE–RNN fits, validation traces, checkpoints, and per-seed prediction archives |
| [train_tpatchgnn.py](train_tpatchgnn.py), [t-PatchGNN results](results/tpatchgnn/) | Native PyOmniTS adapter, five trained checkpoints, validation histories and test forecasts |
| [train_apn.py](train_apn.py), [APN results](results/apn/) | Native PyOmniTS adaptive patch model, five trained checkpoints, validation histories and test forecasts |
| [summarize_benchmark.py](summarize_benchmark.py), [benchmark summary](results/benchmark_summary.json) | Checkpoint and forecast hashes, independent rescoring, per-lead and per-band MSE, conditional excess risk |
| [Publication generator](../../plot_current_studies.py) | Editable LaTeX table and PGFPlots figure |

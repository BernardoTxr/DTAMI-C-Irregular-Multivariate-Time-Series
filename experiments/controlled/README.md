# DTAMI-C controlled experiment

This directory reproduces the bounded controlled study for **DTAMI-C**
(Decoupled Time Advancement and Measurement Ingestion with Complex modes).
It is self-contained and uses only public dependencies.

The experiment samples irregular observations from three-component damped
sinusoids with fixed frequencies and decay rates. Half of the in-range points
are supplied as context and the remaining observed points are interpolation
targets. The scope deliberately excludes unseen-gap, block-interpolation, and
long-horizon extrapolation claims.

## Environment

From the repository root, install the small experiment-specific dependency
set in a clean environment:

```bash
python3 -m pip install -r experiments/controlled/requirements.txt
```

The frozen publication records report Python 3.12.3 and PyTorch 2.14.0+cpu.
That environment record is retained verbatim with the evidence. The public
reproduction environment is pinned separately above to the available stack on
which the self-contained port was checked against the original implementation:
Python 3.12.3, PyTorch 2.9.1+cpu, NumPy 2.1.3, SciPy 1.16.3, and scikit-learn
1.8.0. A one-seed quick run produced exactly equal predictive metrics on all
five model paths after excluding wall-clock fields and normalizing only the
proposed model's machine identifier. Newly generated outputs record the active
software versions and SHA-256 hashes of the implementation files.

## Verify the paper evidence

The fastest audit does not retrain models:

```bash
python3 experiments/controlled/verify_frozen_results.py
python3 experiments/controlled/make_figure.py
```

The verifier recomputes summaries and the paper's paired accuracy and
efficiency claims from run-level records. The figure command creates PDF and
PNG files under `experiments/controlled/figures/` from the frozen JSON.

## Reproduce the main experiment

```bash
python3 experiments/controlled/run_experiment.py
```

This runs seeds 2024--2028 for DTAMI-C, GRU, GRU with time encoding, and
ODE-RNN, plus deterministic last-observation carry-forward. It uses 150 epochs,
early-stopping patience 20, width 32, beta 0.5, and the fixed data/mask
protocol. Partial results are saved after each model--seed pair. Resume an
interrupted run with `--resume`.

Generated outputs go to `results/reproduced/`, which is intentionally ignored.
Use a separate output path if you want to retain several runs. A short
end-to-end check is available:

```bash
python3 experiments/controlled/run_experiment.py --quick
```

Quick outputs are marked and are rejected by the publication figure script.

## Reproduce the beta study

```bash
python3 experiments/controlled/run_beta_study.py
```

This holds the protocol fixed, runs beta in `{0, 0.1, 0.5, 1.0}` with seeds
2024--2026, and writes both individual results and a combined table. Use
`--quick` only to exercise the pipeline.

## Reproduce the inference benchmark

```bash
python3 experiments/controlled/benchmark_inference.py
```

The benchmark fixes PyTorch to one CPU thread, performs five warm-up passes,
then reports the median and interquartile range over 30 complete test-set
passes. Freshly initialized weights are intentional because parameter values
do not change any measured execution path. Absolute timings are
hardware-dependent.

## Interpretation

Frequency and decay-rate matching are representation diagnostics, not system
identification guarantees. The ingestion cell is nonlinear and the latent
state has more modes than the simulator, so good interpolation does not imply
recovery of the generating parameters.

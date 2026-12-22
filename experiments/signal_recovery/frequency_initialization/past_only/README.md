# Prefix-only control with training-estimated initial frequencies

The trained predictor sees only the 24 irregular three-channel prefix observations and the eight query timestamps. It receives no future observations and no clean simulator frequencies or damping rates. The three initialization centers are read from the classical estimator's [prefix-only training fit](../../classical_reference/results/fit_prefix.json). That fit used visible noisy prefixes from the 384 training trajectories and supplied centers 1.000745, 2.249911 and 3.749785 cycles per unit.

Each seed adds exactly the same three random frequency perturbations as its paired two-sided fit. The perturbations are uniform within ±0.5 cycles per unit. The initialization routine changes only angular frequency parameters. All other initial weights, per-seed minibatch shuffles, training/validation tracks, noisy training targets, single Adam initial learning rate of 0.003, Parseval and guarded updates, and validation reduction/stopping rules match. The two arms use center estimates appropriate to their different observation access. Both train from scratch, and either may stop after a different number of updates.

All five completed prefix checkpoints are required before scoring the fresh 192-trajectory holdout with seed 44004. The forecast ignores all gap target values; they enter the test evaluator separately. The runner reloads each saved checkpoint strictly, replays the initialization, verifies the same perturbations and non-frequency initial weights as the two-sided fit, checks invariance to query labels, and recomputes paired clean MSE against the verified two-sided prediction archive.

## Reproduction on sigma

From the repository root, choose a fresh output directory and use the repository Python environment.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
driver=experiments/signal_recovery/frequency_initialization/past_only/run_control.py
output_dir=$(mktemp -d)
.venv/bin/python "$driver" check
for seed in 2024 2025 2026 2027 2028; do
    .venv/bin/python "$driver" fit --seed "$seed" --output "$output_dir"
done
.venv/bin/python "$driver" evaluate --output "$output_dir"
```

Per-seed records include the initialization, center hashes, validation traces, stopping epochs and checkpoint hashes. Prediction archives preserve per-trajectory errors in both arms. [Frozen protocol](protocol.json)

## Results

The five prefix-only fits had mean clean gap MSE 0.00094527 (across-seed SD 0.00008722). Their paired two-sided fits averaged 0.00131786 (SD 0.00016296). In every pair the prefix-only fit had lower MSE; the mean difference, two-sided minus prefix-only, was 0.00037259 (SD 0.00010654). Prefix-only mean frequency MAE was 0.01601 cycles/unit (SD 0.00748). All three frequencies lay within 0.125 cycles/unit of truth in each of the five prefix-only fits. The two-sided fits met that criterion in one seed. These comparisons concern this shared-spectrum simulator, the respective information-matched center estimates and the particular two-pass combination. [Verified results and paired predictions](results/summary.json)

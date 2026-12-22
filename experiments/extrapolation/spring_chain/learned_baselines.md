# Additional neural baselines for the spring chain

The learned baselines receive the same noisy, irregular, partially observed history. Clean positions at 32 query times through one slow period supply training and validation targets. The trained models predict clean positions for four periods on independently generated test trajectories. [Shared data loader](data.py) · [Benchmark protocol](protocol.json)

## APN

APN learns separate patch boundaries for each observed variable. It aggregates irregular measurements within each patch, combines the patch representations with a learned query, and decodes each future time with a multilayer perceptron. We use the PyOmniTS implementation distributed with this artifact. Its source file is byte-identical to `models/APN.py` in the manuscript's pinned PyOmniTS revision `47d8a2ff774e`. [AAAI 2026 paper](https://ojs.aaai.org/index.php/AAAI/article/view/39563) · [APN source](../../../models/APN.py) · [Artifact manifest](../../../ASOC_MANIFEST.json)

Each mass has eight adaptive patches, hidden width 24 and a 16-dimensional time embedding. The model has 5,117 trainable parameters. The fixed transform `(t + 3) / 3` maps the three-period history to the native patch domain `[0, 1]`. The same transform applies to every trajectory and every forecast time, including leads beyond training. Each prediction uses only its query time and the encoded history. Training minimizes squared error at the 32 short-horizon query times. The trained model directly decodes the 128 test times from the same observed prefix. [APN benchmark protocol](apn_protocol.json)

Five fits used Adam at an initial learning rate of 0.003, batch size 32 and gradient clipping at norm 1. Validation patience selected epochs 1, 2, 2, 3 and 1 for seeds 2024–2028. The saved checkpoints reproduced their selected validation scores. The evaluation also checked that predictions at selected query times agreed when the other queries were omitted, and that changing masked input values or dummy future values left predictions unchanged. Test MSE (sample SD) was 0.99674 (0.00006), 0.99390 (0.00019) and 0.99187 (0.00106) in the three lead bands. [Training and evaluation](train_apn.py) · [Per-seed results](results/apn/)

## t-PatchGNN

The [training adapter](train_tpatchgnn.py) imports the [native PyOmniTS implementation](../../../models/tPatchGNN.py). It uses width 24, eight patches of eight events, one graph layer, two attention heads, a 16-dimensional learnable time embedding and node embedding dimension 10. The shared input-time scale is the mean inter-event interval in the training histories, applied to all context and query times. Future values enter only the external clean training loss. At inference the native model receives dummy tensor values to specify the requested shape and reads the actual query timestamps.

Five fits use seeds 2024–2028, Adam at an initial rate of 0.003, batch size 32 and gradient clipping at norm 1. Validation is checked once per epoch. Eight checks without a cumulative relative 1% improvement halve the learning rate once. A second such plateau stops fitting. The earliest absolute validation-MSE minimum selects the checkpoint, including improvements smaller than 1%. All five selected checkpoints were frozen before scoring the test trajectories. They reproduce the saved validation MSEs, their predictions are invariant to substituted dummy future values, and predicting a subset of query times reproduces the corresponding forecasts.

Mean test MSE (sample SD over training seeds) was 0.1597 (0.0885), 3.3934 (1.3060) and 6.5669 (3.1962) in the three consecutive bands. The [per-seed files](results/tpatchgnn/) contain the full validation traces, checkpoints, 128-lead profiles and predictions.

## Reproduction

The benchmark guide includes the commands for fitting and evaluating every model in a new working directory. The following commands run the two PyOmniTS models and direct their outputs to a temporary directory. The supplied checkpoints used CUDA. [Full benchmark reproduction](README.md)

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1
    study=experiments/extrapolation/spring_chain
    dest=$(mktemp -d)
    for seed in 2024 2025 2026 2027 2028; do
      .venv/bin/python "$study/train_tpatchgnn.py" train --device cuda --seed "$seed" --output "$dest/patch"
    done
    .venv/bin/python "$study/train_tpatchgnn.py" evaluate --device cuda --output "$dest/patch"
    .venv/bin/python "$study/train_apn.py" train --device cuda --output "$dest/apn"
    .venv/bin/python "$study/train_apn.py" evaluate --device cuda --output "$dest/apn"

# Archived spring-chain linear state-space experiment

This directory preserves the earlier deterministic continuous-time linear Gaussian fit to the four-mass dataset. The other numerical results and reproduction commands from that synthetic experiment are in the [archived spring-chain benchmark guide](../../spring_chain/README.md).

The original location was `experiments/extrapolation/spring_chain/`. The fit, recorded hashes and `results/linear_ssm/` outputs retain their original names and contents. The [source-hash record](linear_ssm_sources_before_fit.sha256) refers to the original repository-relative paths. Copies of [data.py](data.py) and [protocol.json](protocol.json) preserve the inputs used by the archived program.

The [archived fit](fit_linear_ssm.py) estimates a linear state space by subspace identification from four-step windows of clean training trajectories, then converts the learned one-step transition to a continuous-time generator. It estimates observation noise and the initial-state prior on training data. The [selection record](results/linear_ssm/selection.json) contains the validation scores for each attempted order. The [held-out record](results/linear_ssm/fit.json) contains the lead and band scores and hashes of the selected parameters and predictions.

To replay the archived fit in a separate output directory, run the following from the public repository root.

```bash
archive=experiments/extrapolation/archive/spring_chain_linear_ssm
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python "$archive/fit_linear_ssm.py" fit --output "$out"
.venv/bin/python "$archive/fit_linear_ssm.py" evaluate --output "$out"
```

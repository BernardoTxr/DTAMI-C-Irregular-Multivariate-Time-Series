# Sparse interpolation on the Shukla and Marlin synthetic data

This experiment evaluates DTAMI-C on the univariate radial-basis-function (RBF) generator in Appendix A.6.1 of Shukla and Marlin (ICLR 2022). Each trajectory draws ten independent standard-normal coefficients. A normalized Gaussian kernel with bandwidth parameter 120 interpolates them, and each measurement receives independent Gaussian noise with standard deviation 0.1. Time is bounded by the unit interval. The signal amplitude has no such bound. [Paper](https://openreview.net/pdf?id=Az7opqbQE-3)

| Protocol | Measurement times | Reference times | Training context | Test context |
|---|---|---|---|---|
| Paper equations | 50 from 0.02 to 1 at intervals of 0.02 | 0.1, 0.2, …, 1 | Uniform count 3–10 | Fixed draw of 3–10 |
| Executed notebook | 51 from 0 to 1 at intervals of 0.02 | Ten equally spaced from 0 to 1 | Uniform count 3–9 | 25 of 51 |

Both protocols generate 2,000 independent trajectories with data seed 0. Both use the authors’ 1,600/400 trajectory split (split seed 42). Training resamples context locations each epoch. DTAMI-C fits at initialization seeds 2024–2028 use 1,280 trajectories to select the epoch on a disjoint set of 320, with patience 10. A fresh model is then initialized with the same seed and fitted for that length on all 1,600 trajectories. All hidden noisy values enter the pointwise MSE and MAE, including those outside the observed time span. The model uses both directional states at bracketed times and the available state elsewhere.

The companion test repeats the same five masks in each batch of five as in the released evaluator. Its 10,400 held-out values match the notebook evaluation. The paper-grid evaluation scores 17,329 hidden values. In both cases each fit uses 400 test trajectories. MAE and MSE use the original signal units and squared units.

## Published comparisons

The paper compares STGP, homoscedastic HTVAE mTAN and HeTVAE graphically on the synthetic trajectories. Figures 2, 4 and 5 show predictions and uncertainty for several context sizes. The paper's tables of numerical errors use other datasets. The authors' executed notebook retains the final HeTVAE test output with the predictive-mean metrics `mean_mse` and `mean_mae`. Only these two metrics are used for the numerical point-prediction comparison. That run uses one training seed, 100 latent draws at test, and MSE-objective weight zero. [Authors' executed notebook](https://github.com/reml-lab/hetvae/blob/cb45e0996b47dbcb279e5afae497ff8744f78972/src/synthetic_data_interpolation.ipynb) · [Archived reference values](results/reported.json)

## Reproduction

Run from the public repository root using the project Python environment. The first command extracts the archived evaluation lines from the pinned notebook. The upstream checkout is needed for extraction and parity tests. DTAMI-C training uses the verified in-repository implementation.

```bash
git clone https://github.com/reml-lab/hetvae.git storage/source_snapshots/hetvae
git -C storage/source_snapshots/hetvae checkout 78296e28f0daa592b4bfa63076d23fd6d75b1c9f
.venv/bin/python -m experiments.shukla_synthetic.reference
.venv/bin/python -u -m experiments.shukla_synthetic.run --device cuda
.venv/bin/python -m experiments.shukla_synthetic.report --require-complete
.venv/bin/python -m experiments.shukla_synthetic.trajectory
```

Per-seed checkpoints, validation histories, full test predictions and example trajectories are written under `storage/shukla_synthetic/full/{paper,upstream}/<seed>`. The report checks MSE and MAE against the exported predictions and verifies the test masks before generating the [comparison](results/comparison.json) and [LaTeX table](results/table.tex). The PGFPlots figure uses the first test trajectory, the authors' three example masks (3, 10 and 20 observations), and the preselected seed 2024 in the notebook protocol. The generating curve provides noiseless visual ground truth.

# Validation-driven stopping for two-sided signal recovery

The experiment compares two training schedules for the same current guarded DTAMI-C interpolator using the same seeds, training and validation trajectories, noisy gap target loss, initial weights, minibatch ordering, shared forward/reversed model, endpoint-distance blending and Parseval update. It asks how far the mode estimates move if training duration and one step reduction are decided by held-out noisy validation MSE. The initial optimizer is the original Adam with a single shared learning rate of 0.003. Every model parameter, including angular frequencies, uses that rate.

## Stopping and selection

Complete one epoch and evaluate all 96 validation tracks. Its first validation error sets the improvement anchor. Whenever the new error is at least 1% smaller than the anchor, reset the wait counter and replace the anchor. Subthreshold improvements accumulate relative to the existing anchor. After the first eight consecutive misses, halve the learning rate to 0.0015 for the following epoch, reset the counter and retain the anchor. Stop upon the next eight consecutive misses. A meaningful improvement after the reduction resets the counter without restoring the initial rate. There is no preset number of epochs. The evaluated checkpoint is the first absolute validation minimum, including improvements smaller than 1%.

The reference arm reloads all five existing two-sided checkpoints trained on fixed splits with a maximum of 100 epochs. Selection uses only noisy validation labels in both arms. No clean target, physical frequency or decay parameter enters the loss, selection or stopping rule.

## Fresh paired holdout

The generator and 24-left/8-query/12-right two-sided gap protocol are shared with the parent study. Training and validation use the original 384 and 96 trajectories. Final comparison uses a fresh third split of 192 tracks from independent seed 44004. Reference and validation-driven weights are evaluated on exactly the same new trajectories, disjoint from the previous test split. Clean-channel interpolation MSE and source recovery use the known simulator only for scoring. Sorted physical-frequency matching associates every fitted mode with exactly one true mode; the same correspondence fixes damping comparisons.

The prespecified illustrative success criterion is that all three absolute frequency errors are at most 0.125 cycles per unit. That difference corresponds to a quarter-cycle phase error over a two-time-unit horizon. The measure captures absolute frequency error, without establishing exact identification or correct damping. The finite seed sample provides descriptive variation over independent fits; all share the same held-out trajectories. Comparison also changes actual optimization effort, which is reported in updates and epochs. Historical baseline wall/CPU times were not collected.

## Reproduction on sigma

From the repository root, provide an empty output directory. Original two-sided reference checkpoints and their verified manifests must be available in the sibling two_sided directory.

```bash
output_dir=/tmp/asoc-validation-patience-reproduction
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 2024 2025 2026 2027 2028; do
    .venv/bin/python experiments/signal_recovery/validation_patience/experiment.py fit --seed "$seed" --output "$output_dir"
done
.venv/bin/python experiments/signal_recovery/validation_patience/experiment.py evaluate --output "$output_dir"
```

The fit command takes no test data. The evaluation command requires five completed fit records and uses one common holdout. It checks hashes for models, data generator, protocol and checkpoints, replays the epoch decisions, reloads both arms' archived parameters, and verifies the paired prediction files against a second strict reload. Each training seed records wall and process CPU time spent inside the training loop; the sum of worker wall times is not parallel elapsed time. The shared training helper in `engine.py` accepts a prediction callback for other matched protocols.

## Results

All five fitted checkpoints improved interpolation on the independent test tracks. Mean clean-channel MSE fell from 0.02579 (across-seed SD 0.02730) to 0.00524 (SD 0.00365). Endpoint linear interpolation had MSE 0.27838. With validation-driven stopping the component-waveform correlations were 0.990, 0.990 and 0.984 on the 1.0, 2.25 and 3.75 cycles/unit components. Mean frequency MAE fell from 0.7127 (SD 0.4152) to 0.4192 (SD 0.2980) cycles/unit. The five paired improvements averaged 0.2934 cycles/unit (SD 0.2208).

| Seed | LR reduced | Stopped | Selected epoch | Reference frequency MAE | Validation-driven frequency MAE | Reference clean MSE | Validation-driven clean MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 186 | 214 | 214 | 1.0342 | 0.8261 | 0.01923 | 0.00936 |
| 2025 | 165 | 174 | 174 | 0.0880 | 0.0492 | 0.00252 | 0.00160 |
| 2026 | 371 | 391 | 388 | 1.1334 | 0.5010 | 0.07271 | 0.00846 |
| 2027 | 168 | 248 | 247 | 0.7309 | 0.4998 | 0.01224 | 0.00511 |
| 2028 | 379 | 388 | 387 | 0.5770 | 0.2201 | 0.02226 | 0.00168 |

Only seed 2025 satisfied the all-three tolerance in either schedule. Mean decay MAE increased from 1.0905 to 1.3572 per time unit. Accurate clean waveforms do not imply identification of all physical modes. The validation-driven fits used 11,320 optimizer updates and 493 process CPU seconds, compared with 4,000 updates in the reference fits. The first 100 per-epoch validation errors matched exactly in all five pairs.

For the figure, run `figure_data.py --output "$output_dir"` with the same Python interpreter after evaluation. It strictly replays both prediction arrays for seed 2024, checks the linear endpoint calculation, exports the fixed first holdout trajectory to `first_test_trajectory.npz` and verifies the identical pre-reduction validation traces.

### Matched past-only control

The [past-only driver](past_only.py) uses the same validation stopping rule and the same five seeds. It receives the 24 prefix observations, withholding the 12 later observations. Its clean gap MSE on the 192 trajectories from seed 44004 was 0.06318 (across-seed SD 0.06977). To reproduce this control, use the commands in the reproduction section above with `past_only.py` in place of `experiment.py` and a separate empty output directory. [Verified per-seed errors and stopping epochs](past_only_results/summary.json)

### Ranked waveform examples

After evaluation, run `ranked_figure_data.py --results "$output_dir"` with the same interpreter to export the fixed original example plus the median and 90th-percentile examples from holdout 44004 and training seed 2024. The score is RMSE across the eight hidden queries of the first **mixed output channel** on each of 192 test tracks. Ascending errors are ranked by original trajectory index on ties. The percentile ranks use the one-based ceiling rule. The original, median and 90th-percentile rows have zero-based test IDs 0, 75 and 26, ranks 63, 96 and 173, and RMSEs 0.08288, 0.10084 and 0.16138.

The [compressed arrays](results/figure2_ranked_examples.npz) contain the three cases in that order. `context_t` and `context_noisy` hold 24 left and 12 right observations; `query_t`, `clean_query` and `pred` hold eight hidden queries and their three-channel clean values and estimates. `t_all`, `noisy_all` and `clean_all` retain the entire 44-position record. `dense_t` and `dense_clean_ch1` give the physical clean curve at 801 points from 0 to 2. `cohort_rmse_by_track_channel` records all trajectories' three channel scores. The [selection and verification record](results/figure2_ranked_examples.json) links the output to the archived checkpoint and predictions by hash.

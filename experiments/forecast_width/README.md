# Forecast width study

This appendix varies only the even latent width of the paper's guarded forecasting model. It uses widths 16, 32, 64 and 128, the native PyOmniTS USHCN and Human Activity tasks, and seeds 2024–2028. The 10 width-64 results are the checkpointed runs in the main forecasting tables. The other 30 are independent training runs. Each fit uses the same seed-specific native launch arguments as its reference, changing only `--d_model` and the output identifier. The runner checks the archived source and both dataset manifests before training. Validation selects checkpoints with patience 10 and a 300-epoch cap. Test measurements come from a strict native checkpoint reload.

The GPU runs serially within this study, at batch size 16 for USHCN and 32 for Human Activity. An independent sampler checks CUDA compute processes every 15 seconds and stores its readings under `storage/forecast_width/fits/<dataset>/<width>/<seed>/gpu.jsonl`. A dagger marks training times for groups with observed overlap with another CUDA process. Historic width-64 timings have no process-occupancy trace. Time is reported descriptively. Allocation is the native PyTorch peak for the training process, recorded separately for training and inference in MiB.

From the repository root on the experiment host, using the original datasets, launch records, native checkpoints, archived guarded source and project environment:

```bash
.venv/bin/python -u experiments/forecast_width/train.py
.venv/bin/python experiments/forecast_width/report.py --require-complete
```

For a long unattended study, use the same arguments with `experiments/forecast_width/supervise.py`. The supervisor records status in `storage/forecast_width/supervisor.json` and allows two coordinator restarts. A native training failure receives up to two retries at the same seed and configuration; other queued fits still run after an exhausted cell. The resumed queue skips completed fits.

The runner accepts an optional `--manuscript-table PATH` and atomically refreshes that LaTeX table after each verified run. A repeated launch skips completed fits. Concurrent queue launches are locked out. New native checkpoints, configurations, per-epoch validation logs and raw measurements are under `storage/forecast_width`. The paper-facing files are [table.tex](table.tex) and [results.json](results.json). The JSON reports whether all 40 fits are complete and includes per-seed accuracy, timing, memory, best epoch and artifact hashes. A table row shows empirical estimates once all five fits have passed verification. Parameter counts are available for the full width grid from the analytical formula and checked against the selected checkpoints.

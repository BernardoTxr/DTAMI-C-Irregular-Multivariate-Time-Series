"""Probe the Human Activity forecast readout at the last observed context timestamp.

This frozen-checkpoint diagnostic compares native forecasts with an unchanged
endpoint readout and with a last-value-anchored forecast increment. All use
the same windows and native target mask. No model parameters are fitted.
"""
import json
import os
import tempfile

import numpy as np
import torch

from diagnostic_export import HERE, ROOT, load_run
from data.data_provider.data_factory import data_provider


@torch.inference_mode()
def evaluate(record, replay):
    cfg, model, expected, _ = load_run("DTAMI_C", record)
    _, loader = data_provider(cfg, "test")
    groups = []
    seed = str(record["seed"])
    for batch in loader:
        x = batch["x"]
        mask = batch["x_mask"].bool()
        index = torch.arange(x.size(1)).reshape(1, -1, 1)
        ix = torch.where(mask, index, -1).amax(dim=1)
        target_mask = batch["y_mask"].bool()
        assert torch.all((ix >= 0) | ~target_mask.any(dim=1))
        last = x.gather(1, ix.clamp_min(0).unsqueeze(1))
        history = model._causal_states(x * mask, mask.float(), batch["x_mark"][..., 0])
        last_step = ix.max(dim=1).values
        endpoint = model.output_projection(history[torch.arange(x.size(0)), last_step])[:, None, :]
        native = model(**batch, exp_stage="test")["pred"]
        for i, sample_id in enumerate(batch["sample_ID"]):
            observed = target_mask[i]
            window = replay[int(sample_id)]
            np.testing.assert_allclose(native[i][observed].numpy(),
                                       window["predictions"]["DTAMI_C"][seed], atol=1e-5, rtol=0)
        anchor_error = endpoint - last
        increment = native - endpoint
        target = batch["y"]
        selected = torch.stack([z.expand_as(target)[target_mask].double() for z in (
            target, last, endpoint, native, last + increment, anchor_error, increment
        )], dim=1)
        groups.append(selected.numpy())
    y, last, end, native, anchored, offset, change = np.concatenate(groups).T
    assert y.size == 5910
    mse = lambda p: float(np.mean((p-y)**2))
    np.testing.assert_allclose(mse(native), expected["MSE"], atol=1e-6, rtol=0)
    return dict(persistence_mse=mse(last), native_mse=mse(native), endpoint_only_mse=mse(end),
                anchored_increment_mse=mse(anchored), mean_absolute_endpoint_offset=float(np.mean(abs(offset))),
                mean_absolute_forecast_increment=float(np.mean(abs(change))))


def main():
    directory = ROOT / "storage/human_activity_forecasting/diagnostics"
    data = json.loads((directory / "forecast.json").read_text())
    windows = {w["id"]: w for w in data["windows"]}
    summary = json.loads((HERE / "summary.json").read_text())
    study, = (g for g in summary["models"] if g["model"] == "DTAMI_C")
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as work:
        os.environ["PYOMNITS_LOG_DIR"] = work
        runs = {str(r["seed"]): evaluate(r, windows) for r in study["runs"]}
    fields = runs[next(iter(runs))]
    output = {"per_seed": runs, "mean": {k: float(np.mean([v[k] for v in runs.values()])) for k in fields}}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

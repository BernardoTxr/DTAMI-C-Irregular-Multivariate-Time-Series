"""Sensitivity of the archived point forecasts to isolated excursions in the context."""
import json
import os
import tempfile

import numpy as np
import torch

from diagnostic_export import HERE, load_run
from data.data_provider.datasets.HumanActivity import Data
from data.data_provider.data_factory import data_provider


QUANTILES = (0.90, 0.95, 0.99)


def training_cutoffs(cfg):
    """Estimate per-channel thresholds from observed steps within training contexts."""
    steps = [[] for _ in range(12)]
    for sample in Data(cfg, flag="train").data:
        for i, channel in enumerate(steps):
            z = sample["x"][:, i][sample["x_mask"][:, i].bool()]
            channel.extend(torch.diff(z).abs().tolist())
    return {q: [float(np.quantile(channel, q)) for channel in steps] for q in QUANTILES}


def isolated_spike_indices(values, threshold):
    """Interior readings with a large step followed by a near return."""
    step = values[1:-1] - values[:-2]
    returned = (values[2:] - values[:-2]).abs() <= 0.25 * step.abs()
    return torch.where((step.abs() > threshold) & returned)[0] + 1


def smooth_context(batch, thresholds):
    """Use only the original context, replacing flagged interior points simultaneously."""
    x = batch["x"].clone()
    flagged = torch.zeros_like(batch["x_mask"], dtype=torch.bool)
    for window in range(len(x)):
        for ch, threshold in enumerate(thresholds):
            indices = torch.where(batch["x_mask"][window, :, ch].bool())[0]
            vals = batch["x"][window, indices, ch]
            middle_indices = isolated_spike_indices(vals, threshold)
            if not len(middle_indices):
                continue
            left, middle, right = (indices[middle_indices + offset] for offset in (-1, 0, 1))
            ts = batch["x_mark"][window, :, 0]
            frac = (ts[middle] - ts[left]) / (ts[right] - ts[left])
            orig = batch["x"][window, :, ch]
            x[window, middle, ch] = orig[left] + frac * (orig[right] - orig[left])
            flagged[window, middle, ch] = True
    return {**batch, "x": x}, flagged


@torch.inference_mode()
def run():
    summary = json.loads((HERE / "summary.json").read_text())
    groups = [g for g in summary["models"] if g["model"] in ("DTAMI_C", "HyperIMTS")]
    cfg, _, _, _ = load_run(groups[0]["model"], groups[0]["runs"][0])
    thresholds = training_cutoffs(cfg)
    _, loader = data_provider(cfg, "test")
    raw = list(loader)
    treatments = {"native": raw}
    counts = {}
    for q, cutoffs in thresholds.items():
        by_batch = [smooth_context(b, cutoffs) for b in raw]
        treatments[str(q)] = [b for b, _ in by_batch]
        counts[str(q)] = dict(
            changed_context_coordinates=sum(f.sum().item() for _, f in by_batch),
            changed_windows=sum(f.any(dim=(1, 2)).sum().item() for _, f in by_batch),
            channel_thresholds=cutoffs,
        )
    scores = {}
    for g in groups:
        name = g["model"]
        scores[name] = {}
        for record in g["runs"]:
            _, model, expected, _ = load_run(name, record)
            seed_scores = {}
            for variant, batches in treatments.items():
                sse, n = 0, 0
                for b in batches:
                    y = b["y"]
                    err = (model(**b, exp_stage="test")["pred"] - y)[b["y_mask"].bool()].double()
                    sse += err.square().sum().item()
                    n += err.numel()
                assert n == 5910
                seed_scores[variant] = sse / n
            np.testing.assert_allclose(seed_scores["native"], expected["MSE"], atol=1e-6, rtol=0)
            scores[name][record["seed"]] = seed_scores
    means = {name: {variant: float(np.mean([seed[variant] for seed in rows.values()]))
                    for variant in treatments} for name, rows in scores.items()}
    return dict(n_windows=218, scored_coordinates=5910, counts=counts, mse_by_seed=scores, mean_mse=means)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as work:
        os.environ["PYOMNITS_LOG_DIR"] = work
        print(json.dumps(run(), indent=2, allow_nan=False))

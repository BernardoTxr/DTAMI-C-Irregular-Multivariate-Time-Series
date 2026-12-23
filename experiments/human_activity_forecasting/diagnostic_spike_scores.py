"""Score frozen Human Activity forecasts by the location of an isolated spike."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import spearmanr

from diagnostic_analysis import SEEDS, flatten


HERE = Path(__file__).resolve().parent
DIRECTORY = HERE.parents[1] / "storage/human_activity_forecasting/diagnostics"


def load_predictions(windows):
    y, chan, ids, last, _, _, predictions = flatten(windows)
    with np.load(DIRECTORY / "recurrent_predictions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["seeds"].astype(int), list(map(int, SEEDS)))
        np.testing.assert_array_equal(archive["target_window_id"], ids)
        np.testing.assert_array_equal(archive["target_channel"], chan)
        np.testing.assert_array_equal(archive["target_value"], y)
        times = [t for w in windows for t, _, _ in w["targets"]]
        np.testing.assert_array_equal(archive["target_time_ms"], times)
        for model in ("GRU_D", "Latent_ODE"):
            a = archive[model]
            if a.shape != (len(SEEDS), len(y)) or not np.isfinite(a).all():
                raise ValueError(f"Invalid forecast array for {model}")
            predictions[model] = a.astype(np.float64)

    return y, chan, last, predictions


def score_groups(masks, y, last, predictions):
    benchmark = json.loads((HERE / "summary.json").read_text())
    fits = {g["model"]: g["runs"] for g in [benchmark["persistence"], *benchmark["models"]]}
    groups = {
        key: {"readings": int(mask.sum()), "mean_absolute_observed_change": float(abs(y[mask] - last[mask]).mean()), "models": {}}
        for key, mask in masks.items()
    }
    for model, p in predictions.items():
        errors = (p - y) ** 2
        expected = [r["measurements"]["MSE"] for r in sorted(fits[model], key=lambda r: r["seed"])]
        np.testing.assert_allclose(errors.mean(axis=1), expected, atol=1e-6, rtol=0)
        for group, mask in masks.items():
            mse = errors[:, mask].mean(axis=1)
            groups[group]["models"][model] = {
                "mse": float(mse.mean()),
                "mse_by_fit": mse.tolist(),
                "mean_absolute_forecast_change": float(abs(p[:, mask] - last[mask]).mean()),
            }
    return groups


def score():
    forecast_path = DIRECTORY / "forecast.json"
    payload = forecast_path.read_bytes()
    windows = json.loads(payload)["windows"]
    flags = json.loads((DIRECTORY / "spike_target_flags.json").read_text())
    if hashlib.sha256(payload).hexdigest() != flags["forecast_sha256"]:
        raise ValueError("Spike labels were computed for a different forecast export.")
    history = []
    target = []
    for window, row in zip(windows, flags["windows"], strict=True):
        n = len(window["targets"])
        if row["id"] != window["id"] or any(len(row[k]) != n for k in ("spike_in_channel_history", "target_is_spike")):
            raise ValueError("The spike labels do not align with the observed test readings.")
        history.extend(row["spike_in_channel_history"])
        target.extend(row["target_is_spike"])

    y, _, last, predictions = load_predictions(windows)
    in_history = np.asarray(history, dtype=bool)
    masks = {
        "no_history_spike": ~in_history,
        "history_spike": in_history,
        "nonspike_target": np.array([label is False for label in target]),
        "spike_target": np.array([label is True for label in target]),
    }
    groups = score_groups(masks, y, last, predictions)
    return {
        "source_forecast_sha256": flags["forecast_sha256"],
        "test_split_sha256": flags["test_split_sha256"],
        "seeds": list(map(int, SEEDS)),
        "training_step_cutoffs_by_channel": flags["history_step_cutoffs"],
        "counts": flags["counts"],
        "unclassifiable_targets": target.count(None),
        "definition": flags["description"],
        "score": "MSE pooled over the observed test readings in the group and then averaged across fits. The last-observation baseline is deterministic.",
        "groups": groups,
    }


def score_channels():
    rates = json.loads((DIRECTORY / "channel_spike_rates.json").read_text())
    payload = (DIRECTORY / "forecast.json").read_bytes()
    forecast = json.loads(payload)
    y, chan, last, predictions = load_predictions(forecast["windows"])
    channels = rates["channels"]
    if [r["name"] for r in channels] != forecast["channels"]:
        raise ValueError("The training-rate and benchmark channel lists differ.")
    masks = {r["name"]: chan == r["channel"] for r in channels}
    groups = score_groups(masks, y, last, predictions)
    if sum(g["readings"] for g in groups.values()) != len(y):
        raise ValueError("Incomplete channel breakdown")
    return {
        "spearman_training_rate_vs_test_mse": {
            model: float(spearmanr([r["rate"] for r in channels],
                                   [groups[r["name"]]["models"][model]["mse"] for r in channels]).statistic)
            for model in predictions
        },
        "train": rates,
        "source_forecast_sha256": hashlib.sha256(payload).hexdigest(),
        "test_split_sha256": forecast["metadata"]["test_split_sha256"],
        "seeds": list(map(int, SEEDS)),
        "highest_training_spike_rate": max(channels, key=lambda r: r["rate"])["name"],
        "lowest_training_spike_rate": min(channels, key=lambda r: r["rate"])["name"],
        "score": "All observed test readings in each channel. MSE is averaged over fits after scoring each one on the recorded coordinate scale.",
        "groups": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--by-channel", action="store_true", help="Compare channels ranked by training spike frequency.")
    args = parser.parse_args()
    if args.by_channel:
        result = score_channels()
        destination = DIRECTORY / "channel_spike_comparison.json"
    else:
        result = score()
        destination = DIRECTORY / "spike_comparison.json"
    with NamedTemporaryFile("w", dir=destination.parent, delete=False) as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
        tmp = Path(out.name)
    tmp.replace(destination)
    for name, group in result["groups"].items():
        print(name, group["readings"], {m: round(v["mse"], 5) for m, v in group["models"].items()})

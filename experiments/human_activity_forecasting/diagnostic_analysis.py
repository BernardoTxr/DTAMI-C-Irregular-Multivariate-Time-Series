"""Summarize Human Activity checkpoint errors relative to last-observation persistence."""
import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = tuple(str(seed) for seed in range(2024, 2029))
MODELS = ("LastObservation", "DTAMI_C", "HyperIMTS")
SENSORS = ("left_ankle", "right_ankle", "chest", "belt")


def flatten(windows):
    target, channel, window_id, last, recent_change, first_target = [], [], [], [], [], []
    predictions = {model: [] for model in MODELS}
    for window in windows:
        history = [[] for _ in range(12)]
        for _, feature, value in window["context"]:
            history[feature].append(value)
        seen = set()
        for _, feature, value in window["targets"]:
            values = history[feature]
            if len(values) < 2:
                raise ValueError(f"Missing two previous observations in window {window['id']}, channel {feature}")
            target.append(value)
            channel.append(feature)
            window_id.append(window["id"])
            last.append(values[-1])
            recent_change.append(abs(values[-1] - values[-2]))
            first_target.append(feature not in seen)
            seen.add(feature)
        for model in MODELS:
            pred = window["predictions"][model]
            keys = ("deterministic",) if model == "LastObservation" else SEEDS
            array = np.asarray([pred[key] for key in keys], dtype=np.float64)
            if array.shape[1] != len(window["targets"]):
                raise ValueError(f"Prediction length mismatch for {model} in window {window['id']}")
            predictions[model].append(array)
    predictions = {model: np.concatenate(parts, axis=1) for model, parts in predictions.items()}
    y, chan, ids, prev, recent, first = map(np.asarray, (target, channel, window_id, last, recent_change, first_target))
    np.testing.assert_allclose(predictions["LastObservation"][0], prev, rtol=0, atol=1e-6)
    return y, chan, ids, prev, recent, first, predictions


def score(y, last, predictions, mask):
    y = y[mask]
    movement = y - last[mask]
    out = {"targets": len(y), "mean_absolute_target_change": float(abs(movement).mean())}
    for model, pred in predictions.items():
        error = pred[:, mask] - y
        predicted_change = pred[:, mask] - last[mask]
        mse = np.mean(error ** 2, axis=1)
        change_energy = np.mean(predicted_change ** 2)
        alignment = np.mean(movement * predicted_change)
        # Exact difference in squared error between the model and persistence.
        np.testing.assert_allclose(mse.mean() - np.mean(movement ** 2), change_energy - 2 * alignment, atol=1e-10)
        out[model] = {
            "mean_mse": float(mse.mean()), "mse_per_fit": mse.tolist(),
            "mean_mae": float(abs(error).mean()),
            "mean_absolute_predicted_change": float(abs(predicted_change).mean()),
            "mean_squared_predicted_change": float(change_energy),
            "twice_mean_product_of_predicted_and_observed_change": float(2 * alignment),
        }
    return out


def summarize(forecast, benchmark):
    y, chan, ids, last, recent, first, predictions = flatten(forecast["windows"])
    all_measured = np.ones(len(y), dtype=bool)
    overall = score(y, last, predictions, all_measured)
    if len(y) != benchmark["test_observed_coordinates"] or len(set(ids)) != benchmark["test_series"]:
        raise ValueError("Held-out sample size differs from the benchmark")
    ledger = {m["model"]: m for m in [*benchmark["models"], benchmark["persistence"]]}
    for model in MODELS:
        expected = [r["measurements"]["MSE"] for r in sorted(ledger[model]["runs"], key=lambda r: r["seed"])]
        np.testing.assert_allclose(overall[model]["mse_per_fit"], expected, rtol=1e-4, atol=1e-6)
    masks = {
        "sensor": {sensor: chan // 3 == i for i, sensor in enumerate(SENSORS)},
        "coordinate": {f"{SENSORS[i // 3]}_{'xyz'[i % 3]}": chan == i for i in range(12)},
        "first_target_per_window_and_coordinate": {"first": first, "subsequent": ~first},
    }
    cutoffs = {}
    for name, shift in (("last_two_context_values", recent), ("target_from_last_context", abs(y - last))):
        cutoff = float(np.median(shift))
        cutoffs[name] = cutoff
        masks[name] = {"at_or_below_median": shift <= cutoff, "above_median": shift > cutoff}
    per_group = {
        name: {label: score(y, last, predictions, rows) for label, rows in groups.items()}
        for name, groups in masks.items()
    }
    # For each window and coordinate, split squared error into the squared
    # mean error and the error around that mean. Weight groups by target count.
    _, group = np.unique(np.column_stack([ids, chan]), axis=0, return_inverse=True)
    count = np.bincount(group)
    level_mse = {}
    for model, pred in predictions.items():
        parts = []
        for err in pred - y:
            group_mean = np.bincount(group, weights=err) / count
            level = np.mean(group_mean[group] ** 2)
            centered = np.mean((err - group_mean[group]) ** 2)
            np.testing.assert_allclose(level + centered, np.mean(err ** 2), atol=1e-10)
            parts.append([level, centered])
        levels, centered = np.mean(parts, axis=0)
        level_mse[model] = {"squared_window_coordinate_mean_error": float(levels),
                            "within_window_coordinate_mse": float(centered)}
    return {"seeds": SEEDS, "median_absolute_change_cutoffs": cutoffs, "overall": overall,
            "groups": per_group, "level_error_decomposition": level_mse}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path, help="Local scalar-coordinate checkpoint export (forecast.json)")
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).with_name("summary.json"))
    args = parser.parse_args()
    result = summarize(json.loads(args.forecast.read_text()), json.loads(args.benchmark.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

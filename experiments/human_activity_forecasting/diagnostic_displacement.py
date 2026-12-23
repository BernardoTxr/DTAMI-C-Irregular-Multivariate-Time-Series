"""Post-hoc diagnostics of displacement magnitude on frozen Human Activity forecasts."""
import json

import numpy as np
from sklearn.model_selection import train_test_split
import torch

from diagnostic_export import DATA, OUTPUT
from diagnostic_analysis import SENSORS, flatten, score
from data.dependencies.HumanActivity.HumanActivity import Activity_time_chunk


def target_cutoffs():
    records = torch.load(DATA / "processed/data.pt", weights_only=True, map_location="cpu")
    seen, _ = train_test_split(records, train_size=0.9, shuffle=False, random_state=42)
    train, _ = train_test_split(seen, train_size=0.9, shuffle=False, random_state=42)
    windows = Activity_time_chunk(train, 3000, 300)
    assert len(windows) == 949
    steps = [[] for _ in range(12)]
    for w in windows:
        for i in range(len(steps)):
            history = w["x"][:, i][w["x_mask"][:, i].bool()]
            target = w["y"][:, i][w["y_mask"][:, i].bool()]
            if len(history):
                steps[i].extend((target.double() - history[-1].double()).abs().tolist())
    return np.array([np.quantile(step, 0.95) for step in steps])


def summarize():
    windows = json.loads(OUTPUT.read_text())["windows"]
    y, channel, _, last, _, _, predictions = flatten(windows)
    recording = np.array([w["record_id"] for w in windows for _ in w["targets"]])
    actual = y - last
    cut = target_cutoffs()
    large = abs(actual) > cut[channel]
    assert len(y) == 5910 and set(recording) == {"E03", "E04", "E05"}
    result = {"channel_thresholds": cut.tolist(), "group_scores": {}, "calibration": {}}
    for name, mask in (("ordinary", ~large), ("large", large)):
        result["group_scores"][name] = {
            "n": int(mask.sum()),
            "mse": {model: float(np.mean((p[:, mask] - y[mask]) ** 2))
                    for model, p in predictions.items()},
        }
    # Apply the same training thresholds within each recorded coordinate.
    by_channel = {}
    for i, cutoff in enumerate(cut):
        name = f"{SENSORS[i // 3]}_{'xyz'[i % 3]}"
        groups = {}
        for group, selected in (("within_cutoff", ~large), ("above_cutoff", large)):
            rows = (channel == i) & selected
            if rows.any():
                groups[group] = score(y, last, predictions, rows)
            else:
                groups[group] = {"targets": 0}
        by_channel[name] = {"cutoff": float(cutoff), **groups}
    result["by_channel"] = by_channel

    for model in ("DTAMI_C", "HyperIMTS"):
        shift = predictions[model] - last
        scaled = np.empty_like(shift)
        scales = {}
        for record in np.unique(recording):
            test = recording == record
            calibration = shift[:, ~test]
            gain = (calibration @ actual[~test]) / (calibration ** 2).sum(axis=1)
            scaled[:, test] = shift[:, test] * gain[:, None]
            scales[record] = gain.tolist()
        result["calibration"][model] = {
            "mse": float(np.mean((scaled - actual) ** 2)),
            "mean_scale": float(np.mean(list(scales.values()))),
            "held_record_scales_by_seed": scales,
        }
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), allow_nan=False, indent=2))

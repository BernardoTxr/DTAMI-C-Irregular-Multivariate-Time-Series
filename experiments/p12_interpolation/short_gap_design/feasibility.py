"""Count short-gap coverage and evaluate a validation-only linear reference on raw P12."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from experiments.p12_interpolation.data import DEFAULT_DATA, TARGET_NAMES


FEATURE_INDEX = {name.encode(): index for index, name in enumerate(TARGET_NAMES)}
OUTPUTS = ("HR", "Temp")
OUTPUT_COLS = [TARGET_NAMES.index(name) for name in OUTPUTS]
GAP, SIDE, MIN_SIDE = 2, 6, 4
MASK_SEED = 2026


def development_ids(root):
    # Use only the stay order from the original split. Rebuild values from raw records.
    ids = []
    for split in "ABC":
        path = root / "processed" / f"Physionet2012-set-{split}-sparse.tar"
        with tarfile.open(path) as archive, archive.extractfile("series.feather") as f:
            frame = pd.read_feather(io.BytesIO(f.read()), columns=["RecordID"])
        ids.extend(map(int, frame["RecordID"].unique()))
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate stays in P12 split manifest.")
    development, _ = train_test_split(ids, test_size=0.1, shuffle=False)
    return train_test_split(development, test_size=0.1, shuffle=False)


def hourly_values(stream):
    totals = np.zeros((48, len(TARGET_NAMES)))
    counts = np.zeros_like(totals, dtype=int)
    next(stream)
    for line in stream:
        clock, name, raw = line.strip().split(b",")
        if name not in FEATURE_INDEX:
            continue
        hour = int(clock.split(b":", 1)[0])
        value = float(raw)
        if 0 <= hour < 48 and np.isfinite(value) and value >= 0:
            cell = hour, FEATURE_INDEX[name]
            totals[cell] += value
            counts[cell] += 1
    return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)


def load_development(root, ids):
    values = np.full((len(ids), 48, len(TARGET_NAMES)), np.nan)
    positions = {record: i for i, record in enumerate(ids)}
    seen = set()
    for split in "abc":
        with tarfile.open(root / "raw" / f"set-{split}.tar.gz") as archive:
            for member in archive:
                stem = Path(member.name).stem
                if not member.isfile() or not stem.isdecimal():
                    continue
                record = int(stem)
                if record not in positions:
                    continue
                if record in seen:
                    raise ValueError("Duplicate P12 record.")
                seen.add(record)
                with archive.extractfile(member) as f:
                    values[positions[record]] = hourly_values(f)
    if seen != set(ids):
        raise ValueError("Incomplete raw training or validation data.")
    return values


def endpoint_errors(values, start):
    left = values[start - 1]
    right = values[start + GAP]
    weight = np.arange(1, GAP + 1)[:, None] / (GAP + 1)
    return left + weight * (right - left) - values[start:start + GAP]


def summarize(ids, stays, training_sd, *, training):
    counts = np.zeros(len(TARGET_NAMES), dtype=int)
    starts_per_stay, joint_errors, temperature_examples = [], [], []
    candidate_errors = [[] for _ in TARGET_NAMES]
    for record, values in zip(ids, stays, strict=True):
        window = np.lib.stride_tricks.sliding_window_view(
            np.isfinite(values), 2 * SIDE + GAP, axis=0
        )
        eligible = (
            (window[:, :, :SIDE].sum(-1) >= MIN_SIDE)
            & window[:, :, SIDE - 1:SIDE + GAP + 1].all(-1)
            & (window[:, :, SIDE + GAP:].sum(-1) >= MIN_SIDE)
        )
        counts += eligible.any(axis=0)
        if training:
            for column, errors_for_target in enumerate(candidate_errors):
                starts = np.flatnonzero(eligible[:, column]) + SIDE
                if len(starts):
                    rng = np.random.default_rng([MASK_SEED, record])
                    err = endpoint_errors(values[:, column:column + 1], rng.choice(starts))
                    errors_for_target.extend(err[:, 0])
        joint_starts = np.flatnonzero(eligible[:, OUTPUT_COLS].all(axis=1)) + SIDE
        if not len(joint_starts):
            continue
        starts_per_stay.append(len(joint_starts))
        rng = np.random.default_rng([MASK_SEED, record])
        start = rng.choice(joint_starts)
        temperature_examples.extend(values[start - 1:start + GAP + 1, TARGET_NAMES.index("Temp")])
        if not training:
            joint_errors.append(endpoint_errors(values[:, OUTPUT_COLS], start))
    temperatures = np.asarray(temperature_examples)
    report = {
        "stays": len(ids),
        "eligible_stays_by_target": dict(zip(TARGET_NAMES, map(int, counts))),
        "joint_eligible_stays": len(starts_per_stay),
        "joint_eligible_windows": sum(starts_per_stay),
        "temperature_in_selected_target_and_endpoint_bins_c": {
            "n": int(temperatures.size),
            "min": float(temperatures.min()),
            "max": float(temperatures.max()),
            "number_below_25": int(np.count_nonzero(temperatures < 25)),
        },
        "median_windows_per_eligible_stay": float(np.median(starts_per_stay)),
    }
    if training:
        report["single_target_linear_mae_training_standardized"] = {
            name: float(np.mean(np.abs(errors)) / sd)
            for name, errors, sd in zip(TARGET_NAMES, candidate_errors, training_sd)
            if errors
        }
    else:
        residuals = np.concatenate(joint_errors)
        report["scored_values_per_target"] = len(residuals)
        report["linear_mae_in_native_units"] = dict(zip(OUTPUTS, abs(residuals).mean(axis=0).tolist()))
        report["linear_mse_training_standardized"] = float(np.mean((residuals / training_sd[OUTPUT_COLS]) ** 2))
    return report


def audit(root):
    train_ids, val_ids = development_ids(root)
    values = load_development(root, train_ids + val_ids)
    train, val = values[:len(train_ids)], values[len(train_ids):]
    sd = np.nanstd(train, axis=(0, 1))
    return {
        "gap_hours": GAP,
        "nearby_hours_per_side": SIDE,
        "minimum_measured_hours_per_side": MIN_SIDE,
        "immediate_endpoints_required": True,
        "targets": OUTPUTS,
        "mask_seed": MASK_SEED,
        "training": summarize(train_ids, train, sd, training=True),
        "validation": summarize(val_ids, val, sd, training=False),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = cli.parse_args()
    print(json.dumps(audit(args.data), indent=2, allow_nan=False))

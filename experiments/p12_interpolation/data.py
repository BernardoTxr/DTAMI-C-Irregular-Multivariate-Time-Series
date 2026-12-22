"""Interior-gap interpolation on the pre-normalization PyOmniTS P12 archives."""
from __future__ import annotations

import hashlib
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, default_collate

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "storage/datasets/P12"
GAP_HOURS = (2, 4, 8)
HOURS = 48
TARGET_NAMES = ("HR", "MAP", "RespRate", "Temp", "SaO2")
# Actual series.feather order. Unlike static admission weight, dynamic Weight varies.
FEATURE_NAMES = (
    "pH", "PaCO2", "PaO2", "FiO2", "DiasABP", "HR", "MAP", "SysABP", "Temp",
    "GCS", "Urine", "Weight", "HCT", "BUN", "Creatinine", "Glucose", "HCO3",
    "Mg", "Platelets", "K", "Na", "WBC", "NIDiasABP", "NIMAP", "NISysABP",
    "RespRate", "ALP", "ALT", "AST", "Bilirubin", "SaO2", "Lactate", "Albumin",
    "TroponinT", "Cholesterol", "TroponinI",
)
TARGET_COLS = np.array([FEATURE_NAMES.index(name) for name in TARGET_NAMES])
TIME_GRID = torch.arange(HOURS, dtype=torch.float32) / (HOURS - 1)


@dataclass
class Cohort:
    splits: dict
    provenance: dict
    n_features: int = len(FEATURE_NAMES)


class GapDataset(Dataset):
    def __init__(self, values, observed, examples):
        self.values = values
        self.observed = observed
        self.examples = np.asarray(examples, dtype=np.int64).reshape(-1, 3)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        stay, start, hours = self.examples[index]
        end = start + hours
        observed = self.observed[stay]
        visible = observed.copy()
        visible[start:end] = False
        bracketed = observed[:start].any(axis=0) & observed[end:].any(axis=0)
        scored = np.zeros_like(visible)
        scored[start:end, TARGET_COLS] = (
            observed[start:end, TARGET_COLS] & bracketed[TARGET_COLS]
        )
        values = self.values[stay]
        return {
            "x": torch.from_numpy(np.where(visible, values, np.float32(0))),
            "visible_mask": torch.from_numpy(visible),
            "target": torch.from_numpy(np.where(scored, values, np.float32(0))),
            "score_mask": torch.from_numpy(scored),
            "times": TIME_GRID,
            "gap_start": int(start),
            "gap_end": int(end),
            "gap_hours": int(hours),
            "stay_id": int(stay),  # native sample position, not a medical record ID
        }


collate_fn = default_collate


def _make_examples(stays, record_ids, lab_prefix, seed):
    """Select one eligible interior window per stay/duration using observation geometry."""
    examples, report = [], {}
    fingerprint = hashlib.sha256()
    counts = lab_prefix[stays]
    for hours in GAP_HOURS:
        starts = np.arange(1, HOURS - hours)
        inside = counts[:, starts + hours] - counts[:, starts]
        bracketed = (counts[:, starts] > 0) & (counts[:, [-1]] > counts[:, starts + hours])
        scores = np.where(bracketed, inside, 0)
        eligible = scores.any(axis=2)
        column_counts = np.zeros(len(TARGET_COLS), dtype=np.int64)
        n_eligible = 0
        for row, stay in enumerate(stays):
            choices = np.flatnonzero(eligible[row])
            if not len(choices):
                continue
            rng = np.random.Generator(np.random.PCG64([seed, int(record_ids[stay]), hours]))
            choice = rng.choice(choices)
            start = starts[choice]
            examples.append((stay, start, hours))
            column_counts += scores[row, choice]
            fingerprint.update(np.array([stay, start, hours], dtype="<i8").tobytes())
            n_eligible += 1
        report[str(hours)] = {
            "eligible_stays": n_eligible, "ineligible_stays": int(len(stays) - n_eligible),
            "scored_observations": int(column_counts.sum()),
            "scored_by_channel": dict(zip(TARGET_NAMES, map(int, column_counts))),
        }
    return examples, {"stays": len(stays), "by_gap_hours": report, "gap_sha256": fingerprint.hexdigest()}


def _cohort_from_series(frame, mask_seed, source_info):
    if not isinstance(mask_seed, (int, np.integer)) or mask_seed < 0:
        raise ValueError("mask_seed must be a nonnegative integer")
    required = {"RecordID", "Time", "MechVent", *FEATURE_NAMES}
    if set(frame.columns) != required or not frame.columns.is_unique:
        raise ValueError("Expected the 37 named dynamic P12 channels, RecordID, and Time")
    if frame.empty or frame.duplicated(["RecordID", "Time"]).any():
        raise ValueError("Expected unique P12 stay-hour measurements")
    ids = frame["RecordID"]
    times = frame["Time"]
    if (not pd.api.types.is_integer_dtype(ids) or ids.isna().any() or (ids < 0).any()
            or not pd.api.types.is_integer_dtype(times) or not times.between(0, HOURS - 1).all()):
        raise ValueError("Expected nonnegative integer RecordIDs and integer hours from 0 to 47")
    if frame["MechVent"].dropna().nunique() > 1:
        raise ValueError("Expected constant observed MechVent in the PyOmniTS hourly archives")

    # The native P12 loader concatenates A, B, C and takes RecordID.unique() in order.
    stay_at_row, record_ids = pd.factorize(ids, sort=False)
    train_val, test = train_test_split(np.arange(len(record_ids)), test_size=0.1, shuffle=False)
    train, validation = train_test_split(train_val, test_size=0.1, shuffle=False)
    partitions = {"train": train, "validation": validation, "test": test}
    raw = frame.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float32, copy=True)
    if np.isinf(raw).any():
        raise ValueError("Infinite P12 measurement")
    negative = raw < 0
    negative_count = int(negative.sum())
    raw[negative] = np.nan  # PhysioNet defines negative values as invalid/unknown.
    values = np.full((len(record_ids), HOURS, len(FEATURE_NAMES)), np.nan, np.float32)
    values[stay_at_row, times.to_numpy()] = raw
    observed = np.isfinite(values)
    train_end = len(train)  # contiguous archive-order split
    scaling = {}
    for col, name in enumerate(FEATURE_NAMES):
        train_col = values[:train_end, :, col]
        measured = train_col[observed[:train_end, :, col]].astype(np.float64)
        if not len(measured):
            raise ValueError(f"No training measurements for {name}")
        mean, sd = float(measured.mean()), float(measured.std())
        scale = sd if sd > 0 else 1.0
        scaling[name] = {"n": len(measured), "mean": mean, "scale": scale}
        values[:, :, col] = (values[:, :, col] - mean) / scale
    values[~observed] = 0.0

    target_mask = observed[:, :, TARGET_COLS]
    prefix = np.pad(np.cumsum(target_mask, axis=1, dtype=np.int8), ((0, 0), (1, 0), (0, 0)))
    splits, split_report = {}, {}
    for name, stays in partitions.items():
        examples, split_report[name] = _make_examples(stays, record_ids, prefix, int(mask_seed))
        split_report[name]["record_order_sha256"] = hashlib.sha256(
            np.asarray(record_ids[stays], dtype="<i8").tobytes()
        ).hexdigest()
        splits[name] = GapDataset(values, observed, examples)
    provenance = {
        "source": source_info, "stay_hours": len(frame), "stays": len(record_ids),
        "observed_context_entries": int(observed.sum()), "negative_entries_removed": negative_count,
        "observed_target_entries": dict(zip(TARGET_NAMES, map(int, target_mask.sum(axis=(0, 1))))),
        "features": list(FEATURE_NAMES), "target_channels": list(TARGET_NAMES),
        "normalization": "population mean/SD over observed training stay-hours; no clipping",
        "scaling": scaling, "mask_seed": int(mask_seed), "gap_hours": list(GAP_HOURS),
        "gap_sampling": "PCG64([mask_seed,RecordID,hours]), uniform among starts with a bracketed target",
        "time_scale_hours": HOURS - 1, "splits": split_report,
    }
    return Cohort(splits, provenance)


def load_cohort(source=DEFAULT_DATA, *, mask_seed=2026):
    """Load existing benchmark archives. The physiology series precede global standardization."""
    folder = Path(source).expanduser()
    if (folder / "processed").is_dir():
        folder = folder / "processed"
    frames, hashes, prior_ids = [], {}, set()
    for letter in "ABC":
        path = folder / f"Physionet2012-set-{letter}-sparse.tar"
        with tarfile.open(path, mode="r:*") as archive:
            with archive.extractfile("series.feather") as series:
                data = series.read()
        hashes[path.name] = hashlib.sha256(data).hexdigest()
        frame = pd.read_feather(io.BytesIO(data))
        source_ids = set(frame["RecordID"].unique())
        if source_ids & prior_ids:
            raise ValueError("RecordID overlap between challenge archives")
        prior_ids.update(source_ids)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    if len(frame) != 526841 or frame.RecordID.nunique() != 11981:
        raise ValueError("Expected the full PyOmniTS P12 cohort of 11,981 stays and 526,841 stay-hours")
    return _cohort_from_series(frame, mask_seed, {"series_feather_sha256": hashes})

"""Fresh hourly P12 inputs for jointly interpolating heart rate and temperature."""
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from experiments.p12_interpolation.data import (
    Cohort, DEFAULT_DATA, FEATURE_NAMES, HOURS, TIME_GRID, collate_fn,
)
from experiments.p12_interpolation.short_gap_design.feasibility import (
    GAP, MASK_SEED, MIN_SIDE, OUTPUTS, SIDE,
)

TARGET_NAMES = OUTPUTS
TARGET_COLS = [FEATURE_NAMES.index(name) for name in TARGET_NAMES]
GAP_HOURS = (GAP,)
FEATURE_INDEX = {name.encode(): index for index, name in enumerate(FEATURE_NAMES)}


def hourly_values(stream):
    """Average available dynamic measurements in their actual [hour, hour+1) bins."""
    totals = np.zeros((HOURS, len(FEATURE_NAMES)), dtype=np.float64)
    counts = np.zeros(totals.shape, dtype=np.int32)
    next(stream)
    for line in stream:
        clock, name, raw = line.strip().split(b",")
        col = FEATURE_INDEX.get(name)
        if col is None or (name == b"Weight" and clock == b"00:00"):
            continue  # initial Weight is an admission descriptor
        hour = int(clock.split(b":", 1)[0])
        value = float(raw)
        if 0 <= hour < HOURS and np.isfinite(value) and value >= 0:
            totals[hour, col] += value
            counts[hour, col] += 1
    return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)


def eligible_starts(observed):
    """Require both outputs inside the gap, at its endpoints, and on both flanks."""
    windows = np.lib.stride_tricks.sliding_window_view(
        observed[:, TARGET_COLS], 2 * SIDE + GAP, axis=0
    )
    eligible = (
        (windows[:, :, :SIDE].sum(axis=-1) >= MIN_SIDE)
        & windows[:, :, SIDE - 1:SIDE + GAP + 1].all(axis=-1)
        & (windows[:, :, SIDE + GAP:].sum(axis=-1) >= MIN_SIDE)
    )
    return np.flatnonzero(eligible.all(axis=1)) + SIDE


class GapDataset(Dataset):
    def __init__(self, values, observed, record_ids, stays, seed, *, training):
        self.values = values
        self.observed = observed
        self.record_ids = record_ids
        self.seed = seed
        self.training = training
        self.candidates = {}
        for stay in stays:
            starts = eligible_starts(observed[stay])
            if len(starts):
                self.candidates[stay] = starts
        self.set_epoch(1)

    def set_epoch(self, epoch):
        if not isinstance(epoch, (int, np.integer)) or epoch < 1:
            raise ValueError("epoch must be a positive, one-based integer")
        examples = []
        for stay, choices in self.candidates.items():
            entropy = [self.seed, int(self.record_ids[stay])]
            if self.training:
                entropy.append(int(epoch))
            rng = np.random.Generator(np.random.PCG64(entropy))
            examples.append((stay, rng.choice(choices), GAP))
        self.examples = np.asarray(examples, dtype=np.int64).reshape(-1, 3)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        stay, start, hours = self.examples[index]
        end = start + hours
        visible = self.observed[stay].copy()
        visible[start:end] = False
        # The query grid is fixed by design; model inputs never reveal availability in the gap.
        query = np.zeros_like(visible)
        query[start:end, TARGET_COLS] = True
        score = query & self.observed[stay]
        values = self.values[stay]
        return {
            "x": torch.from_numpy(np.where(visible, values, np.float32(0))),
            "visible_mask": torch.from_numpy(visible),
            "target": torch.from_numpy(np.where(score, values, np.float32(0))),
            "score_mask": torch.from_numpy(score),
            "query_mask": torch.from_numpy(query),
            "times": TIME_GRID,
            "gap_start": int(start),
            "gap_end": int(end),
            "gap_hours": int(hours),
            "stay_id": int(stay),
        }


def _load_raw(root):
    record_ids, hashes = [], {}
    for letter in "ABC":
        path = root / "processed" / f"Physionet2012-set-{letter}-sparse.tar"
        with tarfile.open(path) as archive, archive.extractfile("series.feather") as f:
            series = f.read()
        hashes[f"{path.name}/series.feather"] = hashlib.sha256(series).hexdigest()
        ids = pd.read_feather(io.BytesIO(series), columns=["RecordID"])["RecordID"]
        record_ids.extend(map(int, ids.unique()))
    positions = {record: i for i, record in enumerate(record_ids)}
    if len(positions) != len(record_ids):
        raise ValueError("Duplicate RecordID in native split order")
    seen = set()
    values = np.full((len(record_ids), HOURS, len(FEATURE_NAMES)), np.nan, np.float32)
    for letter in "abc":
        path = root / "raw" / f"set-{letter}.tar.gz"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with tarfile.open(path, mode="r|gz") as archive:
            for member in archive:
                stem = Path(member.name).stem
                if not member.isfile() or not stem.isdecimal():
                    continue
                record = int(stem)
                if record not in positions:
                    continue
                if record in seen:
                    raise ValueError("Duplicate RecordID in raw archives")
                with archive.extractfile(member) as f:
                    values[positions[record]] = hourly_values(f)
                seen.add(record)
    if len(seen) != len(record_ids):
        raise ValueError("Missing raw records for the native split")
    return np.asarray(record_ids), values, hashes


def load_cohort(source=DEFAULT_DATA, *, mask_seed=MASK_SEED):
    if not isinstance(mask_seed, (int, np.integer)) or mask_seed < 0:
        raise ValueError("mask_seed must be a nonnegative integer")
    record_ids, values, hashes = _load_raw(Path(source).expanduser())
    development, test = train_test_split(np.arange(len(record_ids)), test_size=0.1, shuffle=False)
    train, validation = train_test_split(development, test_size=0.1, shuffle=False)
    observed = np.isfinite(values)
    scaling = {}
    for col, name in enumerate(FEATURE_NAMES):
        train_col = values[:len(train), :, col]
        measured = train_col[observed[:len(train), :, col]].astype(np.float64)
        if not len(measured):
            raise ValueError(f"No training values for {name}")
        mean = float(measured.mean())
        scale = float(measured.std()) or 1.0
        scaling[name] = {"n": len(measured), "mean": mean, "scale": scale}
        values[:, :, col] = (values[:, :, col] - mean) / scale
    values[~observed] = 0

    splits, reports = {}, {}
    for name, stays in (("train", train), ("validation", validation), ("test", test)):
        ds = GapDataset(values, observed, record_ids, stays, int(mask_seed), training=name == "train")
        counts = {
            "eligible_stays": len(ds), "ineligible_stays": len(stays) - len(ds),
            "eligible_windows": sum(map(len, ds.candidates.values())),
            "scored_observations": len(ds) * len(TARGET_NAMES) * GAP,
            "scored_by_channel": {target: len(ds) * GAP for target in TARGET_NAMES},
        }
        reports[name] = {
            "stays": len(stays), **counts, "by_gap_hours": {str(GAP): counts},
            "record_order_sha256": hashlib.sha256(record_ids[stays].astype("<i8").tobytes()).hexdigest(),
            "gap_sha256": hashlib.sha256(ds.examples.astype("<i8").tobytes()).hexdigest(),
        }
        splits[name] = ds
    return Cohort(splits=splits, provenance={
        "source": {"sha256": hashes}, "stays": len(record_ids),
        "features": list(FEATURE_NAMES), "target_channels": list(TARGET_NAMES),
        "hourly_values": "mean of finite, nonnegative raw dynamic events in each hour 0..47; exclude admission Weight at 00:00",
        "normalization": "population mean/SD over observed bins of all native training stays; no clipping",
        "scaling": scaling, "mask_seed": int(mask_seed), "gap_hours": list(GAP_HOURS),
        "nearby_hours_per_side": SIDE, "minimum_measured_hours_per_side": MIN_SIDE,
        "immediate_endpoints_required": True, "time_scale_hours": HOURS - 1,
        "gap_sampling": "PCG64([mask_seed,RecordID,epoch]) in training (1-based); PCG64([mask_seed,RecordID]) in validation/test; train gap hash is from epoch 1",
        "splits": reports,
    })

"""Extend held-out USHCN queries while preserving the original PyOmniTS inputs."""

from copy import copy
from pathlib import Path
import sys

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.data_provider.datasets.USHCN import Data, collate_fn, collate_fn_patch

CUTOFF = 149.5
TIME_SCALE = 200.0
HORIZONS = (3, 6, 12, 24)
COLLATORS = {"collate_fn": collate_fn, "collate_fn_patch": collate_fn_patch}


class HorizonDataset(Dataset):
    def __init__(self, configs, horizon):
        if horizon not in HORIZONS:
            raise ValueError(f"Expected a horizon in {HORIZONS}")
        if (configs.dataset_name != "USHCN" or configs.seq_len != 150 or configs.pred_len != 3
                or configs.task_name not in ("short_term_forecast", "long_term_forecast")
                or configs.missing_rate != 0 or configs.collate_fn not in COLLATORS):
            raise ValueError("Expected a USHCN three-target forecasting configuration with its original collator")
        self.horizon = horizon
        self.configs = copy(configs)
        folder = Path(self.configs.dataset_root_path)
        self.configs.dataset_root_path = str(folder if folder.is_absolute() else ROOT / folder)
        self.native = Data(configs=self.configs, flag="test")
        self._native_collate = COLLATORS[self.configs.collate_fn]
        # TSDM selects the test membership, then iterates its tensors in source ID order.
        # PyOmniTS' sample_ID instead follows sklearn's shuffled positional vector.
        parquet = Path(self.configs.dataset_root_path) / "processed/USHCN_DeBrouwer2019.parquet"
        source_index = pd.read_parquet(parquet, columns=[]).index
        ids = source_index.get_level_values("ID").unique()
        _, held_out = train_test_split(ids, test_size=0.1, random_state=1)
        self.station_ids = [int(i) for i in ids[ids.isin(held_out)]]
        if len(self.station_ids) != len(self.native) or source_index.get_level_values('Time').max() != TIME_SCALE:
            raise ValueError("USHCN split or time scale differs from the benchmark")

    def __len__(self):
        return len(self.native)

    def __getitem__(self, index):
        short = self.native[index]
        t, value = self.native.dataset[index].originals
        start = len(short['x_mark'])
        future = slice(start, start + self.horizon)
        marks, targets = t[future], value[future]
        if len(marks) != self.horizon or not torch.all(marks > CUTOFF / TIME_SCALE):
            raise ValueError(f"Incomplete horizon or unexpected cutoff at test index {index}")
        return {**short, 'future_marks': marks, 'future_values': targets,
                'station_id': self.station_ids[index]}

    def collate(self, examples):
        # Keep the trained context geometry, including all method-specific padding.
        # Supply the observed future times in rank order, independent of target-patch boundaries.
        batch = self._native_collate(examples)
        value = torch.stack([example['future_values'] for example in examples])
        batch.update(y=torch.nan_to_num(value), y_mark=torch.stack([
            example['future_marks'] for example in examples]).unsqueeze(-1),
            y_mask=value.isfinite().float(),
            station_id=torch.tensor([example['station_id'] for example in examples]))
        return batch


def horizon_loader(configs, horizon=24, batch_size=None):
    """Return the ordered test dataset and batches; `dataset.configs` has native H=3 padding dimensions."""
    dataset = HorizonDataset(configs, horizon)
    loader = DataLoader(dataset, batch_size=batch_size or configs.batch_size,
                        shuffle=False, num_workers=0, collate_fn=dataset.collate)
    return dataset, loader

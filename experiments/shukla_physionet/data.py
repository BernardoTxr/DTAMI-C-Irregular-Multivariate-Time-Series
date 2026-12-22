"""Archived HeTVAE PhysioNet tensors and the released timestamp-mask protocol."""
from dataclasses import dataclass, field
import hashlib
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = "78296e28f0daa592b4bfa63076d23fd6d75b1c9f"
DATA_PATH = ROOT / "storage/source_snapshots/hetvae/data/physionet_compressed.npz"
DATA_SHA256 = "51832e6f186d4323813c9498d3b5f7286f22ea0db926982606e7645f0ecf30f5"
DIM = 41
BATCH_SIZES = {"train": 128, "validation": 100, "test": 5}


def array_digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def _draw(timestamps, length, batch_size, rng, *, shuffle, fraction=0.5):
    """Match utils.subsample_timepoints, including its reseeding *per batch*."""
    mask = np.zeros((len(timestamps), length), dtype=np.bool_)
    for begin in range(0, len(timestamps), batch_size):
        seed = rng.randint(0, 100000) if shuffle else 0
        rng.seed(seed)
        for offset, indices in enumerate(timestamps[begin:begin + batch_size]):
            kept = rng.choice(indices, int(len(indices) * fraction), replace=False)
            mask[begin + offset, kept] = True
    return torch.from_numpy(mask)


@dataclass
class PhysionetCohort:
    splits: dict
    validation_indices: torch.Tensor
    selection_indices: torch.Tensor
    provenance: dict
    _rows: dict = field(repr=False)
    _epoch_states: dict = field(default_factory=dict, repr=False)

    def eval_masks(self, split, fraction=0.5):
        """Return the [stay, time] context selection; intersect with channel availability."""
        if not (0 <= fraction <= 1):
            raise ValueError("The sampling fraction must lie in [0, 1].")
        timestamps = self._rows[split]
        return _draw(timestamps, self.splits[split].size(1), BATCH_SIZES[split],
                     np.random.RandomState(0), shuffle=False, fraction=fraction)

    def train_masks(self, epoch, seed=1):
        """Full training-pool row selections in native order, for a one-based epoch."""
        if not isinstance(epoch, (int, np.integer)) or epoch < 1:
            raise ValueError("Epoch is a positive, one-based integer.")
        if epoch <= 10:
            key = (int(seed), False)
            index = int(epoch) - 1
        else:
            # train.py evaluates every 10 epochs. The final testing minibatch
            # determines the resulting RNG state; every such reset is identical.
            key = (0, True)
            index = (int(epoch) - 1) % 10
        rng = np.random.RandomState()
        if key not in self._epoch_states:
            if key[1]:
                last = self._rows["test"][-BATCH_SIZES["test"]:]
                _draw(last, self.splits["test"].size(1), len(last), rng, shuffle=False)
            else:
                rng.seed(seed)
            self._epoch_states[key] = {0: rng.get_state()}
        cache = self._epoch_states[key]
        start = max(i for i in cache if i <= index)
        rng.set_state(cache[start])
        for i in range(start, index + 1):
            mask = _draw(self._rows["train"], self.splits["train"].size(1),
                         BATCH_SIZES["train"], rng, shuffle=True)
            cache[i + 1] = rng.get_state()
        return mask


def load_cohort(path=DATA_PATH):
    path = Path(path)
    with path.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if file_hash != DATA_SHA256:
        raise ValueError(f"{path} differs from the released HeTVAE PhysioNet archive.")
    with np.load(path, allow_pickle=False) as archive:
        train = torch.from_numpy(archive["train"])
        test = torch.from_numpy(archive["test"])
    _, val_idx = train_test_split(np.arange(len(train)), train_size=0.8, shuffle=True, random_state=11)
    val_idx = torch.from_numpy(val_idx)
    selection = torch.arange(len(train))[~torch.isin(torch.arange(len(train)), val_idx)]
    splits = {"train": train, "validation": train[val_idx], "test": test}
    rows = {}
    split_info = {}
    for split, tensor in splits.items():
        native_mask = tensor[:, :, DIM:2*DIM].numpy()
        valid_times = native_mask.any(axis=2)
        rows[split] = [np.flatnonzero(row) for row in valid_times]
        split_info[split] = {
            "shape": list(tensor.shape), "observed_timestamps": int(valid_times.sum()),
            "observed_scalars": int(np.count_nonzero(native_mask)),
        }
    archive_provenance = {
        "upstream_commit": UPSTREAM, "upstream_repo": "https://github.com/reml-lab/hetvae",
        "archive": "data/physionet_compressed.npz", "archive_sha256": file_hash,
        "features": DIM, "layout": "41 preprocessed values, 41 observation masks and one normalized time",
        "preprocessing": "Released float32 values, masks and times, with no additional transformation",
        "sampling": "Floor(half of nonempty timestamps), all measured channels at each retained time; complement of original measured entries is scored",
        "test_masks": "Reset NumPy MT19937 to 0 per ordered batch of 5",
        "training_masks": "MT19937 seeded at training start; per-batch random reseed as train.py --shuffle; eval reset at each tenth epoch",
        "validation": "1280 rows sampled from archive training pool with sklearn random_state=11",
        "validation_indices_sha256": array_digest(val_idx), "split_counts": split_info,
        "batch_sizes": BATCH_SIZES.copy(),
    }
    return PhysionetCohort(splits, val_idx, selection, archive_provenance, rows)

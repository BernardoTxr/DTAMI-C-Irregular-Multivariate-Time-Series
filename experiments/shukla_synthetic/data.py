"""Shukla--Marlin synthetic trajectories, with paper and released-code grids.

The context mask is True exactly at the input observations. Complementary noisy
values are the scored targets. The clean curves are supplied only for figures.
"""
from dataclasses import dataclass, field
import hashlib

import numpy as np
from sklearn.model_selection import train_test_split
import torch


UPSTREAM_REVISION = "78296e28f0daa592b4bfa63076d23fd6d75b1c9f"
N_TRAJECTORIES = 2000
BATCH_SIZES = {"train": 128, "validation": 128, "test": 5}


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _draw_context(rng, n, steps, maximum=None, count=None):
    mask = np.zeros((n, steps), dtype=bool)
    grid = np.arange(steps)
    for row in mask:
        size = rng.randint(3, maximum + 1) if count is None else count
        row[rng.choice(grid, size=size, replace=False)] = True
    return mask


@dataclass
class SyntheticCohort:
    values: torch.Tensor
    clean: torch.Tensor
    times: torch.Tensor
    splits: dict
    provenance: dict
    _generation_state: tuple
    _epoch_states: dict = field(default_factory=dict, repr=False)

    def train_masks(self, epoch):
        """One training pass in original trajectory order, resampled per epoch."""
        if not isinstance(epoch, (int, np.integer)) or epoch < 1:
            raise ValueError("epoch must be a positive, one-based integer")
        n, steps = len(self.splits["train"]), len(self.times)
        cap = self.provenance["context_max_inclusive"]
        rng = np.random.RandomState()
        # The executed synthetic notebook evaluates every 100 epochs (train.py
        # uses 10). Its evaluations
        # reset the global NumPy RNG in each minibatch. The final test batch has
        # five rows. Isolate that behavior from model/validation code here.
        reset_period = self.provenance["training_mask_reset_interval"]
        if reset_period and epoch > reset_period:
            key = (True, (int(epoch) - 1) % reset_period)
            origin = (True, 0)
            if origin not in self._epoch_states:
                rng.seed(0)
                _draw_context(rng, 5, steps, count=steps // 2)
                self._epoch_states[origin] = rng.get_state()
        else:
            key = (False, int(epoch) - 1)
            origin = (False, 0)
            self._epoch_states.setdefault(origin, self._generation_state)
        start = max(i for phase, i in self._epoch_states if phase == key[0] and i <= key[1])
        rng.set_state(self._epoch_states[(key[0], start)])
        for i in range(start, key[1] + 1):
            mask = _draw_context(rng, n, steps, maximum=cap)
            self._epoch_states[(key[0], i + 1)] = rng.get_state()
        return torch.from_numpy(mask)

    def eval_masks(self, split, mode="sparse"):
        """Fixed evaluation masks in the supplied split's native iteration order.

        'half' reproduces evaluate_hetvae, including repeated batch-local masks.
        'sparse' uses the training count distribution with a fixed RNG.
        Fixed counts 3/10/20 match the notebook displays for its first 20 test
        trajectories and extend each display's sampler to the remaining ones.
        """
        n, steps = len(self.splits[split]), len(self.times)
        if mode == "half":
            batch = BATCH_SIZES[split]
            mask = _draw_context(np.random.RandomState(0), min(n, batch), steps, count=steps // 2)
            return torch.from_numpy(np.tile(mask, (int(np.ceil(n / len(mask))), 1))[:n])
        rng = np.random.RandomState(0)
        if mode == "sparse":
            return torch.from_numpy(_draw_context(rng, n, steps, maximum=self.provenance["context_max_inclusive"]))
        if mode not in (3, 10, 20):
            raise ValueError("mode must be sparse, half, 3, 10, or 20")
        # viz() iterates over 20 trajectories at each earlier observation count.
        # Its randint(low, low+1) is degenerate and consumes no RandomState draw.
        for previous in (3, 10, 20):
            if previous == mode:
                break
            _draw_context(rng, min(20, n), steps, count=previous)
        return torch.from_numpy(_draw_context(rng, n, steps, count=mode))


def load_cohort(protocol="paper", *, disjoint_validation=False):
    """Build the complete seeded dataset and original in-order split manifests.

    By default the 320 validation trajectories belong to the 1,600 training
    pool as in the repository. Set disjoint_validation=True to exclude them from
    the training split, keeping the original test trajectories and split order.
    """
    if protocol == "paper":
        refs = 0.1 * np.arange(1, 11)
        times = 0.02 * np.arange(1, 51)
        cap = 10
    elif protocol == "upstream":
        refs = np.linspace(0, 1, 10)
        times = np.linspace(0, 1, 51)
        cap = 9
    else:
        raise ValueError("protocol must be paper or upstream")
    rng = np.random.RandomState(0)
    weights = np.exp(-120.0 * (times[:, None] - refs[None, :]) ** 2)
    weights /= weights.sum(1, keepdims=True)
    clean = np.empty((N_TRAJECTORIES, len(times)))
    noisy = np.empty_like(clean)
    for i in range(N_TRAJECTORIES):
        clean[i] = np.dot(weights, rng.randn(10))
        noisy[i] = clean[i] + 0.1 * rng.randn(len(times))
    train, test = train_test_split(np.arange(N_TRAJECTORIES), train_size=0.8, shuffle=True, random_state=42)
    _, val = train_test_split(train, train_size=0.8, shuffle=True, random_state=42)
    if disjoint_validation:
        train = train[~np.isin(train, val)]
    values = torch.from_numpy(noisy).float()
    splits = {k: torch.from_numpy(v) for k, v in (("train", train), ("validation", val), ("test", test))}
    provenance = {
        "protocol": protocol, "upstream_revision": UPSTREAM_REVISION, "data_seed": 0, "split_seed": 42,
        "alpha": 120.0, "noise_sd": 0.1, "n_trajectories": N_TRAJECTORIES,
        "reference_times": refs.tolist(), "query_times": times.tolist(), "context_min": 3,
        "context_max_inclusive": cap,
        "validation_overlaps_training": not disjoint_validation,
        "training_mask_reset_interval": 100 if protocol == "upstream" else None,
        "sampling": "MT19937; 10 reference draws then one noise draw per grid time per trajectory",
        "target": "complement of context on noisy values; pooled by number of target observations",
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_sha256": {k: array_digest(v.numpy().astype("<i8")) for k, v in splits.items()},
        "noisy_float32_sha256": array_digest(values.numpy().astype("<f4")),
    }
    return SyntheticCohort(values, torch.from_numpy(clean).float(), torch.from_numpy(times).float(),
                           splits, provenance, rng.get_state())

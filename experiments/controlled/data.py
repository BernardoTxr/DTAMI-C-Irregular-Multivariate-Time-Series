"""Deterministic irregular damped-sinusoid data used in the ASOC study.

This module is deliberately self-contained: it does not import the authors'
research repository or any PyOmniTS data adapter.  The split, masking, and
simulation rules match the frozen controlled experiment exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn import model_selection
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class SimulatorParameters:
    """Ground-truth parameters of the three-component simulator."""

    frequencies: tuple[float, ...] = (2.0, 3.0, 5.0)
    decay_rates: tuple[float, ...] = (1.0, 2.0, 1.5)
    time_min: float = 0.0
    time_max: float = 2.0


class DampedSinusoids:
    """Irregular samples of a fixed family of damped sinusoids.

    Every series has independent amplitudes, phases, timestamps, and noise,
    while the three frequencies and decay rates are shared.  The target is
    interpolation at randomly hidden, in-range observations; this is not an
    unseen-gap or extrapolation benchmark.
    """

    input_dim = 1

    def __init__(
        self,
        *,
        batch_size: int = 64,
        n_series: int = 640,
        total_points: int = 80,
        noise_std: float = 0.05,
        data_seed: int = 0,
        split_seed: int = 42,
    ) -> None:
        if n_series < 10:
            raise ValueError("n_series must be at least 10")
        if total_points < 2:
            raise ValueError("total_points must be at least 2")
        if not 0.0 <= noise_std:
            raise ValueError("noise_std must be non-negative")

        self.parameters = SimulatorParameters()
        rng = np.random.RandomState(data_seed)
        frequencies = np.asarray(self.parameters.frequencies)
        decay_rates = np.asarray(self.parameters.decay_rates)
        n_components = len(frequencies)

        signals: list[np.ndarray] = []
        ground_truth: list[np.ndarray] = []
        timestamps: list[np.ndarray] = []
        for _ in range(n_series):
            time = np.sort(
                rng.uniform(
                    self.parameters.time_min,
                    self.parameters.time_max,
                    total_points,
                )
            )
            phases = rng.uniform(0.0, 2.0 * np.pi, size=n_components)
            amplitudes = rng.uniform(0.5, 1.0, size=n_components)
            clean = sum(
                amplitude
                * np.exp(-decay * time)
                * np.sin(2.0 * np.pi * frequency * time + phase)
                for amplitude, decay, frequency, phase in zip(
                    amplitudes, decay_rates, frequencies, phases
                )
            ) / n_components
            ground_truth.append(clean.copy())
            signals.append(clean + noise_std * rng.randn(total_points))
            timestamps.append(time)

        signal_array = np.asarray(signals, dtype=np.float32)
        mask_array = np.ones_like(signal_array)
        timestamp_array = np.asarray(timestamps, dtype=np.float32)
        packed = np.stack([signal_array, mask_array, timestamp_array], axis=2)

        train, test = model_selection.train_test_split(
            packed, train_size=0.8, random_state=split_seed, shuffle=True
        )
        train, validation = model_selection.train_test_split(
            train, train_size=0.8, random_state=split_seed, shuffle=True
        )
        _, ground_truth_test = model_selection.train_test_split(
            np.asarray(ground_truth, dtype=np.float32),
            train_size=0.8,
            random_state=split_seed,
            shuffle=True,
        )

        self.train_dataloader = DataLoader(
            torch.from_numpy(train).float(),
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
        )
        self.val_dataloader = DataLoader(
            torch.from_numpy(validation).float(),
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
        )
        # Batch size five is part of the frozen inference protocol.
        self.test_dataloader = DataLoader(
            torch.from_numpy(test).float(), batch_size=5, shuffle=False
        )
        self.ground_truth = ground_truth_test

    @property
    def dataset_params(self) -> dict[str, list[float]]:
        return {
            "freqs": list(self.parameters.frequencies),
            "lams": list(self.parameters.decay_rates),
        }

    def prepare_batch(
        self,
        batch: torch.Tensor,
        *,
        context_fraction: float,
        device: torch.device,
        rng: np.random.Generator,
        shuffle: bool,
    ) -> dict[str, torch.Tensor]:
        """Hide timepoints and return the model/target tensors.

        Training masks use the run-local generator.  Validation and test
        masks use a per-position seed, reproducing the deterministic mask
        protocol used for model selection and final evaluation.
        """

        if not 0.0 < context_fraction < 1.0:
            raise ValueError("context_fraction must be strictly between 0 and 1")

        values = batch[:, :, :1].clone().to(device)
        observations_mask = batch[:, :, 1:2].clone().to(device).bool()
        time = batch[:, :, -1].clone().to(device)
        batch_size, sequence_length, _ = values.shape
        n_context = max(1, int(sequence_length * context_fraction))

        context_mask = torch.zeros(
            batch_size, sequence_length, dtype=torch.bool, device=device
        )
        for sample_index in range(batch_size):
            sample_rng = rng if shuffle else np.random.default_rng(sample_index)
            observed = np.sort(
                sample_rng.choice(sequence_length, size=n_context, replace=False)
            )
            context_mask[sample_index, observed] = True

        target_mask = observations_mask & ~context_mask.unsqueeze(-1)
        data = torch.cat((values, observations_mask.float()), dim=-1)
        data[~context_mask] = float("nan")
        targets = values.clone()
        targets[~target_mask] = float("nan")
        return {
            "data": data,
            "timestamps": time,
            "context_mask": context_mask,
            "target_mask": target_mask,
            "target_features": targets,
            "context_features": values,
            "observations_mask": observations_mask,
        }


__all__ = ["DampedSinusoids", "SimulatorParameters"]

"""Reproducible, irregular samples from a fixed-wall, four-mass undamped spring chain."""

import json
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def normal_modes():
    """Columns are orthonormal mass displacements; angular rates use physical time."""
    n = PROTOCOL["physics"]["masses"]
    k = np.arange(1, n + 1)
    modes = np.sqrt(2 / (n + 1)) * np.sin(np.pi * np.outer(k, k) / (n + 1))
    frequency = np.sin(np.pi * k / (2 * (n + 1))) / np.sin(np.pi / (2 * (n + 1)))
    return modes, 2 * np.pi * frequency


def design(times):
    """Map the eight latent quadratures to all four positions at each supplied time."""
    modes, omega = normal_modes()
    angle = np.asarray(times, dtype=np.float64)[..., None, None] * omega
    return np.concatenate((modes * np.cos(angle), modes * np.sin(angle)), axis=-1)


def load_split(name):
    """Return only x, x_mask, x_mark, y_mark and clean y as float32 CPU tensors."""
    seed, count = PROTOCOL["split"][name]
    context = PROTOCOL["context"]
    future = PROTOCOL["forecast"]
    points = context["points"]
    masses = PROTOCOL["physics"]["masses"]
    time_rng, mask_rng, state_rng, noise_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4)
    )
    width = (context["end"] - context["start"]) / points
    times = (context["start"] + (np.arange(points) + time_rng.random((count, points))) * width).astype(np.float32)
    times = np.clip(times, context["start"], np.nextafter(np.float32(context["end"]), -np.inf, dtype=np.float32))
    active = np.argsort(mask_rng.random((count, points, masses)), axis=-1)[..., :context["observed_masses_per_timestamp"]]
    mask = np.zeros((count, points, masses), dtype=bool)
    np.put_along_axis(mask, active, True, axis=-1)

    state = state_rng.standard_normal((count, 2 * masses))
    positions = np.einsum("btck,bk->btc", design(times), state)
    noisy = positions + context["noise_sd"] * noise_rng.standard_normal(positions.shape)

    periods = future["test_periods"] if name == "test" else future["train_periods"]
    rate = future["queries_per_period"]
    query = np.arange(1, periods * rate + 1, dtype=np.float32) / rate
    target = np.einsum("tck,bk->btc", design(query), state)
    return {
        "x": torch.from_numpy(np.where(mask, noisy, 0).astype(np.float32)),
        "x_mask": torch.from_numpy(mask.astype(np.float32)),
        "x_mark": torch.from_numpy(times[..., None]),
        "y_mark": torch.from_numpy(np.broadcast_to(query[None, :, None], (count, len(query), 1)).copy()),
        "y": torch.from_numpy(target.astype(np.float32)),
    }


def lead_mse(prediction, target):
    """Return one clean MSE per query, averaging trajectories and mass channels."""
    pred = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(target, dtype=np.float64)
    if pred.shape != truth.shape or pred.ndim != 3:
        raise ValueError("Prediction and target must have the same [trajectory, query, channel] shape")
    return ((pred - truth) ** 2).mean(axis=(0, 2))


def band_means(per_lead):
    """Aggregate a 32- or 128-query lead vector by the available right-closed bands."""
    values = np.asarray(per_lead)
    rate = PROTOCOL["forecast"]["queries_per_period"]
    if values.ndim != 1 or len(values) not in (rate, 4 * rate):
        raise ValueError("Expected one score per query on the training or held-out grid")
    return [float(values[lo * rate:hi * rate].mean())
            for lo, hi in PROTOCOL["forecast"]["bands"] if hi * rate <= len(values)]


def band_mse(prediction, target):
    """Return clean MSEs as a list in the protocol's horizon-band order."""
    return band_means(lead_mse(prediction, target))

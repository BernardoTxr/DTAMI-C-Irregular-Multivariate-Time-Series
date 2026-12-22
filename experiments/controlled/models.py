"""Models used by the bounded DTAMI-C controlled experiment.

Only the proposed model and the three declared learned baselines live here.
Keeping this small public implementation beside the protocol makes the
controlled result directly auditable.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def masked_loss(
    predictions: Tensor,
    targets: Tensor,
    target_mask: Tensor,
    metric: str = "mse",
) -> Tensor:
    """Calculate a mean loss over observed target entries only."""

    residual = targets[target_mask] - predictions[target_mask]
    if metric == "mse":
        return residual.square().sum() / target_mask.sum()
    if metric == "mae":
        return residual.abs().sum() / target_mask.sum()
    raise ValueError(f"unknown metric: {metric!r}")


def orthogonality_error(matrix: Tensor) -> float:
    identity = torch.eye(
        matrix.shape[0], device=matrix.device, dtype=matrix.dtype
    )
    error = torch.linalg.matrix_norm(matrix.T @ matrix - identity)
    return float(error.detach())


class ExperimentModel(nn.Module):
    """Common training hooks for the controlled models."""

    def compute_loss(
        self,
        predictions: Tensor,
        target_features: Tensor,
        target_mask: Tensor,
        metric: str,
    ) -> Tensor:
        return masked_loss(predictions, target_features, target_mask, metric)

    def post_step(self) -> None:
        """Optional post-optimizer constraint hook."""


def _initial_spectrum(
    n_modes: int,
    *,
    frequency_min: float = 0.0,
    frequency_max: float = 6.0,
    radius_min: float = 0.05,
    radius_max: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Frequency-uniform angles and area-uniform annulus magnitudes."""

    if frequency_min < 0.0 or frequency_max <= frequency_min:
        raise ValueError("require 0 <= frequency_min < frequency_max")
    if radius_min < 0.0 or radius_max < radius_min:
        raise ValueError("require 0 <= radius_min <= radius_max")

    frequency = (
        torch.rand(n_modes) * (frequency_max - frequency_min) + frequency_min
    )
    theta = 2.0 * math.pi * frequency
    uniform = torch.rand(n_modes)
    radius_squared = (
        uniform * (radius_max**2 - radius_min**2) + radius_min**2
    )
    log_radius = 0.5 * torch.log(radius_squared.clamp_min(1e-8))
    return log_radius, theta


class DTAMI_C(ExperimentModel):
    """DTAMI-C with analytic complex-conjugate rotation--scaling modes.

    The controlled study uses the causal state path so observations are
    ingested only from the left.  Time translation is evaluated directly in
    the learned basis and does not use a numerical ODE solver.
    """

    def __init__(
        self,
        *,
        hidden_units: int,
        input_size: int,
        beta: float,
        frequency_max: float,
    ) -> None:
        super().__init__()
        if hidden_units <= 0 or hidden_units % 2:
            raise ValueError("DTAMI-C requires a positive even hidden width")
        if beta < 0:
            raise ValueError("beta must be non-negative")

        self.hidden_units = hidden_units
        self.input_size = input_size
        self.beta = beta
        self.orthogonality_error: float | None = None

        # Module construction order is frozen because it affects seeded
        # PyTorch initialization and therefore exact run reproducibility.
        self.ingest_observation = nn.GRU(
            input_size * 2, hidden_units, num_layers=1, batch_first=True
        )
        self.output_layer = nn.Linear(hidden_units, input_size)
        self.U = nn.Parameter(torch.empty(hidden_units, hidden_units))
        nn.init.orthogonal_(self.U)
        log_radius, theta = _initial_spectrum(
            hidden_units // 2,
            frequency_min=0.0,
            frequency_max=frequency_max,
            radius_min=0.05,
            radius_max=1.0,
        )
        self.log_radius = nn.Parameter(log_radius)
        self.theta = nn.Parameter(theta)

    def parseval_loss(self) -> Tensor:
        identity = torch.eye(
            self.U.shape[0], device=self.U.device, dtype=self.U.dtype
        )
        return (self.beta / 2.0) * torch.norm(self.U.T @ self.U - identity).square()

    @torch.no_grad()
    def post_step(self) -> None:
        self.U.copy_(
            (1.0 + self.beta) * self.U
            - self.beta * ((self.U @ self.U.T) @ self.U)
        )
        self.orthogonality_error = orthogonality_error(self.U)

    def compute_loss(
        self,
        predictions: Tensor,
        target_features: Tensor,
        target_mask: Tensor,
        metric: str,
    ) -> Tensor:
        return super().compute_loss(
            predictions, target_features, target_mask, metric
        ) + self.parseval_loss()

    def incorporate_observation(self, features: Tensor, hidden: Tensor) -> Tensor:
        _, updated = self.ingest_observation(
            features.unsqueeze(1), hidden.unsqueeze(0)
        )
        return updated.squeeze(0)

    def time_translation(self, hidden: Tensor, delta_t: Tensor) -> Tensor:
        """Apply ``U D(delta_t) U^T`` using paired real coordinates."""

        basis_state = hidden @ self.U
        even = basis_state[:, 0::2]
        odd = basis_state[:, 1::2]
        scale = torch.exp(
            self.log_radius.unsqueeze(0) * delta_t.unsqueeze(1)
        )
        angle = self.theta.unsqueeze(0) * delta_t.unsqueeze(1)
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        translated = torch.empty_like(basis_state)
        translated[:, 0::2] = scale * (cosine * even - sine * odd)
        translated[:, 1::2] = scale * (sine * even + cosine * odd)
        return translated @ self.U.T

    def forward(
        self,
        data: Tensor,
        timestamps: Tensor,
        h_0: Tensor,
        context_mask: Tensor,
    ) -> Tensor:
        self.orthogonality_error = orthogonality_error(self.U)
        delta_t = torch.diff(timestamps, dim=1)
        if torch.any(delta_t < -1e-6):
            raise ValueError("DTAMI-C requires non-decreasing timestamps")
        delta_t = delta_t.clamp_min(0.0)

        batch_size, sequence_length, _ = data.shape
        states = torch.zeros(
            batch_size,
            sequence_length,
            self.hidden_units,
            device=data.device,
            dtype=data.dtype,
        )
        states[:, 0, :] = h_0[:, 0, :]
        hidden = h_0[:, 0, :].clone()
        for step in range(sequence_length - 1):
            observed = context_mask[:, step]
            hidden[observed] = self.incorporate_observation(
                data[:, step, :][observed], hidden[observed]
            )
            hidden = self.time_translation(hidden, delta_t[:, step])
            states[:, step + 1, :] = hidden
        return self.output_layer(states)


class GRU(ExperimentModel):
    """Time-naive autoregressive GRU baseline."""

    def __init__(
        self, *, hidden_units: int, input_size: int, extra_input_dim: int = 0
    ) -> None:
        super().__init__()
        self.hidden_units = hidden_units
        self.input_size = input_size
        self.gru = nn.GRU(
            input_size * 2 + extra_input_dim,
            hidden_units,
            num_layers=1,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_units, input_size)

    def forward(
        self,
        data: Tensor,
        timestamps: Tensor,
        h_0: Tensor,
        context_mask: Tensor,
    ) -> Tensor:
        del timestamps
        batch_size, sequence_length, _ = data.shape
        hidden = h_0[:, 0, :].contiguous()
        previous_prediction = torch.zeros(
            batch_size,
            self.input_size,
            device=data.device,
            dtype=data.dtype,
        )
        predictions = []
        for step in range(sequence_length):
            observed = context_mask[:, step].unsqueeze(1)
            features = torch.where(
                observed,
                torch.nan_to_num(data[:, step, : self.input_size], nan=0.0),
                previous_prediction,
            )
            rest = torch.nan_to_num(
                data[:, step, self.input_size :], nan=0.0
            )
            model_input = torch.cat([features, rest], dim=-1)
            _, updated = self.gru(
                model_input.unsqueeze(1), hidden.unsqueeze(0).contiguous()
            )
            hidden = updated.squeeze(0).contiguous()
            prediction = self.output_layer(hidden)
            predictions.append(prediction)
            previous_prediction = prediction
        return torch.stack(predictions, dim=1)


class SinusoidalTimeEncoding(nn.Module):
    def __init__(self, dimension: int = 16, max_frequency: float = 12.0 * math.pi):
        super().__init__()
        if dimension % 2:
            raise ValueError("time-encoding dimension must be even")
        frequencies = torch.exp(
            torch.linspace(0.0, math.log(max_frequency), dimension // 2)
        )
        self.register_buffer("frequencies", frequencies)

    def forward(self, timestamps: Tensor) -> Tensor:
        angle = timestamps.unsqueeze(-1) * self.frequencies
        return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)


class TimeEncodedGRU(ExperimentModel):
    """GRU baseline augmented with a fixed encoding of absolute time."""

    def __init__(self, *, hidden_units: int, input_size: int) -> None:
        super().__init__()
        self.base = GRU(
            hidden_units=hidden_units, input_size=input_size, extra_input_dim=16
        )
        self.time_encoding = SinusoidalTimeEncoding()

    def forward(
        self,
        data: Tensor,
        timestamps: Tensor,
        h_0: Tensor,
        context_mask: Tensor,
    ) -> Tensor:
        augmented = torch.cat([data, self.time_encoding(timestamps)], dim=-1)
        return self.base(augmented, timestamps, h_0, context_mask)


class ODERNN(ExperimentModel):
    """ODE-RNN with a fixed-step RK4 flow between observations."""

    max_step = 0.05
    max_substeps = 200

    def __init__(self, *, hidden_units: int, input_size: int) -> None:
        super().__init__()
        self.hidden_units = hidden_units
        self.input_size = input_size
        self.ode_function = nn.Sequential(
            nn.Linear(hidden_units, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, hidden_units),
        )
        self.gru_cell = nn.GRUCell(input_size * 2, hidden_units)
        self.output_layer = nn.Linear(hidden_units, input_size)

    def _evolve(self, hidden: Tensor, delta_t: Tensor) -> Tensor:
        maximum_delta = float(delta_t.abs().max())
        if maximum_delta == 0.0:
            return hidden
        n_substeps = max(
            1,
            min(self.max_substeps, math.ceil(maximum_delta / self.max_step)),
        )
        step_size = (delta_t / n_substeps).unsqueeze(-1)
        for _ in range(n_substeps):
            k1 = self.ode_function(hidden)
            k2 = self.ode_function(hidden + 0.5 * step_size * k1)
            k3 = self.ode_function(hidden + 0.5 * step_size * k2)
            k4 = self.ode_function(hidden + step_size * k3)
            hidden = hidden + step_size * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return hidden

    def forward(
        self,
        data: Tensor,
        timestamps: Tensor,
        h_0: Tensor,
        context_mask: Tensor,
    ) -> Tensor:
        batch_size, sequence_length, _ = data.shape
        hidden = h_0[:, 0, :].contiguous()
        predictions = []
        for step in range(sequence_length):
            if step:
                hidden = self._evolve(
                    hidden, timestamps[:, step] - timestamps[:, step - 1]
                )
            observed = context_mask[:, step].unsqueeze(1)
            model_input = torch.nan_to_num(data[:, step, :], nan=0.0)
            updated = self.gru_cell(model_input, hidden)
            hidden = torch.where(observed, updated, hidden)
            predictions.append(self.output_layer(hidden))
        return torch.stack(predictions, dim=1)


def build_model(
    name: str,
    *,
    hidden_units: int,
    input_size: int,
    beta: float,
    frequency_max: float,
) -> ExperimentModel:
    if name == "dtami_c":
        return DTAMI_C(
            hidden_units=hidden_units,
            input_size=input_size,
            beta=beta,
            frequency_max=frequency_max,
        )
    if name == "gru":
        return GRU(hidden_units=hidden_units, input_size=input_size)
    if name == "gru_time":
        return TimeEncodedGRU(hidden_units=hidden_units, input_size=input_size)
    if name == "ode_rnn":
        return ODERNN(hidden_units=hidden_units, input_size=input_size)
    raise ValueError(f"unknown learned model: {name!r}")


__all__ = [
    "DTAMI_C",
    "GRU",
    "MODEL_LABELS",
    "ODERNN",
    "TimeEncodedGRU",
    "build_model",
    "masked_loss",
]


MODEL_LABELS = {
    "last_observation": "Last observation",
    "dtami_c": "DTAMI-C",
    "gru": "GRU",
    "gru_time": "GRU + time encoding",
    "ode_rnn": "ODE-RNN",
}

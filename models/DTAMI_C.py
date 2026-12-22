"""DTAMI-C model adapter for irregular forecasting in PyOmniTS.

This file is intentionally self-contained. It exposes the ``Model`` class
expected by PyOmniTS. DTAMI-C decouples a GRU measurement-ingestion cell from
analytic complex-spectral time advancement implemented as real 2 x 2
rotation-scaling blocks.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn


def _config(configs: Any, name: str, default: Any) -> Any:
    """Read an optional model setting without coupling to ExpConfigs."""

    return getattr(configs, name, default)


def _initial_spectrum(
    n_modes: int,
    *,
    frequency_min: float,
    frequency_max: float,
    radius_min: float,
    radius_max: float,
) -> tuple[Tensor, Tensor]:
    if frequency_min < 0 or frequency_max <= frequency_min:
        raise ValueError(
            "DTAMI-C requires 0 <= frequency_min < frequency_max, got "
            f"{frequency_min} and {frequency_max}"
        )
    if radius_min <= 0 or radius_max < radius_min:
        raise ValueError(
            "DTAMI-C requires 0 < radius_min <= radius_max, got "
            f"{radius_min} and {radius_max}"
        )

    frequencies = torch.empty(n_modes).uniform_(frequency_min, frequency_max)
    theta = 2.0 * math.pi * frequencies

    # Uniform area density on the declared annulus.
    radius_squared = torch.empty(n_modes).uniform_(
        radius_min**2, radius_max**2
    )
    log_radius = 0.5 * torch.log(radius_squared)
    return log_radius, theta


class Model(nn.Module):
    """PyOmniTS-compatible DTAMI-C forecasting model.

    ``d_model`` is the even latent width.  Timestamps are consumed directly,
    so their units determine the units of the learned angular frequencies and
    exponential rates.  The published forecasting configuration uses the
    causal path and never ingests target values or target masks.
    """

    def __init__(self, configs: Any) -> None:
        super().__init__()
        if configs.task_name not in {"short_term_forecast", "long_term_forecast"}:
            raise NotImplementedError(
                "DTAMI-C supports forecasting only."
            )

        self.input_size = int(configs.enc_in)
        self.hidden_size = int(configs.d_model)
        if self.hidden_size <= 0 or self.hidden_size % 2:
            raise ValueError(
                "DTAMI-C requires a positive even d_model, got "
                f"{self.hidden_size}"
            )

        self.pred_len = int(configs.pred_len_max_irr or configs.pred_len)
        self.beta = float(_config(configs, "dtami_c_beta", 0.5))
        if self.beta < 0:
            raise ValueError(
                "dtami_c_beta must be non-negative, "
                f"got {self.beta}"
            )

        self.state_path = str(
            _config(configs, "dtami_c_state_path", "causal")
        ).lower()
        if self.state_path != "causal":
            raise ValueError(
                "DTAMI-C supports only dtami_c_state_path='causal'."
            )

        frequency_min = float(
            _config(configs, "dtami_c_frequency_min", 0.0)
        )
        frequency_max = float(
            _config(configs, "dtami_c_frequency_max", 6.0)
        )
        radius_min = float(_config(configs, "dtami_c_radius_min", 0.05))
        radius_max = float(_config(configs, "dtami_c_radius_max", 1.0))

        self.ingestion = nn.GRUCell(2 * self.input_size, self.hidden_size)
        self.output_projection = nn.Linear(self.hidden_size, self.input_size)

        self.U = nn.Parameter(torch.empty(self.hidden_size, self.hidden_size))
        nn.init.orthogonal_(self.U)
        log_radius, theta = _initial_spectrum(
            self.hidden_size // 2,
            frequency_min=frequency_min,
            frequency_max=frequency_max,
            radius_min=radius_min,
            radius_max=radius_max,
        )
        self.log_radius = nn.Parameter(log_radius)
        self.theta = nn.Parameter(theta)

    def parseval_loss(self) -> Tensor:
        identity = torch.eye(
            self.hidden_size, device=self.U.device, dtype=self.U.dtype
        )
        residual = self.U.transpose(0, 1) @ self.U - identity
        return 0.5 * self.beta * residual.square().sum()

    @torch.no_grad()
    def artifact_metrics(self) -> dict[str, float]:
        """Return model-specific diagnostics for the reproducibility bundle."""

        identity = torch.eye(
            self.hidden_size, device=self.U.device, dtype=self.U.dtype
        )
        residual = self.U.transpose(0, 1) @ self.U - identity

        # A deterministic, scale-free diagnostic for the approximation caused
        # by using U^T instead of U^{-1} when the learned basis is not exactly
        # orthogonal. T(a)T(b) should equal T(a+b) for an orthogonal basis.
        delta_a = self.U.new_full((self.hidden_size,), 0.37)
        delta_b = self.U.new_full((self.hidden_size,), 0.61)
        translated_a = self.time_translation(identity, delta_a)
        composed = self.time_translation(translated_a, delta_b)
        direct = self.time_translation(identity, delta_a + delta_b)
        direct_norm = torch.linalg.matrix_norm(direct).clamp_min(
            torch.finfo(self.U.dtype).eps
        )
        composition_defect = torch.linalg.matrix_norm(composed - direct) / direct_norm
        return {
            "basis_orthogonality_error": float(
                torch.linalg.matrix_norm(residual).detach().cpu()
            ),
            "normalized_composition_defect": float(
                composition_defect.detach().cpu()
            ),
        }

    @torch.no_grad()
    def _project_expansive_basis(self) -> None:
        """Project only genuinely expansive singular values of the basis.

        The analytic translation uses U D U^T. Without Parseval correction
        (beta=0), even a small singular value above one is applied twice at
        every step and can therefore grow exponentially with sequence length.
        Projection onto the spectral-norm unit ball removes that unintended
        basis amplification while retaining every subunit singular value, so
        beta continues to control how closely the basis approaches an
        isometry.
        """

        if not bool(torch.isfinite(self.U).all().item()):
            raise FloatingPointError(
                "DTAMI-C basis parameter U contains a non-finite value"
            )

        left, singular_values, right_transpose = torch.linalg.svd(
            self.U, full_matrices=False
        )
        if not bool(torch.isfinite(singular_values).all().item()):
            raise FloatingPointError(
                "DTAMI-C basis singular values contain a non-finite value"
            )

        roundoff_tolerance = 32.0 * torch.finfo(self.U.dtype).eps
        if bool(
            (singular_values.max() <= 1.0 + roundoff_tolerance).item()
        ):
            return

        projected_singular_values = singular_values.clamp(max=1.0)
        projected = (
            left * projected_singular_values.unsqueeze(0)
        ) @ right_transpose
        if not bool(torch.isfinite(projected).all().item()):
            raise FloatingPointError(
                "DTAMI-C projected basis contains a non-finite value"
            )
        self.U.copy_(projected)

    @torch.no_grad()
    def post_step(self) -> None:
        """Apply Parseval correction and the common basis safety projection."""

        if self.beta:
            updated = (1.0 + self.beta) * self.U - self.beta * (
                (self.U @ self.U.transpose(0, 1)) @ self.U
            )
            self.U.copy_(updated)
        self._project_expansive_basis()

    def time_translation(self, hidden: Tensor, delta_t: Tensor) -> Tensor:
        """Apply U D(delta_t) U^T without materializing dense D matrices."""

        basis_state = hidden @ self.U
        even = basis_state[:, 0::2]
        odd = basis_state[:, 1::2]

        scale = torch.exp(delta_t.unsqueeze(-1) * self.log_radius.unsqueeze(0))
        angle = delta_t.unsqueeze(-1) * self.theta.unsqueeze(0)
        cosine = torch.cos(angle)
        sine = torch.sin(angle)

        translated = torch.empty_like(basis_state)
        translated[:, 0::2] = scale * (cosine * even - sine * odd)
        translated[:, 1::2] = scale * (sine * even + cosine * odd)
        return translated @ self.U.transpose(0, 1)

    def _causal_states(
        self,
        values: Tensor,
        masks: Tensor,
        timestamps: Tensor,
    ) -> Tensor:
        batch_size, sequence_length, _ = values.shape
        hidden = values.new_zeros(batch_size, self.hidden_size)
        states = values.new_zeros(batch_size, sequence_length, self.hidden_size)

        if sequence_length > 1:
            deltas = timestamps[:, 1:] - timestamps[:, :-1]
            if torch.any(deltas < -1e-6):
                raise ValueError(
                    "DTAMI-C requires non-decreasing timestamps."
                )
            deltas = deltas.clamp_min(0)
        else:
            deltas = timestamps.new_zeros(batch_size, 0)

        for step in range(sequence_length):
            if step:
                hidden = self.time_translation(hidden, deltas[:, step - 1])

            observed = masks[:, step].bool().any(dim=-1)
            if torch.any(observed):
                ingestion_input = torch.cat(
                    [values[:, step], masks[:, step]], dim=-1
                )
                hidden_next = self.ingestion(
                    ingestion_input[observed], hidden[observed]
                )
                # Avoid in-place writes into a tensor needed by autograd.
                hidden = hidden.clone()
                hidden[observed] = hidden_next
            states[:, step] = hidden

        return states

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor | None = None,
        x_mask: Tensor | None = None,
        y: Tensor | None = None,
        y_mark: Tensor | None = None,
        y_mask: Tensor | None = None,
        exp_stage: str = "train",
        **_: Any,
    ) -> dict[str, Tensor]:
        if y is None:
            raise ValueError(
                "DTAMI-C forecasting requires target timestamps in y."
            )

        batch_size, context_length, n_features = x.shape
        if n_features != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} features, received {n_features}."
            )
        target_length = y.shape[1]

        if x_mask is None:
            x_mask = torch.ones_like(x)
        if y_mask is None:
            y_mask = torch.ones_like(y)
        if x_mark is None:
            x_mark = torch.linspace(
                0.0, 0.5, context_length, device=x.device, dtype=x.dtype
            ).view(1, context_length, 1).expand(batch_size, -1, -1)
        if y_mark is None:
            y_mark = torch.linspace(
                0.5,
                1.0,
                target_length + 1,
                device=x.device,
                dtype=x.dtype,
            )[1:].view(1, target_length, 1).expand(batch_size, -1, -1)

        context_values = torch.nan_to_num(x) * x_mask
        target_placeholders = torch.zeros_like(y)
        values = torch.cat([context_values, target_placeholders], dim=1)
        masks = torch.cat([x_mask, torch.zeros_like(y_mask)], dim=1)
        timestamps = torch.cat([x_mark[..., 0], y_mark[..., 0]], dim=1)

        states = self._causal_states(values, masks, timestamps)
        prediction = self.output_projection(states[:, -target_length:])
        output = {"pred": prediction, "true": y, "mask": y_mask}
        if exp_stage == "train" and self.beta:
            output["regularization"] = self.parseval_loss()
        return output


__all__ = ["Model"]

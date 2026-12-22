"""Deterministic last-observation baseline for irregular forecasting.

The prediction for each feature is its most recent observed context value,
repeated at every requested forecast position.  Features with no observed
context value fall back to zero.  The implementation deliberately has no
trainable parameters and must therefore be evaluated with ``--is_training 0``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from utils.ExpConfigs import ExpConfigs


class Model(nn.Module):
    """Per-feature last-observation carry-forward."""

    def __init__(self, configs: "ExpConfigs") -> None:
        super().__init__()
        task_name = getattr(configs, "task_name", "short_term_forecast")
        if task_name not in {"short_term_forecast", "long_term_forecast"}:
            raise NotImplementedError(
                "LastObservation supports forecasting tasks only"
            )

        self.features = getattr(configs, "features", "M")
        self.pred_len = (
            getattr(configs, "pred_len_max_irr", None)
            or getattr(configs, "pred_len")
        )

    @staticmethod
    def _last_observed(x: Tensor, x_mask: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, features]")
        if x_mask.shape != x.shape:
            raise ValueError("x_mask must have the same shape as x")
        if x.shape[1] == 0:
            raise ValueError("x must contain at least one context position")

        observed = x_mask > 0
        time_indices = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
        time_indices = time_indices.expand_as(x)
        missing_index = torch.full_like(time_indices, -1)
        last_indices = torch.where(observed, time_indices, missing_index).amax(dim=1)

        gather_indices = last_indices.clamp_min(0).unsqueeze(1)
        last_values = x.gather(dim=1, index=gather_indices).squeeze(1)
        return torch.where(
            last_indices >= 0,
            last_values,
            torch.zeros_like(last_values),
        )

    def forward(
        self,
        x: Tensor,
        x_mask: Tensor | None = None,
        y: Tensor | None = None,
        y_mask: Tensor | None = None,
        **_: object,
    ) -> dict[str, Tensor]:
        if x_mask is None:
            x_mask = torch.ones_like(x)

        prediction_length = y.shape[1] if y is not None else self.pred_len
        if prediction_length <= 0:
            raise ValueError("prediction length must be positive")

        last_values = self._last_observed(x, x_mask)
        pred = last_values.unsqueeze(1).expand(-1, prediction_length, -1).clone()

        if y is None:
            y = torch.zeros(
                x.shape[0],
                prediction_length,
                x.shape[2],
                dtype=x.dtype,
                device=x.device,
            )
        if y_mask is None:
            y_mask = torch.ones_like(y)
        if y.shape != y_mask.shape:
            raise ValueError("y_mask must have the same shape as y")

        if self.features == "MS":
            pred = pred[:, :, -1:]
            y = y[:, :, -1:]
            y_mask = y_mask[:, :, -1:]

        return {
            "pred": pred,
            "true": y,
            "mask": y_mask,
        }

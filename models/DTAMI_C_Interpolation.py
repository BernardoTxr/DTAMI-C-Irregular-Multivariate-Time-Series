"""Interior-gap interpolation with signed DTAMI-C transport in latent space."""

from copy import copy

import torch
from torch import Tensor

from models.DTAMI_C import Model as CausalModel


def _timestamps(times: Tensor) -> Tensor:
    if times.ndim == 3 and times.shape[-1] == 1:
        times = times[..., 0]
    if times.ndim != 2:
        raise ValueError("Supply scalar physical timestamps with shape [batch, length] or [batch, length, 1].")
    return times if times.is_floating_point() else times.double()


class Model(CausalModel):
    """Estimate one state per query from signed transports of both boundary states."""

    def __init__(self, configs):
        if configs.task_name in {"interpolation", "imputation"}:
            configs = copy(configs)
            configs.task_name = "short_term_forecast"
        super().__init__(configs)

    def _boundary(self, values: Tensor, times: Tensor, mask: Tensor | None, *, reverse: bool):
        times = _timestamps(times)
        if values.ndim != 3 or values.shape[-1] != self.input_size or times.shape != values.shape[:2]:
            raise ValueError("Context must have values [batch, length, enc_in] and one timestamp per row.")
        if mask is not None and mask.shape != values.shape:
            raise ValueError("Each observation channel must have a matching mask.")
        valid = torch.isfinite(values)
        if mask is not None:
            valid = valid & mask.bool()
        observed = valid.any(dim=-1)
        if not observed.any(dim=1).all():
            raise ValueError("Each trajectory needs an observation on each side of its gap.")
        if not torch.isfinite(times[observed]).all():
            raise ValueError("Observed timestamps must be finite.")
        # Ignore all-missing rows, including padding, in both timestamp validation and transport.
        prior = torch.cummax(times.masked_fill(~observed, -torch.inf), dim=1).values
        if ((times[:, 1:] < prior[:, :-1]) & observed[:, 1:]).any():
            raise ValueError("Each context must be supplied in chronological order.")

        clean = torch.where(valid, values, 0)
        features = torch.cat((clean, valid.to(values.dtype)), dim=-1)
        hidden = values.new_zeros(values.shape[0], self.hidden_size)
        last_time = times.new_zeros(values.shape[0])
        seen = torch.zeros_like(last_time, dtype=torch.bool)
        indices = range(times.shape[1] - 1, -1, -1) if reverse else range(times.shape[1])
        for step, index in enumerate(indices):
            active = observed[:, index]
            current_time = torch.where(active, times[:, index], last_time)
            if step:
                delta = torch.where(seen, current_time - last_time, 0)
                translated = self.time_translation(hidden, delta)
            else:
                translated = hidden
            updated = self.ingestion(features[:, index], translated)
            hidden = torch.where(active[:, None], updated, hidden)
            last_time = current_time
            seen = seen | active
        return hidden, last_time

    def _at_queries(self, hidden: Tensor, offsets: Tensor) -> Tensor:
        # Every query starts from the same boundary. Inserting a query cannot change any other one.
        batch_size, queries = offsets.shape
        initial = hidden[:, None, :].expand(-1, queries, -1).reshape(-1, self.hidden_size)
        transported = self.time_translation(initial, offsets.reshape(-1))
        return transported.reshape(batch_size, queries, self.hidden_size)

    def interpolate(
        self, left: Tensor, lt: Tensor, right: Tensor, rt: Tensor, qt: Tensor,
        left_mask: Tensor | None = None, right_mask: Tensor | None = None,
        exp_stage: str = "test", return_states: bool = False,
    ) -> dict[str, Tensor]:
        """Accept only the visible contexts and query times. Masks are per observation channel."""
        qt = _timestamps(qt)
        if left.shape[0] != right.shape[0] or left.shape[0] != qt.shape[0]:
            raise ValueError("Contexts and queries must have the same batch size.")
        left_boundary, left_time = self._boundary(left, lt, left_mask, reverse=False)
        right_boundary, right_time = self._boundary(right, rt, right_mask, reverse=True)
        if not torch.all((left_time[:, None] < qt) & (qt < right_time[:, None])):
            raise ValueError("All queries must lie strictly inside the observed gap.")
        left_state = self._at_queries(left_boundary, qt - left_time[:, None])
        right_state = self._at_queries(right_boundary, qt - right_time[:, None])
        state = (left_state + right_state) * 0.5
        result = {"pred": self.output_projection(state)}
        if return_states:
            result.update(left_state=left_state, right_state=right_state, state=state)
        if exp_stage == "train" and self.beta:
            result["regularization"] = self.parseval_loss()
        return result

    forward = interpolate

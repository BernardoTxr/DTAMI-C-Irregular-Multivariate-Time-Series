"""Four estimators for the same masked, two-sided PhysioNet 2012 gaps."""

from types import SimpleNamespace

import torch
from torch import nn

from experiments.p12_interpolation._grafiti import grafiti_class
from models.DTAMI_C_Interpolation import Model as DTAMIInterpolation
from models.mTAN import Model as MTAN


MODELS = ("linear", "dtami_c", "mtan", "grafiti")
DEFAULT_WIDTHS = {"linear": 0, "dtami_c": 64, "mtan": 64, "grafiti": 128}


class LinearInterpolation(nn.Module):
    """Piecewise linear interpolation between same-variable visible observations."""

    def forward(self, x, times, visible, score):
        length = x.size(1)
        rows = torch.arange(length, device=x.device).view(1, -1, 1)
        left = torch.where(visible, rows, -1).cummax(dim=1).values
        right = torch.where(visible, rows, length).flip([1]).cummin(dim=1).values.flip([1])
        if ((left < 0) | (right >= length) | (left == right))[score].any():
            raise ValueError("A scored target must have visible same-variable observations on both sides.")
        left = left.clamp_min(0)
        right = right.clamp_max(length - 1)
        grid = times.unsqueeze(-1).expand_as(x)
        t_left = grid.gather(1, left)
        t_right = grid.gather(1, right)
        weight = (grid - t_left) / torch.where(score, t_right - t_left, 1)
        values = torch.lerp(x.gather(1, left), x.gather(1, right), weight)
        return torch.where(score, values, 0)


def build_model(name, n_features, *, hidden_size=None):
    if name not in MODELS:
        raise ValueError(f"Unknown interpolation method: {name}")
    if name == "linear":
        return LinearInterpolation()
    width = DEFAULT_WIDTHS[name] if hidden_size is None else hidden_size
    config = SimpleNamespace(
        task_name="imputation", enc_in=n_features, dec_in=n_features, d_model=width,
        features="M", pred_len=48, pred_len_max_irr=None, dtami_c_beta=0.5,
        mtan_num_ref_points=8, mtan_alpha=100.0,
        n_layers=4, n_heads=1 if name == "grafiti" else 8, n_classes=2,
    )
    if name == "dtami_c":
        return DTAMIInterpolation(config)
    if name == "mtan":
        return MTAN(config)
    return grafiti_class()(config)


def _packed_rows(rows):
    """Chronological row indices and a validity mask for variable-length contexts."""
    counts = rows.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("Every record needs a left context, a right context, and a query.")
    length = rows.shape[1]
    row = torch.arange(length, device=rows.device).expand_as(rows)
    indices = torch.where(rows, row, length).sort(dim=1).values[:, :int(counts.max())]
    valid = indices < length
    # A padded query must still be interior in the model's strict time checks.
    return torch.where(valid, indices, indices[:, :1]), valid


def _dtami_output(model, batch, x, stage):
    visible, score, times = batch["visible_mask"], batch["score_mask"], batch["times"]
    rows = torch.arange(x.size(1), device=x.device)
    batch_idx = torch.arange(x.size(0), device=x.device)[:, None]

    def context(side):
        indices, valid = _packed_rows(visible.any(dim=-1) & side)
        mask = visible[batch_idx, indices] & valid[..., None]
        return x[batch_idx, indices], times[batch_idx, indices], mask

    left, lt, left_mask = context(rows < batch["gap_start"][:, None])
    right, rt, right_mask = context(rows >= batch["gap_end"][:, None])
    query_idx, query_valid = _packed_rows(score.any(dim=-1))
    output = model.interpolate(left, lt, right, rt, times[batch_idx, query_idx],
                               left_mask, right_mask, exp_stage=stage)
    pred = torch.zeros_like(x)
    pred[batch_idx.expand_as(query_idx)[query_valid], query_idx[query_valid]] = output["pred"][query_valid]
    return pred, output.get("regularization", 0)


def _output(model, batch, *, train):
    visible = batch["visible_mask"]
    score = batch["score_mask"]
    times = batch["times"]
    x = torch.where(visible, batch["x"], 0)
    if isinstance(model, LinearInterpolation):
        return {"pred": model(x, times, visible, score)}
    stage = "train" if train else "test"
    if isinstance(model, DTAMIInterpolation):
        pred, regularization = _dtami_output(model, batch, x, stage)
        return {"pred": pred, "regularization": regularization}
    # GraFITi uses the query locations to construct graph edges; their values
    # are unnecessary even during optimization. mTAN's native loss needs labels.
    y = torch.where(score, batch["target"], 0) if train and isinstance(model, MTAN) else torch.zeros_like(x)
    return model(x=x, x_mark=times[..., None], x_mask=visible.to(x.dtype),
                 y=y, y_mark=times[..., None], y_mask=score.to(x.dtype), exp_stage=stage)


def predict(model, batch):
    """Dense [stay, hour, variable] predictions. Only score_mask entries are scored."""
    return _output(model, batch, train=False)["pred"]


def training_loss(model, batch):
    output = _output(model, batch, train=True)
    if "loss" in output:
        return output["loss"]
    score = batch["score_mask"]
    diff = output["pred"][score] - batch["target"][score]
    return diff.square().mean() + output.get("regularization", 0)


def post_step(model):
    if isinstance(model, DTAMIInterpolation):
        model.post_step()

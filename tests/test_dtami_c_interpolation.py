from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.DTAMI_C import Model as CausalModel
from models.DTAMI_C_Interpolation import Model


def config(width=6):
    return SimpleNamespace(
        task_name="short_term_forecast", enc_in=2, d_model=width,
        pred_len=3, pred_len_max_irr=None, dtami_c_beta=0.5,
    )


def test_known_damped_rotation_reached_from_both_sides():
    class AddMeasurement(nn.Module):
        def forward(self, inputs, hidden):
            return hidden + inputs[:, :2]

    model = Model(config(2)).double()
    model.ingestion = AddMeasurement()
    with torch.no_grad():
        model.U.copy_(torch.eye(2))
        model.theta.fill_(3.)
        model.log_radius.fill_(-0.6)
        model.output_projection.weight.copy_(torch.eye(2))
        model.output_projection.bias.zero_()

    def oscillator(times):
        angle = 3 * times
        return torch.exp(-0.6 * times[..., None]) * torch.stack((angle.cos(), angle.sin()), -1)

    times = torch.tensor([[0.1, 0.3, 0.4, 0.6, 0.8, 1.2]], dtype=torch.double)
    lt, qt, rt = times.split(2, dim=1)
    result = model(oscillator(lt), lt, oscillator(rt), rt, qt, return_states=True)
    # Both visible samples contribute the same physical state at each query after signed transport.
    for key in ["left_state", "right_state", "state", "pred"]:
        torch.testing.assert_close(result[key], 2 * oscillator(qt), atol=1e-12, rtol=1e-12)


def test_decode_once_direct_queries_and_observation_masks():
    torch.manual_seed(2024)
    baseline = CausalModel(config())
    torch.manual_seed(2024)
    model = Model(config())
    assert baseline.state_dict().keys() == model.state_dict().keys()
    for k, v in model.state_dict().items():
        assert torch.equal(v, baseline.state_dict()[k])
    with torch.no_grad():
        model.U.mul_(0.85)  # Chaining query times would now alter predictions.

    left = torch.randn(2, 3, 2)
    right = torch.randn(2, 4, 2)
    lt = torch.tensor([[0., .1, .2], [0., .05, .2]])
    rt = torch.tensor([[.8, .9, 1., 1.1], [.8, .95, 1.01, 1.2]])
    qt = torch.tensor([[.3, .5, .7], [.35, .45, .68]])
    mask = torch.ones_like(right, dtype=torch.bool)
    mask[:, 2, :] = False
    mask[0, 0, 1] = False
    masked_right = right.masked_fill(~mask, float("nan"))
    readout_inputs = []
    hook = model.output_projection.register_forward_pre_hook(
        lambda module, args: readout_inputs.append(args[0])
    )
    out = model.interpolate(left, lt, masked_right, rt, qt, right_mask=mask,
                            exp_stage="train", return_states=True)
    hook.remove()
    assert len(readout_inputs) == 1
    assert readout_inputs[0] is out["state"]
    torch.testing.assert_close(out["state"], (out["left_state"] + out["right_state"]) / 2)
    assert torch.equal(out["regularization"], model.parseval_loss())
    (out["pred"].sum() + out["regularization"]).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())

    changed_missing = right.masked_fill(~mask, 987654.)
    single = model(left, lt[..., None], changed_missing, rt[..., None], qt[:, [1], None], right_mask=mask)
    torch.testing.assert_close(out["pred"][:, [1]], single["pred"])
    retained = [0, 1, 3]
    compressed = model(left, lt, right[:, retained], rt[:, retained], qt, right_mask=mask[:, retained])
    torch.testing.assert_close(out["pred"], compressed["pred"])
    for changed_left, changed_right in [(left + 1, right), (left, right + 1)]:
        other = model(changed_left, lt, changed_right, rt, qt, right_mask=mask)
        assert not torch.allclose(out["pred"], other["pred"])
    with pytest.raises(ValueError, match="strictly inside"):
        model(left, lt, right, rt, lt[:, [-1]])
    with pytest.raises(ValueError, match="observation on each side"):
        model(left, lt, right, rt, qt, right_mask=torch.zeros_like(mask))

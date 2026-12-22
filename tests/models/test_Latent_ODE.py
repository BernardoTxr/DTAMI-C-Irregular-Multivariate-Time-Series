import pytest
import torch
import torch.nn as nn
from torch.distributions import Normal

from layers.Latent_ODE.encoder_decoder import Encoder_z0_RNN
from layers.Latent_ODE.latent_ode import LatentODE


class RepeatInitialState(nn.Module):
    def forward(self, first_point, time_steps_to_predict):
        return first_point.unsqueeze(2).expand(
            -1, -1, len(time_steps_to_predict), -1
        )


def make_model(*, mean_bias=0.0, scale_bias=0.0):
    encoder = Encoder_z0_RNN(
        latent_dim=1,
        input_dim=2,
        lstm_output_size=3,
        use_delta_t=True,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        output = encoder.hiddens_to_z0[-1]
        output.weight.zero_()
        output.bias.copy_(torch.tensor([mean_bias, scale_bias]))

    return LatentODE(
        input_dim=1,
        latent_dim=1,
        encoder_z0=encoder,
        decoder=nn.Identity(),
        diffeq_solver=RepeatInitialState(),
        z0_prior=Normal(torch.tensor([0.0]), torch.tensor([1.0])),
        device=torch.device("cpu"),
        obsrv_std=0.01,
    )


def batch():
    return {
        "tp_to_predict": torch.tensor([1.5, 2.0]),
        "observed_data": torch.zeros(2, 3, 1),
        "observed_tp": torch.tensor([0.0, 0.5, 1.0]),
        "observed_mask": torch.ones(2, 3, 1),
        "data_to_predict": torch.zeros(2, 2, 1),
        "mask_predicted_data": torch.ones(2, 2, 1),
    }


def deterministic_sample(monkeypatch):
    monkeypatch.setattr(
        "layers.Latent_ODE.latent_ode.utils.sample_standard_gaussian",
        lambda mean, _scale: mean,
    )


def test_zero_posterior_scale_is_positive_before_sampling_and_kl(
    monkeypatch,
) -> None:
    deterministic_sample(monkeypatch)
    model = make_model(scale_bias=0.0)
    inputs = batch()

    prediction, info = model.get_reconstruction(
        inputs["tp_to_predict"],
        inputs["observed_data"],
        inputs["observed_tp"],
        mask=inputs["observed_mask"],
    )
    scale = info["first_point"][1]

    assert torch.all(scale == torch.finfo(scale.dtype).eps)
    assert torch.isfinite(prediction).all()

    prediction, loss = model(inputs, n_traj_samples=1, kl_coef=0.0)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("scale_bias", [-0.25, 0.25])
def test_regular_posterior_scale_magnitude_is_unchanged(
    monkeypatch, scale_bias
) -> None:
    deterministic_sample(monkeypatch)
    model = make_model(scale_bias=scale_bias)
    inputs = batch()

    _, info = model.get_reconstruction(
        inputs["tp_to_predict"],
        inputs["observed_data"],
        inputs["observed_tp"],
        mask=inputs["observed_mask"],
    )

    scale = info["first_point"][1]
    assert torch.allclose(
        scale, torch.full_like(scale, 0.25)
    )


@pytest.mark.parametrize(
    ("mean_bias", "scale_bias", "message"),
    [
        (float("inf"), 0.1, "posterior mean"),
        (0.0, float("inf"), "posterior scale"),
    ],
)
def test_non_finite_posterior_is_rejected_before_sampling(
    monkeypatch, mean_bias, scale_bias, message
) -> None:
    deterministic_sample(monkeypatch)
    model = make_model(mean_bias=mean_bias, scale_bias=scale_bias)
    inputs = batch()

    with pytest.raises(FloatingPointError, match=message):
        model.get_reconstruction(
            inputs["tp_to_predict"],
            inputs["observed_data"],
            inputs["observed_tp"],
            mask=inputs["observed_mask"],
        )

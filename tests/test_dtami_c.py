from __future__ import annotations

import importlib.util
import io
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml


MODEL_PATH = Path(__file__).parents[1] / "models" / "DTAMI_C.py"
SPEC = importlib.util.spec_from_file_location("dtami_c", MODEL_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
Model = MODULE.Model


def config(**overrides):
    values = {
        "task_name": "short_term_forecast",
        "enc_in": 3,
        "d_model": 8,
        "pred_len": 2,
        "pred_len_max_irr": None,
        "dtami_c_beta": 0.5,
        "dtami_c_frequency_min": 0.0,
        "dtami_c_frequency_max": 6.0,
        "dtami_c_radius_min": 0.05,
        "dtami_c_radius_max": 1.0,
        "dtami_c_state_path": "causal",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def inputs():
    torch.manual_seed(7)
    x = torch.randn(4, 5, 3)
    x_mark = torch.tensor([0.00, 0.10, 0.25, 0.35, 0.50]).view(1, 5, 1)
    x_mark = x_mark.expand(4, -1, -1)
    x_mask = torch.ones_like(x)
    x_mask[:, 2, 1] = 0
    y = torch.randn(4, 2, 3)
    y_mark = torch.tensor([0.70, 0.90]).view(1, 2, 1).expand(4, -1, -1)
    y_mask = torch.ones_like(y)
    return x, x_mark, x_mask, y, y_mark, y_mask


def test_forecast_shape_and_gradients():
    model = Model(config())
    output = model(
        x=inputs()[0],
        x_mark=inputs()[1],
        x_mask=inputs()[2],
        y=inputs()[3],
        y_mark=inputs()[4],
        y_mask=inputs()[5],
        exp_stage="train",
    )
    assert output["pred"].shape == (4, 2, 3)
    assert torch.isfinite(output["pred"]).all()
    assert output["regularization"].ndim == 0
    diagnostics = model.artifact_metrics()
    assert set(diagnostics) == {
        "basis_orthogonality_error",
        "normalized_composition_defect",
    }
    assert diagnostics["basis_orthogonality_error"] >= 0
    assert math.isfinite(diagnostics["normalized_composition_defect"])
    assert diagnostics["normalized_composition_defect"] >= 0

    loss = ((output["pred"] - output["true"]) ** 2).mean()
    loss = loss + output["regularization"]
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_target_values_are_not_ingested():
    model = Model(config()).eval()
    x, x_mark, x_mask, y, y_mark, y_mask = inputs()
    with torch.no_grad():
        first = model(x, x_mark, x_mask, y, y_mark, y_mask, exp_stage="test")
        second = model(
            x,
            x_mark,
            x_mask,
            y + 1000.0,
            y_mark,
            y_mask,
            exp_stage="test",
        )
    torch.testing.assert_close(first["pred"], second["pred"])


def test_parseval_post_step_reduces_small_basis_error():
    model = Model(config(dtami_c_beta=0.5))
    with torch.no_grad():
        model.U.mul_(1.01)
        identity = torch.eye(model.hidden_size)
        before = torch.linalg.matrix_norm(model.U.T @ model.U - identity)
        model.post_step()
        after = torch.linalg.matrix_norm(model.U.T @ model.U - identity)
    assert after < before


def _set_basis_singular_values(model, singular_values):
    with torch.no_grad():
        model.U.copy_(torch.diag(torch.as_tensor(singular_values)))


def test_beta_zero_projects_only_expansive_singular_values():
    model = Model(config(dtami_c_beta=0.0))
    singular_values = [1.2, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    _set_basis_singular_values(model, singular_values)

    model.post_step()

    projected = torch.linalg.svdvals(model.U)
    torch.testing.assert_close(projected.max(), torch.tensor(1.0))
    torch.testing.assert_close(projected.min(), torch.tensor(0.8))
    assert model.artifact_metrics()["basis_orthogonality_error"] > 0


def test_zero_elapsed_translation_is_nonexpansive_after_projection():
    torch.manual_seed(31)
    model = Model(config(dtami_c_beta=0.0))
    _set_basis_singular_values(
        model, [1.2, 0.8, 1.1, 0.9, 1.05, 0.7, 1.0, 0.6]
    )
    model.post_step()
    hidden = torch.randn(16, model.hidden_size)

    translated = model.time_translation(hidden, torch.zeros(hidden.shape[0]))

    before = torch.linalg.vector_norm(hidden, dim=1)
    after = torch.linalg.vector_norm(translated, dim=1)
    tolerance = 32.0 * torch.finfo(hidden.dtype).eps
    assert torch.all(after <= before * (1.0 + tolerance))


def test_long_zero_elapsed_translation_remains_finite_and_bounded():
    torch.manual_seed(37)
    model = Model(config(dtami_c_beta=0.0))
    _set_basis_singular_values(
        model, [1.2, 0.8, 1.1, 0.9, 1.05, 0.7, 1.0, 0.6]
    )
    model.post_step()
    hidden = torch.randn(4, model.hidden_size)
    initial_norm = torch.linalg.vector_norm(hidden, dim=1)

    for _ in range(287):
        hidden = model.time_translation(
            hidden, torch.zeros(hidden.shape[0])
        )

    final_norm = torch.linalg.vector_norm(hidden, dim=1)
    assert torch.isfinite(hidden).all()
    assert torch.all(final_norm <= initial_norm * 1.001)


def test_beta_still_corrects_subunit_singular_values():
    beta_zero = Model(config(dtami_c_beta=0.0))
    beta_half = Model(config(dtami_c_beta=0.5))
    singular_values = [0.9] * beta_zero.hidden_size
    _set_basis_singular_values(beta_zero, singular_values)
    _set_basis_singular_values(beta_half, singular_values)

    beta_zero.post_step()
    beta_half.post_step()

    zero_singular_values = torch.linalg.svdvals(beta_zero.U)
    half_singular_values = torch.linalg.svdvals(beta_half.U)
    torch.testing.assert_close(
        zero_singular_values, torch.full_like(zero_singular_values, 0.9)
    )
    assert torch.all(half_singular_values > zero_singular_values)
    assert torch.all(half_singular_values < 1.0)
    assert (
        beta_half.artifact_metrics()["basis_orthogonality_error"]
        < beta_zero.artifact_metrics()["basis_orthogonality_error"]
    )


@pytest.mark.parametrize("beta", [0.0, 0.1, 0.5, 1.0])
def test_basis_safety_projection_applies_for_every_beta(beta):
    torch.manual_seed(41)
    model = Model(config(d_model=64, dtami_c_beta=beta))
    left, _ = torch.linalg.qr(torch.randn(64, 64))
    right, _ = torch.linalg.qr(torch.randn(64, 64))
    singular_values = torch.linspace(0.7, 1.2, 64)
    with torch.no_grad():
        model.U.copy_(
            left @ torch.diag(singular_values) @ right.transpose(0, 1)
        )

    model.post_step()

    tolerance = 32.0 * torch.finfo(model.U.dtype).eps
    assert torch.linalg.svdvals(model.U).max() <= 1.0 + tolerance


def test_roundoff_scale_expansion_is_left_unchanged():
    model = Model(config(dtami_c_beta=0.0))
    with torch.no_grad():
        model.U.copy_(
            torch.eye(model.hidden_size, dtype=model.U.dtype)
            * (1.0 + 6.0e-7)
        )
    before = model.U.detach().clone()

    model.post_step()

    assert torch.equal(model.U, before)


def test_nonfinite_basis_fails_explicitly():
    model = Model(config(dtami_c_beta=0.0))
    with torch.no_grad():
        model.U[0, 0] = float("inf")

    with pytest.raises(FloatingPointError, match="basis parameter U"):
        model.post_step()


def test_composition_defect_detects_nonorthogonal_basis():
    model = Model(config())
    before = model.artifact_metrics()["normalized_composition_defect"]
    with torch.no_grad():
        model.U.mul_(1.01)
    after = model.artifact_metrics()["normalized_composition_defect"]

    assert before < 1e-5
    assert after > before


def test_rejects_odd_hidden_width():
    with pytest.raises(ValueError, match="positive even d_model"):
        Model(config(d_model=7))


def test_rejects_nonmonotone_timestamps():
    model = Model(config())
    x, x_mark, x_mask, y, y_mark, y_mask = inputs()
    y_mark = y_mark.clone()
    y_mark[:, 0, 0] = 0.2
    with pytest.raises(ValueError, match="non-decreasing timestamps"):
        model(x, x_mark, x_mask, y, y_mark, y_mask)


def test_block_translation_matches_dense_reference():
    torch.manual_seed(19)
    model = Model(config()).eval()
    hidden = torch.randn(3, model.hidden_size)
    delta_t = torch.tensor([0.0, 0.125, 0.75])

    actual = model.time_translation(hidden, delta_t)
    scale = torch.exp(delta_t[:, None] * model.log_radius[None, :])
    angle = delta_t[:, None] * model.theta[None, :]
    cosine = torch.cos(angle)
    sine = torch.sin(angle)
    dense = torch.zeros(3, model.hidden_size, model.hidden_size)
    for mode in range(model.hidden_size // 2):
        even = 2 * mode
        odd = even + 1
        dense[:, even, even] = scale[:, mode] * cosine[:, mode]
        dense[:, even, odd] = scale[:, mode] * sine[:, mode]
        dense[:, odd, even] = -scale[:, mode] * sine[:, mode]
        dense[:, odd, odd] = scale[:, mode] * cosine[:, mode]

    basis_state = hidden @ model.U
    expected = torch.bmm(basis_state.unsqueeze(1), dense).squeeze(1)
    expected = expected @ model.U.transpose(0, 1)
    torch.testing.assert_close(actual, expected)


def test_checkpoint_reload_and_configuration_roundtrip_are_deterministic():
    original_config = config(
        d_model=10,
        dtami_c_beta=0.1,
        dtami_c_frequency_max=4.0,
    )
    serialized = yaml.safe_dump(vars(original_config), sort_keys=True)
    restored_config = SimpleNamespace(**yaml.safe_load(serialized))

    torch.manual_seed(23)
    model = Model(original_config).eval()
    x, x_mark, x_mask, y, y_mark, y_mask = inputs()
    with torch.no_grad():
        expected = model(
            x=x,
            x_mark=x_mark,
            x_mask=x_mask,
            y=y,
            y_mark=y_mark,
            y_mask=y_mask,
            exp_stage="test",
        )["pred"]

    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    torch.manual_seed(999)
    reloaded = Model(restored_config).eval()
    reloaded.load_state_dict(torch.load(checkpoint, weights_only=True))
    with torch.no_grad():
        actual = reloaded(
            x=x,
            x_mark=x_mark,
            x_mask=x_mask,
            y=y,
            y_mark=y_mark,
            y_mask=y_mask,
            exp_stage="test",
        )["pred"]

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

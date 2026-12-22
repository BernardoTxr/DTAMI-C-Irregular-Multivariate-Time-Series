from types import SimpleNamespace

import pytest
import torch

from models.LastObservation import Model


def make_model(*, features: str = "M", pred_len: int = 2) -> Model:
    return Model(
        SimpleNamespace(
            task_name="short_term_forecast",
            features=features,
            pred_len=pred_len,
            pred_len_max_irr=None,
        )
    )


def test_carries_each_features_latest_observed_value() -> None:
    model = make_model(pred_len=3)
    x = torch.tensor(
        [
            [
                [1.0, 10.0, 100.0],
                [2.0, 20.0, 200.0],
                [3.0, 30.0, 300.0],
                [4.0, 40.0, 400.0],
            ]
        ]
    )
    x_mask = torch.tensor(
        [
            [
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ]
    )

    output = model(x=x, x_mask=x_mask)

    expected = torch.tensor([[[3.0, 20.0, 0.0]]]).expand(1, 3, 3)
    torch.testing.assert_close(output["pred"], expected)


def test_prediction_is_independent_of_target_values() -> None:
    model = make_model()
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    x_mask = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    y_a = torch.full((1, 2, 2), -1000.0)
    y_b = torch.full((1, 2, 2), 1000.0)

    pred_a = model(x=x, x_mask=x_mask, y=y_a)["pred"]
    pred_b = model(x=x, x_mask=x_mask, y=y_b)["pred"]

    torch.testing.assert_close(pred_a, pred_b)
    torch.testing.assert_close(pred_a, torch.tensor([[[1.0, 4.0], [1.0, 4.0]]]))


def test_uses_target_length_and_preserves_metric_tensors() -> None:
    model = make_model(pred_len=99)
    x = torch.tensor([[[2.0], [5.0]]])
    y = torch.tensor([[[10.0], [11.0], [12.0], [13.0]]])
    y_mask = torch.tensor([[[1.0], [0.0], [1.0], [1.0]]])

    output = model(x=x, y=y, y_mask=y_mask)

    assert output["pred"].shape == y.shape
    assert output["true"] is y
    assert output["mask"] is y_mask
    torch.testing.assert_close(output["pred"], torch.full_like(y, 5.0))


def test_ms_mode_returns_only_the_last_feature() -> None:
    model = make_model(features="MS")
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    y = torch.zeros(1, 2, 2)

    output = model(x=x, y=y)

    assert output["pred"].shape == (1, 2, 1)
    torch.testing.assert_close(output["pred"], torch.full((1, 2, 1), 4.0))


def test_model_is_parameter_free_and_rejects_bad_masks() -> None:
    model = make_model()
    assert list(model.parameters()) == []

    with pytest.raises(ValueError, match="same shape"):
        model(x=torch.zeros(1, 2, 3), x_mask=torch.zeros(1, 2, 1))

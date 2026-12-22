import pytest
import torch

from experiments.p12_interpolation.short_gap_design.data import FEATURE_NAMES, TARGET_COLS
from experiments.p12_interpolation.short_gap_design.methods import (
    MODELS, build_model, post_step, predict, training_loss,
)


@pytest.fixture
def batch():
    torch.manual_seed(24)
    start = torch.tensor([8, 24])
    end = start + 2
    hour = torch.arange(48)
    grid = (hour >= start[:, None]) & (hour < end[:, None])
    query = torch.zeros(2, 48, len(FEATURE_NAMES), dtype=torch.bool)
    query[..., TARGET_COLS] = grid[..., None]
    # Give each stay different auxiliary measurements and intact vital endpoints.
    visible = torch.rand(query.shape) < .02
    visible[..., TARGET_COLS] = True
    visible &= ~grid[..., None]
    values = torch.randn(query.shape) / 5
    return dict(x=values.masked_fill(~visible, 0), visible_mask=visible,
                times=(hour.float() / 47).expand(2, -1), gap_start=start, gap_end=end,
                query_mask=query, score_mask=query.clone(), target=values.masked_fill(~query, 0))


def infer(model, batch):
    torch.manual_seed(40)  # paired posterior draws for the mTAN comparisons
    with torch.no_grad():
        return predict(model.eval(), batch)


@pytest.mark.parametrize("name", MODELS)
def test_inference_uses_fixed_requests_without_labels_and_conditions_on_both_sides(name, batch):
    model = build_model(name, len(FEATURE_NAMES), hidden_size=8)
    query = batch["query_mask"]
    assert query.sum((1, 2)).tolist() == [4, 4]
    expected = infer(model, batch)
    assert expected.shape == batch["x"].shape
    assert torch.isfinite(expected[query]).all()
    context = {k: v for k, v in batch.items() if k not in ("target", "score_mask")}
    context["x"] = batch["x"].masked_fill(~batch["visible_mask"], float("nan"))
    torch.testing.assert_close(infer(model, context), expected, atol=0, rtol=0)
    # The score mask can change after prediction without changing any query.
    no_labels = dict(context, target=torch.full_like(expected, float("nan")),
                     score_mask=torch.zeros_like(query))
    torch.testing.assert_close(infer(model, no_labels), expected, atol=0, rtol=0)
    hour = torch.arange(48)
    for side in (hour < batch["gap_start"][:, None], hour >= batch["gap_end"][:, None]):
        altered = batch["x"] + 5 * (side[..., None] & batch["visible_mask"])
        assert (infer(model, dict(context, x=altered))[query] - expected[query]).abs().max() > 1e-6


@pytest.mark.parametrize("name", MODELS)
def test_only_scored_requested_values_enter_loss(name, batch):
    model = build_model(name, len(FEATURE_NAMES), hidden_size=8).train()
    # Withhold one requested value from supervision, and insert a stray score
    # externally. Neither change may let labels through outside their intersection.
    score = batch["score_mask"].clone()
    score[0, 8, TARGET_COLS[0]] = False
    score[0, 8, 0] = True
    supervised = score & batch["query_mask"]

    def loss(labels):
        torch.manual_seed(19)
        return training_loss(model, dict(batch, score_mask=score, target=labels), epoch=4)

    baseline = loss(batch["target"])
    assert torch.isfinite(baseline)
    missing = batch["target"].masked_fill(~supervised, float("nan"))
    torch.testing.assert_close(loss(missing), baseline, rtol=0, atol=0)
    assert loss(missing + supervised * 20) > baseline
    if name != "linear":
        baseline.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)
        post_step(model)


def test_native_mtan_kl_schedule_receives_one_based_epochs(batch):
    model = build_model("mtan", len(FEATURE_NAMES), hidden_size=8).train()
    native_loss = model.reconstruction_loss_fn

    def objective(epoch):
        torch.manual_seed(13)
        return training_loss(model, batch, epoch=epoch).detach()

    initial = objective(1)
    assert native_loss.kl_coef == 0
    torch.testing.assert_close(objective(10), initial, rtol=0, atol=0)
    assert native_loss.kl_coef == 0
    objective(11)
    assert native_loss.kl_coef == pytest.approx(.01)
    assert objective(40) > initial
    assert native_loss.kl_coef == pytest.approx(1 - .99 ** 30)
    with pytest.raises(ValueError, match="one-based"):
        objective(0)

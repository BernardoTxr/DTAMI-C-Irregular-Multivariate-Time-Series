import pytest
import torch

from experiments.p12_interpolation.methods import MODELS, build_model, post_step, predict, training_loss


def example():
    # Two distinct gaps, asymmetric timing, variable-specific missing readings,
    # and a genuine zero endpoint. Values at hidden locations are never inputs.
    times = torch.tensor([[0, .1, .2, .4, .55, .7, 1.],
                          [0, .05, .2, .3, .5, .75, 1.]])
    offsets = torch.tensor([0., .4]).view(2, 1, 1)
    raw = torch.stack((2 * times, -3 * times + 1), dim=-1) + offsets
    start, end = torch.tensor([2, 3]), torch.tensor([5, 5])
    row = torch.arange(7)
    outside = (row < start[:, None]) | (row >= end[:, None])
    visible = outside[..., None].expand_as(raw).clone()
    visible[0, 1, 0] = False
    visible[1, 2, :] = False
    visible[1, 5, 1] = False
    score = (~outside)[..., None].expand_as(raw).clone()
    score[0, 2, 1] = False
    score[1, 3, 0] = False
    return dict(x=torch.where(visible, raw, 0), visible_mask=visible, target=torch.where(score, raw, 0),
                score_mask=score, times=times, gap_start=start, gap_end=end)


def seeded_prediction(model, batch):
    torch.manual_seed(101)
    with torch.no_grad():
        return predict(model.eval(), batch)


@pytest.mark.parametrize("name", MODELS)
def test_label_hiding_and_two_sided_conditioning(name):
    torch.manual_seed(55)
    model = build_model(name, 2, hidden_size=8)
    batch = example()
    score = batch["score_mask"]
    first = seeded_prediction(model, batch)
    assert first.shape == batch["x"].shape
    assert torch.isfinite(first[score]).all()

    poisoned = dict(batch, x=batch["x"].masked_fill(~batch["visible_mask"], float("nan")),
                    target=torch.full_like(batch["target"], float("nan")))
    torch.testing.assert_close(first[score], seeded_prediction(model, poisoned)[score], rtol=0, atol=0)
    # Restrict the change to one side at a time; reset mTAN's posterior noise.
    row = torch.arange(7)
    for side in (row < batch["gap_start"][:, None], row >= batch["gap_end"][:, None]):
        updated = dict(batch, x=batch["x"] + 20 * (batch["visible_mask"] & side[..., None]))
        assert (first[score] - seeded_prediction(model, updated)[score]).abs().max() > 1e-6

    if name == "linear":
        torch.testing.assert_close(first[score], batch["target"][score])
    else:
        model.train()
        torch.manual_seed(23)
        loss = training_loss(model, batch)
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)
        post_step(model)


@pytest.mark.parametrize("name", ["linear", "dtami_c", "grafiti"])
def test_query_alignment_with_variable_batch_padding(name):
    torch.manual_seed(55)
    model = build_model(name, 2, hidden_size=8)
    batch = example()
    combined = seeded_prediction(model, batch)
    for index in range(2):
        single = {k: v[index:index + 1] for k, v in batch.items()}
        score = single["score_mask"]
        torch.testing.assert_close(combined[index:index + 1][score],
                                   seeded_prediction(model, single)[score], atol=2e-6, rtol=1e-5)


def test_linear_rejects_a_target_without_a_right_endpoint():
    batch = example()
    batch["visible_mask"][0, 5:, 0] = False
    with pytest.raises(ValueError, match="both sides"):
        predict(build_model("linear", 2), batch)


@pytest.mark.parametrize("name", ["dtami_c", "mtan", "grafiti"])
def test_only_scored_values_affect_training_objective(name):
    torch.manual_seed(55)
    model = build_model(name, 2, hidden_size=8).train()
    batch = example()

    def loss_with(labels):
        torch.manual_seed(42)
        return training_loss(model, dict(batch, target=labels)).detach()

    labels, score = batch["target"], batch["score_mask"]
    original = loss_with(labels)
    poisoned = labels.masked_fill(~score, float("nan"))
    torch.testing.assert_close(original, loss_with(poisoned), atol=0, rtol=0)
    assert loss_with(labels + 50 * score) > original

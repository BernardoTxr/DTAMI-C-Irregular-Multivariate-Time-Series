"""Short-gap native-unit scoring and deterministic recovery after a checkpoint."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.p12_interpolation.short_gap_design import run


class Examples(torch.utils.data.Dataset):
    def __init__(self):
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return 3

    def __getitem__(self, stay):
        shape = (8, len(run.archive_data.FEATURE_NAMES))
        score = torch.zeros(shape, dtype=torch.bool)
        start = 2 + (self.epoch + stay) % 2
        score[start:start+2, run.COLS] = True
        x = torch.zeros(shape)
        target = torch.full(shape, float(stay))
        return dict(x=x, target=target, gap_start=start, gap_end=start+2, stay_id=stay,
                    score_mask=score)


def test_native_error_metrics_and_predicted_change_use_the_same_two_hours():
    cpu = next(iter(run.common.loader(Examples(), 1)))
    start = int(cpu["gap_start"][0])
    pred = cpu["target"].clone()
    pred[0, start:start+2, run.COLS[0]] += torch.tensor([1., -1.])
    pred[0, start:start+2, run.COLS[1]] += 2.
    scales = np.array([10., 0.5])
    errors, changes = run.losses(cpu, pred, scales)
    np.testing.assert_allclose(errors, [[10, 1, 2.5, 20, 0]])
    np.testing.assert_allclose(changes, [[20, 0, 0, 0]])
    cpu["score_mask"][0, start, 0] = True
    with pytest.raises(ValueError, match="precisely two HR"):
        run.losses(cpu, pred, scales)


def test_stochastic_training_resumes_at_the_next_mask_epoch(tmp_path, monkeypatch):
    args = SimpleNamespace(learning_rate=0.01, batch_size=2, max_epochs=3, patience=2)
    device, scales = torch.device("cpu"), np.ones(2)

    def fresh():
        run.common.seed_all(2024)
        return torch.nn.Linear(1, 1)

    def random_loss(model, batch, *, epoch):
        x = torch.randn(len(batch["target"]), 1) + np.random.rand() + run.random.random()
        return (model(x) - batch["gap_start"][:, None] / epoch).square().mean()

    def predict(model, batch):
        draws = torch.randn(len(batch["x"]), 1)
        return model(draws)[:, :, None].expand_as(batch["x"])

    monkeypatch.setattr(run.methods, "training_loss", random_loss)
    monkeypatch.setattr(run.methods, "predict", predict)
    monkeypatch.setattr(run.methods, "post_step", lambda model: None)
    splits = {name: Examples() for name in ("train", "validation")}
    expected_path, restore_path = tmp_path / "expected", tmp_path / "restored"
    expected_path.mkdir()
    restore_path.mkdir()
    expected = run.fit(fresh(), splits, args, device, scales, 2024, expected_path, "digest")
    original_save = run.common.save_weights

    def stop_after_checkpoint(path, payload):
        original_save(path, payload)
        if path.name == "training.pt":
            raise InterruptedError

    with monkeypatch.context() as transient:
        transient.setattr(run.common, "save_weights", stop_after_checkpoint)
        with pytest.raises(InterruptedError):
            run.fit(fresh(), splits, args, device, scales, 2024, restore_path, "digest")
    with pytest.raises(ValueError, match="protocol"):
        run.fit(fresh(), splits, args, device, scales, 2024, restore_path, "other")
    got = run.fit(fresh(), splits, args, device, scales, 2024, restore_path, "digest")
    for key in ("best_epoch", "validation_history", "validation_change", "validation_metrics"):
        assert expected[key] == got[key]
    first = torch.load(expected_path / "training.pt", weights_only=True)
    resumed = torch.load(restore_path / "training.pt", weights_only=True)
    for name in first["model"]:
        torch.testing.assert_close(first["model"][name], resumed["model"][name], rtol=0, atol=0)


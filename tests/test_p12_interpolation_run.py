"""Regression tests for cell-weighted evaluation and interrupted P12 fits."""
from types import SimpleNamespace

import pytest
import torch

from experiments.p12_interpolation import run


def test_weights_observations_and_reports_unique_stays(monkeypatch):
    def row(stay, values):
        y = torch.zeros(3, 1)
        y[:len(values), 0] = torch.tensor(values)
        return dict(target=y, score_mask=y.bool(), gap_hours=2, stay_id=stay)

    monkeypatch.setattr(run.methods, "predict", lambda model, batch: torch.zeros_like(batch["target"]))
    dataset = [row(3, [1.]), row(4, [3., 3., 3.])]
    result = run.evaluate(torch.nn.Identity(), dataset, SimpleNamespace(batch_size=1),
                          torch.device("cpu"), seed=0)
    assert result["by_gap"]["2"] == dict(eligible_stays=2, observed_targets=4, mse=7., mae=2.5)
    assert result["by_gap"]["4"]["mse"] is None
    assert result["pooled_mse"] == 7.
    assert result["peak_inference_mib"] is None


def example(width):
    times = torch.linspace(0, 1, 12)
    values = torch.stack((torch.sin(2 * times), torch.cos(times)), -1)
    visible = torch.ones_like(values, dtype=torch.bool)
    visible[1:1+width] = False
    return dict(x=values * visible, times=times, visible_mask=visible, target=values * ~visible,
                score_mask=~visible, gap_start=1, gap_end=1+width, gap_hours=width, stay_id=12)


def test_resuming_an_epoch_checkpoint_reproduces_the_uninterrupted_fit(tmp_path, monkeypatch):
    cpu = torch.device("cpu")
    args = SimpleNamespace(learning_rate=0.001, max_epochs=2, patience=2, batch_size=3)
    splits = {name: [example(gap) for gap in run.GAPS] for name in ("train", "validation")}

    def fresh_model():
        run.seed_all(1234)
        return run.methods.build_model("dtami_c", 2, hidden_size=4)

    control = tmp_path / "control"
    interrupted = tmp_path / "interrupted"
    control.mkdir()
    interrupted.mkdir()
    first = fresh_model()
    expected = run.fit(first, splits, args, cpu, 1234, control)
    save = run.save_weights

    def stop_after_checkpoint(path, payload):
        save(path, payload)
        if path.name == "training.pt":
            raise InterruptedError

    with monkeypatch.context() as transient:
        transient.setattr(run, "save_weights", stop_after_checkpoint)
        with pytest.raises(InterruptedError):
            run.fit(fresh_model(), splits, args, cpu, 1234, interrupted)
    restored = fresh_model()
    actual = run.fit(restored, splits, args, cpu, 1234, interrupted)
    assert actual == expected
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)


def test_publication_summary_waits_for_all_five_designated_seeds(tmp_path):
    def save(name, seed, value):
        folder = tmp_path / "fits" / name / str(seed)
        folder.mkdir(parents=True)
        gaps = {str(g): dict(eligible_stays=1, observed_targets=2, mse=value, mae=value)
                for g in run.GAPS}
        run.write_json(folder / "fit.json", dict(name=name, seed=seed, by_gap=gaps,
                       trainable_parameters=int(name != "linear"),
                       peak_training_mib=None, peak_inference_mib=None,
                       inference_ms_per_window=1.))

    save("linear", None, 2.)
    save("dtami_c", run.SEEDS[0], 0.)
    save("dtami_c", 99, 123.)
    manifest = dict(protocol="publication")
    run.aggregate(tmp_path, manifest)
    partial = run.read_json(tmp_path / "summary.json")
    assert [row["name"] for row in partial["methods"]] == ["linear"]
    assert partial["pending"] == {"dtami_c": [run.SEEDS[0]]}
    for i, seed in enumerate(run.SEEDS[1:], 1):
        save("dtami_c", seed, float(i))
    run.aggregate(tmp_path, manifest)
    result = run.read_json(tmp_path / "summary.json")
    by_name = {row["name"]: row for row in result["methods"]}
    assert result["pending"] == {}
    assert by_name["dtami_c"]["complete"] is True
    assert by_name["dtami_c"]["by_gap"]["2"]["mse"] == dict(n=5, mean=2., sd=pytest.approx(2.5**0.5))

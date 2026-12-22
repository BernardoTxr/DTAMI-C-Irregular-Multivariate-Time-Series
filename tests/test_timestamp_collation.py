from __future__ import annotations

from types import SimpleNamespace

import torch

from data.dependencies.HumanActivity.HumanActivity import Activity_time_chunk
from data.dependencies.tsdm.PyOmniTS.tsdmDataset import collate_fn


def _sample(config, sample_id, x_mark, y_mark):
    x = torch.tensor(x_mark).unsqueeze(-1).repeat(1, 2)
    y = torch.tensor(y_mark).unsqueeze(-1).repeat(1, 2)
    return {
        "x": x,
        "x_mark": torch.tensor(x_mark),
        "x_mask": torch.ones_like(x),
        "y": y,
        "y_mark": torch.tensor(y_mark),
        "y_mask": torch.ones_like(y),
        "sample_ID": sample_id,
        "_configs": config,
        "_L_TOTAL": config.seq_len + config.pred_len,
    }


def test_collate_padding_preserves_prefix_and_strict_chronology():
    config = SimpleNamespace(
        seq_len_max_irr=4,
        pred_len_max_irr=3,
        task_name="short_term_forecast",
        missing_rate=0.0,
        seq_len=3,
        pred_len=1,
    )
    batch = [
        _sample(config, 0, [0.0, 0.5], [0.8, 0.99969184]),
        _sample(config, 1, [0.05, 0.2, 0.6, 0.7], [0.8, 0.9, 0.95]),
    ]

    collated = collate_fn(batch)
    torch.testing.assert_close(
        collated["x_mark"][0, :2, 0], torch.tensor([0.0, 0.5])
    )
    torch.testing.assert_close(
        collated["y_mark"][0, :2, 0], torch.tensor([0.8, 0.99969184])
    )
    for row in range(2):
        timeline = torch.cat(
            [collated["x_mark"][row, :, 0], collated["y_mark"][row, :, 0]]
        )
        assert torch.all(timeline[1:] > timeline[:-1])


def test_human_activity_chunk_sorts_aligned_values_and_masks():
    timestamps = torch.tensor([0.0, 2000.0, 1000.0, 3100.0])
    values = timestamps.unsqueeze(-1)
    masks = torch.tensor([[1.0], [0.0], [1.0], [1.0]])

    chunks = Activity_time_chunk(
        [("A-record", timestamps, values, masks)],
        history=3000,
        pred_window=300,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    torch.testing.assert_close(
        chunk["x"][:, 0], torch.tensor([0.0, 1000.0, 2000.0])
    )
    torch.testing.assert_close(
        chunk["x_mask"][:, 0], torch.tensor([1.0, 1.0, 0.0])
    )
    assert torch.all(chunk["x_mark"][1:] > chunk["x_mark"][:-1])
    assert chunk["y"][0, 0] == 3100.0

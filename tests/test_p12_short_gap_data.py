import io

import numpy as np
import pytest

from experiments.p12_interpolation.short_gap_design.data import (
    FEATURE_NAMES, GAP, HOURS, TARGET_COLS, GapDataset, eligible_starts, hourly_values,
)


def test_native_hourly_values_preserve_first_last_and_drop_static_weight():
    raw = io.BytesIO(
        b"Time,Parameter,Value\n00:00,Weight,10\n00:04,Weight,40\n00:30,HR,-1\n"
        b"00:45,HR,80\n00:52,HR,90\n01:00,HR,61\n01:10,HR,inf\n"
        b"46:59,Temp,36\n47:59,Temp,38\n48:00,Temp,44\n"
    )
    values = hourly_values(raw)
    assert values[0, FEATURE_NAMES.index("Weight")] == 40
    np.testing.assert_array_equal(values[:2, TARGET_COLS[0]], [85, 61])
    np.testing.assert_array_equal(values[-2:, TARGET_COLS[1]], [36, 38])
    assert np.isfinite(values).sum() == 5


def test_each_target_requires_complete_gap_endpoints_and_four_measurements_each_side():
    seen = np.zeros((HOURS, len(FEATURE_NAMES)), dtype=bool)
    # candidate gap [6, 8), with precisely four sampled hours in each six-hour flank
    seen[[1, 2, 4, 5, 6, 7, 8, 9, 10, 12], :] = True
    assert 6 in eligible_starts(seen)
    for hour in [1, 5, 6, 7, 8, 12]:
        for col in TARGET_COLS:
            removed = seen.copy()
            removed[hour, col] = False
            assert 6 not in eligible_starts(removed)


def test_paired_grid_masks_and_one_gap_per_patient_per_epoch():
    seen = np.ones((3, HOURS, len(FEATURE_NAMES)), dtype=bool)
    seen[1] = False
    values = np.full(seen.shape, 3.0, dtype=np.float32)
    ids = np.array([132000, 132001, 132002])
    train = GapDataset(values, seen, ids, range(3), 2026, training=True)
    fixed = GapDataset(values, seen, ids, range(3), 2026, training=False)
    initial = fixed.examples.copy()
    for epoch in [1, 2, 3, 1]:
        train.set_epoch(epoch)
        fixed.set_epoch(epoch)
        np.testing.assert_array_equal(fixed.examples, initial)
        assert len(train) == len(fixed) == 2
        for index, stay in enumerate([0, 2]):
            starts = eligible_starts(seen[stay])
            rn = int(ids[stay])
            choose = lambda entropy: np.random.Generator(np.random.PCG64(entropy)).choice(starts)
            assert fixed[index]["gap_start"] == choose([2026, rn])
            item = train[index]
            a, b = item["gap_start"], item["gap_end"]
            assert item["stay_id"] == stay and b - a == GAP
            assert a == choose([2026, rn, epoch])
            assert not item["x"][a:b].any() and not item["visible_mask"][a:b].any()
            assert item["visible_mask"].sum() == (HOURS - GAP) * len(FEATURE_NAMES)
            assert item["query_mask"].sum() == 4 and item["query_mask"][a:b, TARGET_COLS].all()
            assert (item["score_mask"] == item["query_mask"]).all()
            assert (item["target"][item["score_mask"]] == 3).all()
            assert not item["target"][~item["score_mask"]].any()
    with pytest.raises(ValueError):
        train.set_epoch(0)

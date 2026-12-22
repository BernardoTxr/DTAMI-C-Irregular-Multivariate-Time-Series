"""Checks for the measured-label, two-sided P12 gap protocol."""
import numpy as np
import pandas as pd
import pytest
import torch

from experiments.p12_interpolation.data import (
    DEFAULT_DATA, FEATURE_NAMES, GAP_HOURS, HOURS, TARGET_NAMES,
    _cohort_from_series, collate_fn, load_cohort,
)


def series():
    # Keep every context variable observed and make the target geometry irregular.
    ids = np.repeat(np.arange(20)[::-1], HOURS)
    time = np.tile(np.arange(HOURS), 20)
    frame = pd.DataFrame({name: ids + 2.0 * time for name in FEATURE_NAMES})
    frame["RecordID"], frame["Time"], frame["MechVent"] = ids, time, 1
    frame.loc[~frame.Time.isin([4, 11, 12, 24, 40]), "HR"] = np.nan
    frame.loc[~frame.Time.isin([2, 20, 42]), "MAP"] = np.nan
    frame.loc[~frame.Time.isin([0, 23]), "RespRate"] = np.nan  # never has two anchors
    frame["Temp"] = -1.0  # invalid entries must disappear
    frame.loc[frame.Time == 0, "Temp"] = 37
    frame.loc[frame.Time != 4, "SaO2"] = np.nan
    return frame


def test_same_channel_bracketing_and_original_values():
    frame = series()
    cohort = _cohort_from_series(frame, 2026, {})
    first_id = frame.RecordID.iloc[0]
    split = cohort.splits["train"]
    encounters = set()
    for sample in split:
        s, e = sample["gap_start"], sample["gap_end"]
        assert 0 < s < e < HOURS
        key = sample["stay_id"], sample["gap_hours"]
        assert key not in encounters
        encounters.add(key)
        stay_id = key[0]
        source = frame.loc[frame.RecordID == first_id - stay_id].set_index("Time")
        x, y = sample["x"], sample["target"]
        visible, score = sample["visible_mask"], sample["score_mask"]
        assert not visible[s:e].any() and not (visible & score).any()
        assert torch.all(x[~visible] == 0) and torch.all(y[~score] == 0)
        assert score.any()
        for c, name in enumerate(FEATURE_NAMES):
            values = source[name]
            finite = values.notna().to_numpy() & values.ge(0).to_numpy()
            expected_visible = finite.copy()
            expected_visible[s:e] = False
            np.testing.assert_array_equal(visible[:, c], expected_visible)
            expected = np.zeros(HOURS, dtype=bool)
            if name in TARGET_NAMES and finite[:s].any() and finite[e:].any():
                expected[s:e] = finite[s:e]
            np.testing.assert_array_equal(score[:, c], expected)
            if expected.any():
                stat = cohort.provenance["scaling"][name]
                z = (values.to_numpy()[expected] - stat["mean"]) / stat["scale"]
                np.testing.assert_allclose(y[expected, c], z, atol=1e-6)
    assert len(encounters) == 3 * len(set(split.examples[:, 0]))


def test_measurement_magnitude_and_holdout_do_not_select_masks_or_scaler():
    frame = series()
    a = _cohort_from_series(frame, 21, {})
    record_order = frame.RecordID.unique()
    train_count = a.provenance["splits"]["train"]["stays"]
    holdout = frame.RecordID.isin(record_order[train_count:])
    changed = frame.copy()
    changed.loc[holdout, ["HR", "MAP"]] *= 10000
    b = _cohort_from_series(changed, 21, {})
    assert a.provenance["scaling"] == b.provenance["scaling"]
    assert a.provenance["splits"] == b.provenance["splits"]
    for k in a.splits:
        np.testing.assert_array_equal(a.splits[k].examples, b.splits[k].examples)
    a_train = a.splits["train"]
    np.testing.assert_array_equal(a_train[2]["x"], b.splits["train"][2]["x"])
    assert a.splits["test"][0]["target"].abs().max() < b.splits["test"][0]["target"].abs().max()
    assert a.provenance["splits"]["train"]["gap_sha256"] != (
        _cohort_from_series(frame, 22, {}).provenance["splits"]["train"]["gap_sha256"]
    )


@pytest.mark.skipif(not (DEFAULT_DATA / "processed").is_dir(), reason="P12 archives unavailable")
def test_retained_archives_match_split_and_reported_test_coverage():
    cohort = load_cohort()
    expected = {"train": (9703, 9571, 9570, 9566), "validation": (1079, 1064, 1064, 1064),
                "test": (1199, 1183, 1183, 1183)}
    for name, (total, *eligible) in expected.items():
        stats = cohort.provenance["splits"][name]
        assert stats["stays"] == total
        assert [stats["by_gap_hours"][str(h)]["eligible_stays"] for h in GAP_HOURS] == eligible
    test = cohort.splits["test"]
    assert set(test.examples[:, 0]).isdisjoint(cohort.splits["train"].examples[:, 0])
    count = {h: 0 for h in GAP_HOURS}
    for sample in test:
        count[sample["gap_hours"]] += int(sample["score_mask"].sum())
    assert count == {2: 4745, 4: 9430, 8: 18410}
    batch = collate_fn([test[0], test[-1]])
    assert batch["x"].shape == (2, HOURS, 36)
    assert batch["times"][0, -1].item() == 1.
    assert batch["score_mask"].dtype == torch.bool

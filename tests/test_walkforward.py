"""Anti-leakage tests for the Paris-day-aligned walk-forward splits (offline)."""

import numpy as np
import pandas as pd
import pytest

from hexaload.backtest.walkforward import Split, walk_forward_splits

PARIS = "Europe/Paris"


def hourly(n: int, start: str = "2023-01-01") -> pd.Series:
    idx = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    return pd.Series(np.arange(n, dtype=float), index=idx)


def test_splits_are_leakage_free_and_ordered() -> None:
    y = hourly(24 * 400)
    splits = walk_forward_splits(
        y,
        start="2023-01-01",
        end="2023-12-01",
        horizon=24,
        window_length=24 * 100,
        step_length=24 * 10,
    )
    assert len(splits) > 1
    starts = [s.test_start for s in splits]
    assert starts == sorted(starts)
    for s in splits:
        assert len(s.test) == 24
        assert (s.train < s.test.min()).all()  # no future in train
        # test block = 24 consecutive hourly steps from 00:00 Paris
        assert (s.test[1:] - s.test[:-1] == pd.Timedelta(hours=1)).all()
        assert s.test[0].tz_convert(PARIS).hour == 0
        # train ~window_length (the first fold can be a few hours short: the
        # block starts at the first Paris midnight after start+window_length)
        assert len(s.train) >= 24 * 100 - 24
        assert len(s.train) <= 24 * 100
        assert (s.test >= pd.Timestamp("2023-01-01", tz="UTC")).all()
        assert (s.test < pd.Timestamp("2023-12-02", tz="UTC")).all()


def test_test_block_is_one_paris_day() -> None:
    """h=24: the test block is exactly the wall hours of one Paris day."""
    y = hourly(24 * 400)
    splits = walk_forward_splits(
        y,
        start="2023-01-01",
        end="2023-12-01",
        horizon=24,
        window_length=24 * 100,
        step_length=24 * 30,
    )
    for s in splits:
        paris_dates = {t.tz_convert(PARIS).date() for t in s.test}
        assert len(paris_dates) == 1  # a single Paris day (non-DST folds here)
        assert s.label == str(s.test[0].tz_convert(PARIS).date())


def test_holes_do_not_drift_the_geometry() -> None:
    """Missing timestamps must not shift fold boundaries (positional splits did)."""
    y = hourly(24 * 400)
    holed = y.drop(y.index[24 * 250 : 24 * 250 + 2])  # 2 missing hours mid-series
    clean = walk_forward_splits(
        y,
        start="2023-01-01",
        end="2023-12-01",
        horizon=24,
        window_length=24 * 100,
        step_length=24 * 30,
    )
    holed_splits = walk_forward_splits(
        holed,
        start="2023-01-01",
        end="2023-12-01",
        horizon=24,
        window_length=24 * 100,
        step_length=24 * 30,
    )
    assert [s.label for s in holed_splits] == [s.label for s in clean]
    for s in holed_splits:
        assert s.test[0].tz_convert(PARIS).hour == 0  # still 00:00 Paris


def test_expanding_window_grows() -> None:
    y = hourly(24 * 400)
    splits = walk_forward_splits(
        y,
        start="2023-01-01",
        end="2023-12-01",
        horizon=24,
        window_length=24 * 50,
        step_length=24 * 20,
        expanding=True,
    )
    lengths = [len(s.train) for s in splits]
    assert lengths == sorted(lengths)
    assert lengths[0] >= 24 * 50 - 24  # ~window_length (Paris-midnight alignment)
    assert lengths[-1] > lengths[0]
    for s in splits:
        assert (s.train < s.test.min()).all()


def test_sliding_window_constant_length() -> None:
    y = hourly(24 * 400)
    splits = walk_forward_splits(
        y,
        start="2023-01-01",
        end="2023-12-01",
        horizon=24,
        window_length=24 * 100,
        step_length=24 * 30,
    )
    lengths = {len(s.train) for s in splits}
    assert max(lengths) == 24 * 100
    assert min(lengths) >= 24 * 100 - 24  # first fold only (midnight alignment)


def test_step_must_be_multiple_of_24() -> None:
    y = hourly(24 * 400)
    with pytest.raises(ValueError, match="multiple of 24"):
        walk_forward_splits(
            y,
            start="2023-01-01",
            end="2023-12-01",
            horizon=24,
            window_length=24 * 100,
            step_length=25,
        )


def test_not_enough_data_raises() -> None:
    y = hourly(200)
    with pytest.raises(ValueError, match="not enough data"):
        walk_forward_splits(
            y,
            start="2023-01-01",
            end="2023-01-09",
            horizon=24,
            window_length=192,
            step_length=24,
        )


def test_invalid_horizon_raises() -> None:
    y = hourly(24 * 30)
    with pytest.raises(ValueError, match="horizon"):
        walk_forward_splits(
            y,
            start="2023-01-01",
            end="2023-01-31",
            horizon=0,
            window_length=24,
            step_length=24,
        )


def test_split_label_is_paris_day() -> None:
    s = Split(
        train=pd.DatetimeIndex([pd.Timestamp("2026-01-19 22:00", tz="UTC")]),
        test=pd.DatetimeIndex([pd.Timestamp("2026-01-19 23:00", tz="UTC")]),
    )
    # 23:00 UTC = 00:00 Paris the next day -> label is the Paris day
    assert s.label == "2026-01-20"

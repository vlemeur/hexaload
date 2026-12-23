"""Feature-table assembly + end-to-end no-leakage tests (offline)."""

from pathlib import Path

import pandas as pd
import pytest

from hexaload.features import (
    CAL_COLUMNS,
    CYC_COLUMNS,
    assert_horizon_safe,
    build_feature_table,
)


def test_build_full_table_shape_and_manifest(
    hourly_idx: pd.DatetimeIndex,
    school_csv: Path,
    wx_national: pd.DataFrame,
    y_load: pd.Series,
) -> None:
    X, manifest = build_feature_table(
        hourly_idx, school_csv=school_csv, wx=wx_national, y=y_load
    )
    assert X.index.equals(hourly_idx)
    assert set(CAL_COLUMNS) | set(CYC_COLUMNS) <= set(X.columns)
    assert any(c.startswith("wx_") for c in X.columns)
    assert any(c.startswith("lag_") for c in X.columns)
    # non-lags blocks never read the target; their delays may be > 0 (archived
    # forecast lags read the run issued at t-k) and are masked by apply_as_of
    assert all(not m["reads_target"] for m in manifest.values() if m["block"] != "lags")
    assert all(
        m["delay_h"] >= 24 and m["reads_target"]
        for m in manifest.values()
        if m["block"] == "lags"
    )
    assert_horizon_safe(manifest, horizon=24)


def test_missing_inputs_raise(
    hourly_idx: pd.DatetimeIndex, school_csv: Path, wx_national: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="requires wx"):
        build_feature_table(hourly_idx, school_csv=school_csv)
    with pytest.raises(ValueError, match="requires y"):
        build_feature_table(hourly_idx, school_csv=school_csv, wx=wx_national)


def test_as_of_masks_by_delay(
    hourly_idx: pd.DatetimeIndex,
    school_csv: Path,
    wx_national: pd.DataFrame,
    y_load: pd.Series,
) -> None:
    X_full, manifest = build_feature_table(
        hourly_idx, school_csv=school_csv, wx=wx_national, y=y_load
    )
    as_of = hourly_idx[24 * 20]
    X, _ = build_feature_table(
        hourly_idx, as_of=as_of, school_csv=school_csv, wx=wx_national, y=y_load
    )
    # exogenous columns (reads_target=False): known in advance, available on
    # the WHOLE horizon including the test block (past the 24h lag warm-up)
    det = [c for c, m in manifest.items() if not m["reads_target"]]
    warm = hourly_idx[24]
    assert X.loc[warm:, det].notna().all().all()
    # target-reading columns are masked beyond their availability
    load = [c for c, m in manifest.items() if m["reads_target"]]
    assert X["lag_load_24h"].loc[as_of + pd.Timedelta(hours=25) :,].isna().all()
    assert load
    # lag_load_24h (delay 24): known up to as_of + 24h (after its 24h warm-up)
    warm = hourly_idx[24]
    assert X["lag_load_24h"].loc[warm : as_of + pd.Timedelta(hours=24)].notna().all()
    assert X["lag_load_24h"].loc[as_of + pd.Timedelta(hours=25) :].isna().all()
    pd.testing.assert_frame_equal(
        X.loc[:as_of, det], X_full.loc[:as_of, det], check_dtype=False
    )


def test_future_perturbation_no_leak_end_to_end(
    hourly_idx: pd.DatetimeIndex,
    school_csv: Path,
    wx_national: pd.DataFrame,
    y_load: pd.Series,
) -> None:
    """Overwriting the target after as_of changes nothing in the masked table."""
    as_of = hourly_idx[24 * 30]
    y_future = y_load.copy()
    y_future.loc[as_of + pd.Timedelta(hours=1) :] = 1e9
    base, _ = build_feature_table(
        hourly_idx, as_of=as_of, school_csv=school_csv, wx=wx_national, y=y_load
    )
    pert, _ = build_feature_table(
        hourly_idx, as_of=as_of, school_csv=school_csv, wx=wx_national, y=y_future
    )
    pd.testing.assert_frame_equal(base, pert, check_dtype=False)


def test_truncation_no_leakage_end_to_end(
    hourly_idx: pd.DatetimeIndex,
    school_csv: Path,
    wx_national: pd.DataFrame,
    y_load: pd.Series,
) -> None:
    """build(idx[:T], as_of=T) equals build(idx_full) on t <= T for the
    pointwise delay-0 columns (calendar/cyclic). Windowed aggregates (day
    min/max, rolling) legitimately differ at the truncated border — in the
    real backtest the table is built once over the full period and masked
    with as_of, never truncated."""
    X_full, _ = build_feature_table(
        hourly_idx, school_csv=school_csv, wx=wx_national, y=y_load
    )
    T = hourly_idx[24 * 20]
    k = hourly_idx.get_loc(T)
    X_part, _ = build_feature_table(
        hourly_idx[: k + 1],
        as_of=T,
        school_csv=school_csv,
        wx=wx_national.loc[:T],
        y=y_load.loc[:T],
    )
    pointwise = [c for c in X_full.columns if c.startswith(("cal_", "cyc_"))]
    pd.testing.assert_frame_equal(
        X_part[pointwise], X_full.loc[:T, pointwise], check_dtype=False
    )


def test_unknown_block_raises(hourly_idx: pd.DatetimeIndex, school_csv: Path) -> None:
    with pytest.raises(ValueError, match="unknown feature block"):
        build_feature_table(hourly_idx, blocks=("nope",), school_csv=school_csv)


def _paris_wall_to_utc(wall: str) -> pd.Timestamp:
    """Paris wall-clock string -> UTC Timestamp (ty: tz_convert can return NaT)."""
    from typing import cast

    return cast(pd.Timestamp, pd.Timestamp(wall, tz="Europe/Paris").tz_convert("UTC"))


def test_d1_published_mask_freeze_hours() -> None:
    """prevision_j1 for Paris day D is published on D-1 at 17:00 Paris wall.

    Paris day D = 2026-01-20 (winter, UTC+1): its UTC hours run from
    2026-01-19 23:00 to 2026-01-20 22:00; the following UTC hours belong to
    Paris day D+1.
    """
    import datetime as dt

    import numpy as np

    from hexaload.features import d1_published_mask

    idx = pd.date_range("2026-01-19 23:00", periods=26, freq="h", tz="UTC")
    paris_dates = np.asarray(idx.tz_convert("Europe/Paris").date)
    day_d = paris_dates == dt.date(2026, 1, 20)
    day_d1 = paris_dates == dt.date(2026, 1, 21)
    assert day_d.sum() == 24 and day_d1.sum() == 2

    def visible(as_of_paris: str) -> np.ndarray:
        as_of = _paris_wall_to_utc(as_of_paris)
        return d1_published_mask(idx, as_of, 17)

    # before the D-1 17:00 publication: Paris day D is not available
    assert not visible("2026-01-19 12:00")[day_d].any()
    assert not visible("2026-01-19 16:59")[day_d].any()
    # at/after publication: day D fully visible, day D+1 still hidden
    assert visible("2026-01-19 17:00")[day_d].all()
    assert not visible("2026-01-19 17:00")[day_d1].any()
    assert visible("2026-01-19 23:00")[day_d].all()
    # day D+1 becomes visible at D 17:00 Paris
    assert not visible("2026-01-20 16:59")[day_d1].any()
    assert visible("2026-01-20 17:00")[day_d1].all()


def test_d1_published_mask_dst_safe() -> None:
    """Wall-clock date logic: same answers across DST transitions."""
    import datetime as dt

    import numpy as np

    from hexaload.features import d1_published_mask

    for day in ("2026-03-29", "2026-10-25"):  # spring forward / fall back
        d = dt.date.fromisoformat(day)
        prev = d - dt.timedelta(days=1)
        # UTC hours covering Paris days D-1, D, D+1
        idx = pd.date_range(f"{prev} 22:00", periods=72, freq="h", tz="UTC")
        paris_dates = np.asarray(idx.tz_convert("Europe/Paris").date)
        day_d = paris_dates == d
        # DST days have 23 / 25 wall hours — the mask must follow wall dates
        assert day_d.sum() == (23 if day == "2026-03-29" else 25)

        def visible(as_of_paris: str, _idx: pd.DatetimeIndex = idx) -> np.ndarray:
            as_of = _paris_wall_to_utc(as_of_paris)
            return d1_published_mask(_idx, as_of, 17)

        assert not visible(f"{prev} 16:00")[day_d].any()
        assert visible(f"{prev} 17:00")[day_d].all()
        # the post-midnight UTC hours of day D belong to Paris day D+1
        next_day = paris_dates == d + dt.timedelta(days=1)
        assert next_day.any()
        assert not visible(f"{d} 16:00")[next_day].any()
        assert visible(f"{d} 17:00")[next_day].all()


def test_apply_as_of_publication_driven_column() -> None:
    """apply_as_of masks lag_rte_prevision_j1 by publication time, not delay."""
    import datetime as dt

    import numpy as np

    from hexaload.features import apply_as_of

    idx = pd.date_range("2026-01-18 23:00", periods=50, freq="h", tz="UTC")
    X = pd.DataFrame(
        {
            "lag_rte_prevision_j1": 1.0,
            "lag_load_24h": 1.0,
        },
        index=idx,
    )
    manifest = {
        "lag_rte_prevision_j1": {
            "block": "lags",
            "delay_h": 24,
            "reads_target": True,
        },
        "lag_load_24h": {"block": "lags", "delay_h": 24, "reads_target": True},
    }
    paris_dates = np.asarray(idx.tz_convert("Europe/Paris").date)
    day_prev = paris_dates == dt.date(2026, 1, 19)
    day_d = paris_dates == dt.date(2026, 1, 20)
    day_next = paris_dates == dt.date(2026, 1, 21)
    assert day_prev.any() and day_d.sum() == 24 and day_next.any()
    # freeze at 12:00 Paris on D-1: RTE's day-D forecast is not published yet
    as_of = _paris_wall_to_utc("2026-01-19 12:00")
    out = apply_as_of(X, manifest, as_of)
    assert out.loc[day_prev, "lag_rte_prevision_j1"].notna().all()
    assert out.loc[day_d, "lag_rte_prevision_j1"].isna().all()
    assert out.loc[day_next, "lag_rte_prevision_j1"].isna().all()
    # the delay-driven column follows its own rule (t - 24h <= as_of)
    expected_load = (idx - pd.Timedelta(hours=24)) <= as_of
    assert (out["lag_load_24h"].notna().to_numpy() == expected_load).all()
    # freeze at 17:00 Paris on D-1: day D fully published, day D+1 still not
    as_of17 = _paris_wall_to_utc("2026-01-19 17:00")
    out17 = apply_as_of(X, manifest, as_of17)
    assert out17.loc[day_d, "lag_rte_prevision_j1"].notna().all()
    assert out17.loc[day_next, "lag_rte_prevision_j1"].isna().all()

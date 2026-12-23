"""Synthetic tests for the monitoring brick (CI-safe: no data/, no network)."""

from __future__ import annotations

import json
from typing import cast

import numpy as np
import pandas as pd
import pytest

from hexaload.monitoring import (
    CusumState,
    compute_status,
    cusum_update,
    daily_scores,
    json_records,
)
from hexaload.monitoring.cusum import cusum_series


def test_json_records_nan_becomes_null_and_stays_strict_json():
    # regression: df.where(notna, None) alone re-coerces None to NaN on
    # float64 columns -> json.dumps emits bare NaN (invalid JSON, and it
    # broke check-json on docs/data/monitoring/daily.json)
    df = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"]})
    records = json_records(df)
    assert records[1]["a"] is None
    s = json.dumps({"days": records})
    assert "NaN" not in s
    assert json.loads(s)["days"][1]["a"] is None


def test_cusum_no_alarm_on_noise():
    rng = np.random.default_rng(1)
    state = CusumState()
    # h=5, k=0.5 has ARL0 ~ 465: over a short 200-day window, no false alarm
    for x in rng.normal(0, 1, 200):
        state = cusum_update(state, x, k=0.5, h=5.0)
    assert state.n_alarms == 0


def test_cusum_alarms_on_drift_and_resets():
    states, signed = cusum_series([0.0] * 50 + [2.0] * 20, k=0.5, h=5.0)
    assert any(s.alarm for s in states)
    assert states[-1].n_alarms >= 1
    # after an alarm the CUSUM restarts at 0
    alarm_idx = next(i for i, s in enumerate(states) if s.alarm)
    assert states[alarm_idx].s_pos == 0.0 and states[alarm_idx].s_neg == 0.0


def test_daily_scores_and_status(tmp_path):
    # synthetic actuals: 5 days, hourly
    idx = pd.date_range("2026-11-20", periods=24 * 6, freq="h", tz="UTC")
    y: pd.Series = pd.Series(50000.0 + np.arange(len(idx)) % 24, index=idx)
    ref: pd.Series = pd.Series(y.shift(24))
    src: pd.Series = pd.Series("cons-def", index=idx)
    # one published forecast for 2026-11-24 (perfect) and one for 2026-11-25 (bad)
    fdir = tmp_path / "forecasts"
    fdir.mkdir()
    for date_str, offset in (("2026-11-24", 0.0), ("2026-11-25", 5000.0)):
        target = pd.Timestamp(date_str).tz_localize("Europe/Paris").tz_convert("UTC")
        test = pd.date_range(target, periods=24, freq="h", tz="UTC")
        med = (y.reindex(test) + offset).tolist()
        (fdir / f"{date_str}.json").write_text(
            json.dumps(
                {
                    "date": date_str,
                    "as_of": str(test[0] - pd.Timedelta(hours=36)),
                    "models": {"m1": {"median": med}},
                    "rte_d1": y.shift(24).reindex(test).tolist(),
                }
            )
        )
    (fdir / "index.json").write_text(
        json.dumps({"dates": ["2026-11-24", "2026-11-25"]})
    )

    df = daily_scores(fdir, y, ref, source=src)
    assert len(df) == 2
    assert df.loc[df.date == "2026-11-24", "m1__mae"].iloc[0] == pytest.approx(
        0.0, abs=1e-6
    )
    assert df.loc[df.date == "2026-11-25", "m1__mae"].iloc[0] == pytest.approx(5000.0)
    assert "rte_mae" in df.columns
    assert "m1__cusum" in df.columns

    st = compute_status(fdir, rte_available=True)
    assert st["status"] == "served" and st["date"] == "2026-11-25"
    st2 = compute_status(fdir, rte_available=False)
    assert st2["status"] == "fallback" and st2["degraded_inputs"]
    st3 = compute_status(tmp_path / "empty", rte_available=True)
    assert st3["status"] == "none"


def test_find_data_holes_tolerates_dst_and_flags_real_holes():
    from hexaload.monitoring import find_data_holes

    idx = pd.date_range("2026-10-20", periods=24 * 40, freq="h", tz="UTC")
    y = pd.Series(50_000.0, index=idx)
    # DST fall-back style gap (one missing row -> 2 h diff): tolerated
    y_dst = y.drop(index=cast(pd.Timestamp, pd.Timestamp("2026-10-25 00:00", tz="UTC")))
    assert find_data_holes(y_dst, since=idx[0]) == []
    # a real 96-row hole is flagged
    hole = pd.date_range("2026-11-10", periods=96, freq="h", tz="UTC")
    y_holed = y.drop(index=hole)
    holes = find_data_holes(y_holed, since=idx[0])
    assert len(holes) == 1 and "h missing" in holes[0]
    # the `since` filter excludes older holes
    since = cast(pd.Timestamp, pd.Timestamp("2026-11-20", tz="UTC"))
    assert find_data_holes(y_holed, since=since) == []


def test_compute_status_extra_degraded_forces_fallback(tmp_path):
    fdir = tmp_path / "forecasts"
    fdir.mkdir()
    (fdir / "2026-11-25.json").write_text(json.dumps({"date": "2026-11-25"}))
    (fdir / "index.json").write_text(json.dumps({"dates": ["2026-11-25"]}))
    st = compute_status(
        fdir, rte_available=True, extra_degraded=["target data hole: x"]
    )
    assert st["status"] == "fallback"
    assert st["degraded_inputs"] == ["target data hole: x"]

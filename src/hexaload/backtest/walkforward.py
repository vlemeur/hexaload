"""Walk-forward CV splits — aligned on PARIS days (the production target).

Anti-leakage contract (enforced by tests):
- every test timestamp is strictly after every train timestamp;
- each test block starts at 00:00 Paris and spans ``horizon`` consecutive
  hours (for h=24: exactly one Paris day — what the serve actually
  forecasts, and what RTE's prevision_j1 publication cycle follows);
- everything stays inside [start, end].

Splits are built from explicit timestamps, never positions: holes in the
index (e.g. the 2026-08-31 feed-switch gap) cannot drift the fold geometry.
At the fold origin (the hour before 00:00 Paris, i.e. 23:00 Paris J-1),
RTE's prevision_j1 for the target Paris day is already published (D-1 17:00
Paris wall clock) — the RTE feature column is fully available on the whole
test block, with no leakage and no partial NaN.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from hexaload.features.calendar import TZ_PARIS

DEFAULT_START = "2023-01-01"
DEFAULT_END = "2026-11-24"  # stitched eco2mix tail (temps réel) reaches M-1
DEFAULT_HORIZON = 24  # hours ahead


@dataclass(frozen=True)
class Split:
    """One walk-forward fold: train timestamps and the horizon to predict."""

    train: pd.DatetimeIndex
    test: pd.DatetimeIndex

    @property
    def test_start(self) -> pd.Timestamp:
        return self.test[0]

    @property
    def label(self) -> str:
        """Fold label: the Paris day the test block starts on."""
        return str(self.test[0].tz_convert(TZ_PARIS).date())


def paris_midnight_utc(day: dt.date) -> pd.Timestamp:
    """00:00 Paris wall clock of ``day``, as a UTC timestamp (DST-safe)."""
    return pd.Timestamp(f"{day} 00:00", tz=TZ_PARIS).tz_convert("UTC")


def walk_forward_splits(
    y: pd.Series,
    *,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    horizon: int = DEFAULT_HORIZON,
    window_length: int,
    step_length: int,
    expanding: bool = False,
) -> list[Split]:
    """Walk-forward folds over ``y[start:end]``, aligned on Paris days.

    Test block = ``horizon`` consecutive hours from 00:00 Paris of day D
    (h=24 → exactly Paris day D; hours missing from the index — data holes —
    are simply absent from the block). Origin = the hour before the block;
    train = the last ``window_length`` observations at or before the origin
    (sliding) or all observations up to it (expanding). Fold days step
    ``step_length`` hours (must be a multiple of 24) in wall-clock days.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if window_length < 1 or step_length < 1:
        raise ValueError("window_length and step_length must be >= 1")
    if step_length % 24:
        raise ValueError(
            "step_length must be a multiple of 24 h for Paris-day folds "
            f"(got {step_length})"
        )
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if y.index.tz is not None:  # interpret naive bounds in the series' timezone
        if start_ts.tz is None:
            start_ts = start_ts.tz_localize(y.index.tz)
        if end_ts.tz is None:
            end_ts = end_ts.tz_localize(y.index.tz)
    window = y.loc[start_ts:end_ts]
    if len(window) < window_length + horizon:
        raise ValueError(
            f"not enough data: {len(window)} steps in [{start}, {end}] "
            f"< window_length {window_length} + horizon {horizon}"
        )
    # first block: the first Paris midnight at or after start + window_length
    bound = start_ts + pd.Timedelta(hours=window_length)
    day = bound.tz_convert(TZ_PARIS).date()
    block = paris_midnight_utc(day)
    if block < bound:
        day += dt.timedelta(days=1)
        block = paris_midnight_utc(day)
    step_days = step_length // 24
    splits: list[Split] = []
    while block + pd.Timedelta(hours=horizon - 1) <= end_ts:
        origin = block - pd.Timedelta(hours=1)
        test = pd.date_range(block, periods=horizon, freq="h", tz="UTC")
        test = test[test.isin(window.index)]  # drop hours missing from the data
        train_pool = window.loc[:origin]
        train = train_pool if expanding else train_pool.iloc[-window_length:]
        if len(test) and len(train):
            splits.append(
                Split(train=pd.DatetimeIndex(train.index), test=pd.DatetimeIndex(test))
            )
        day += dt.timedelta(days=step_days)
        block = paris_midnight_utc(day)
    if not splits:
        raise ValueError(f"no walk-forward folds generated in [{start}, {end}]")
    return splits

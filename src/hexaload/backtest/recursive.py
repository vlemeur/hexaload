"""Recursive (iterative) prediction for feature models at a production freeze.

In production the freeze is J-1 12:00 Paris while the D-1 target day starts at
00:00 Paris — a 12 h gap. Load-memory features have delay >= 24 h, so for the
second half of the target day every lag column is NaN at the freeze and a
one-shot ``predict`` collapses to a flat curve (the "afternoon plateau").

Here each hour of the contiguous block is predicted in order, rebuilding the
lag features from the *extended* series: actuals up to ``as_of``, the model's
own predictions beyond. Lags reading past the freeze are thus filled with
earlier predictions instead of NaN. Leakage-safe: every prediction depends only
on information available at ``as_of`` (the chain bottoms out on actuals).
``prevision_j1`` is masked by its publication time (D-1 17:00 Paris wall
clock for the target Paris day — see features.D1_PUB_HOUR_PARIS), so RTE's
target-day forecast never leaks in when it was published after the freeze.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import pandas as pd

from hexaload.features import D1_PUB_HOUR_PARIS, d1_published_mask
from hexaload.features.calendar import TZ_PARIS
from hexaload.features.table import build_feature_table

if TYPE_CHECKING:
    from hexaload.models.base import BaseForecaster

# longest rolling window (720 h) ending at t-horizon, plus margin
PAD_H = 24 * 31

FREEZE_HOUR_PARIS = 12  # production freeze: J-1 12:00 Paris


def freeze_as_of(
    target_utc: pd.Timestamp, hour: int = FREEZE_HOUR_PARIS
) -> pd.Timestamp:
    """Data freeze for the forecast of ``target``: J-1 at ``hour``:00 Paris, UTC.

    Wall-clock date arithmetic (DST-safe): an absolute 24 h subtraction
    derails around the clock changes when the target starts at 00:00 Paris.
    """
    j_paris = pd.Timestamp(target_utc).tz_convert(TZ_PARIS)
    day = j_paris.date() - dt.timedelta(days=1)
    freeze = pd.Timestamp(f"{day} {hour:02d}:00", tz=TZ_PARIS)
    return freeze.tz_convert("UTC")


def block_for(as_of: pd.Timestamp, test_idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Contiguous model block from as_of+1h through the end of ``test_idx``
    (freeze at 12:00 Paris, target day starts at 00:00 Paris — the model must
    predict the contiguous block after the context, then we slice the target
    day out of it)."""
    start = as_of + pd.Timedelta(hours=1)
    n = int((test_idx[-1] - start) / pd.Timedelta(hours=1)) + 1
    return pd.date_range(start, periods=n, freq="h", tz="UTC")


def effective_as_of(as_of: pd.Timestamp, y: pd.Series) -> tuple[pd.Timestamp, float]:
    """Clamp the freeze to the last valid actual at or before ``as_of``.

    A cron delivered early (GitHub delays scheduled runs by hours) can start
    before the nominal freeze hour: data then ends before ``as_of`` and the
    context/block would be disjoint — TSFM predictions phase-shifted,
    recursive lags NaN on the target day. Returns ``(as_of_effective,
    gap_hours)``; the gap is 0 when data covers the nominal freeze.
    """
    as_of = pd.Timestamp(as_of)
    valid = y.loc[:as_of].dropna()
    if valid.empty:
        raise ValueError(f"no valid actuals at or before as_of={as_of}")
    y_end = valid.index.max()
    gap_h = max((as_of - y_end) / pd.Timedelta(hours=1), 0.0)
    return (y_end if gap_h > 0 else as_of), float(gap_h)


def build_future_features(
    *,
    as_of: pd.Timestamp,
    block: pd.DatetimeIndex,
    y: pd.Series,
    wx: pd.DataFrame,
    prevision_j1: pd.Series | None,
    columns: list[str],
    horizon: int = 24,
    pad_h: int = 72,
) -> pd.DataFrame:
    """Feature table over the contiguous ``block``, built with the same blocks
    + as_of mask as the backtest, columns aligned to the training table."""
    idx_build = pd.date_range(
        block[0] - pd.Timedelta(hours=pad_h),
        periods=len(block) + pad_h,
        freq="h",
        tz="UTC",
    )
    X_build, _man = build_feature_table(
        idx_build, as_of=as_of, wx=wx, y=y, prevision_j1=prevision_j1, horizon=horizon
    )
    X_future = X_build.loc[block]
    missing = [c for c in columns if c not in X_future.columns]
    if missing:
        raise ValueError(f"future feature table misses columns {missing[:5]}")
    return X_future[list(columns)]


def recursive_predict(
    model: BaseForecaster,
    *,
    y: pd.Series,
    wx: pd.DataFrame,
    prevision_j1: pd.Series | None,
    as_of: pd.Timestamp,
    block: pd.DatetimeIndex,
    columns: list[str],
    horizon: int = 24,
    quantiles: tuple[float, ...] | None = None,
) -> tuple[pd.Series, pd.DataFrame | None]:
    """Predict ``block`` hour by hour, feeding earlier predictions back as lags.

    Returns ``(median, quantile_frame)`` indexed by ``block``
    (``quantile_frame`` is None when ``quantiles`` is None). ``columns`` is the
    training feature order.
    """
    block = pd.DatetimeIndex(block)
    as_of = pd.Timestamp(as_of)
    y_ext = y.loc[:as_of].copy()
    y_end = y_ext.dropna().index.max()
    if len(block) and block[0] != y_end + pd.Timedelta(hours=1):
        raise ValueError(
            f"recursive block starts at {block[0]} but actuals end at {y_end}: "
            "clamp as_of to data availability first (effective_as_of) — a gap "
            "here would leave lag features NaN on the target day"
        )
    ref = prevision_j1
    if ref is not None:
        # publication-aware mask: prevision_j1 for Paris day D is published on
        # D-1 at 17:00 Paris wall clock — never leak hours published after the
        # freeze (an absolute as_of+horizon rule both leaks post-midnight Paris
        # hours and hides evening hours that are actually published)
        hour = D1_PUB_HOUR_PARIS["lag_rte_prevision_j1"]
        ref = ref.where(d1_published_mask(ref.index, as_of, hour))
    cols = list(columns)
    med: dict[pd.Timestamp, float] = {}
    qcols = [f"q{q:g}" for q in quantiles] if quantiles else None
    qdata: dict[str, dict[pd.Timestamp, float]] = {c: {} for c in qcols or []}
    for t in block:
        idx = pd.date_range(
            t - pd.Timedelta(hours=PAD_H), periods=PAD_H + 1, freq="h", tz="UTC"
        )
        X_t, _man = build_feature_table(
            idx, as_of=None, wx=wx, y=y_ext, prevision_j1=ref, horizon=horizon
        )
        row = X_t.loc[[t], cols]
        # At a freeze before RTE's publication (D-1 17:00 Paris), prevision_j1
        # for the target day is entirely unpublished -> lag_rte_prevision_j1 is
        # NaN on the whole target day — and it is by far the dominant feature
        # for the GBMs. Proxy it with the 24 h load lag (persistence, i.e.
        # roughly what RTE forecasts anyway). At/after publication the column
        # is complete and this is a no-op (bar data holes).
        if "lag_rte_prevision_j1" in row.columns and "lag_load_24h" in row.columns:
            row = row.copy()
            row["lag_rte_prevision_j1"] = row["lag_rte_prevision_j1"].fillna(
                row["lag_load_24h"]
            )
        one = pd.DatetimeIndex([t])
        p = float(model.predict(one, row).iloc[0])
        med[t] = p
        if qcols is not None and quantiles is not None:
            qf = model.predict_quantiles(one, row, quantiles)
            for c in qcols:
                qdata[c][t] = float(qf.iloc[0][c])
        y_ext.loc[t] = p
    median = pd.Series(med, name="y_pred").sort_index()
    qframe = (
        pd.DataFrame({c: pd.Series(v) for c, v in qdata.items()}).sort_index()
        if qcols
        else None
    )
    return median, qframe

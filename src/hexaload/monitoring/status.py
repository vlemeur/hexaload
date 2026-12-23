"""Serving status of the daily forecast pipeline.

- ``served``    : a forecast JSON exists for the latest target day and its
                  exogenous inputs were complete.
- ``fallback``  : a forecast exists but was produced with degraded inputs
                  (e.g. live weather missing → archive-only) or RTE's D-1
                  forecast is not published yet.
- ``none``      : no forecast published at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def find_data_holes(
    y: pd.Series, *, since: pd.Timestamp, max_gap_h: float = 3.0
) -> list[str]:
    """Human-readable descriptions of holes > ``max_gap_h`` in ``y`` at or
    after ``since``. The threshold tolerates the known benign gaps (DST
    fall-back ~2 h, the 2026-09-01 cons-def->TR feed switch ~3 h) while
    catching real outages (a frozen monthly cache file leaves >= 24 h)."""
    s = y.loc[since:].dropna().sort_index()
    if len(s) < 2:
        return []
    gaps = s.index.to_series().diff().dt.total_seconds().div(3600)
    out: list[str] = []
    for t, g in gaps[gaps > max_gap_h].items():
        prev = s.index[s.index.get_loc(t) - 1]
        out.append(f"{prev} -> {t} ({g:.0f} h missing)")
    return out


def compute_status(
    forecast_dir: Path | str,
    *,
    rte_available: bool,
    live_weather_ok: bool = True,
    extra_degraded: list[str] | None = None,
) -> dict:
    """Derive the pipeline status from the published forecast files."""
    forecast_dir = Path(forecast_dir)
    idx_path = forecast_dir / "index.json"
    if not idx_path.exists():
        return {"status": "none", "degraded_inputs": [], "date": None}
    dates = sorted(json.loads(idx_path.read_text()).get("dates", []))
    if not dates:
        return {"status": "none", "degraded_inputs": [], "date": None}
    latest = dates[-1]
    degraded: list[str] = list(extra_degraded or [])
    if not rte_available:
        degraded.append("rte_prevision_j1 not published yet for the target day")
    if not live_weather_ok:
        degraded.append("live weather unavailable (archive-only forecast)")
    return {
        "status": "fallback" if degraded else "served",
        "degraded_inputs": degraded,
        "date": latest,
    }

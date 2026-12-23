"""Assembly of feature blocks: common index, manifest, as-of masking.

The manifest records, for every feature column, which block produced it,
its availability delay in hours and whether it reads the target series —
the machine-readable "blinkers" that make leakage auditable (
version every lag by its date of availability).

Some columns are publication-driven rather than delay-driven: RTE's
prevision_j1 for Paris day D is published on D-1 at a fixed Paris wall-clock
hour, so its availability at ``as_of`` is a step function of the Paris date,
not a fixed lag (the effective delay ranges 7-30 h across the day, and a
fixed delay leaks on the post-midnight hours). Those columns are masked by
publication time — see ``D1_PUB_HOUR_PARIS``.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from .base import FeatureBlock
from .calendar import TZ_PARIS

Manifest = dict[str, dict[str, Any]]

# Columns whose availability is the D-1 publication of a public forecast:
# values for Paris day D are published on D-1 at this Paris wall-clock hour.
# prevision_j1 evidence: the temps-reel snapshot fetched 2026-12-22 17:54
# Paris already carries the full prevision_j1 of 2026-12-23 (96/96
# quarter-hours), while the 12:00 Paris morning freeze does not have it yet
# (publication bracket: 12:00-17:54 Paris D-1; 17:00 matches the evening
# serve window and the production runs that see the column). The manifest
# keeps delay_h=24 for these columns (conservative declaration for
# assert_horizon_safe); apply_as_of masks them by publication time.
D1_PUB_HOUR_PARIS: dict[str, int] = {"lag_rte_prevision_j1": 17}


def d1_published_mask(
    idx: pd.DatetimeIndex, as_of: pd.Timestamp, hour_paris: int
) -> np.ndarray:
    """True at ``t`` when the D-1 publication covering t's Paris day exists.

    Values for Paris day D are published on D-1 at ``hour_paris`` Paris wall
    clock; they are visible at ``as_of`` iff the Paris wall clock at ``as_of``
    has reached that publication. Pure wall-clock date logic — DST-safe.
    """
    as_of_paris = pd.Timestamp(as_of).tz_convert(TZ_PARIS)
    cutoff = as_of_paris.date()
    if as_of_paris.hour >= hour_paris:
        cutoff += dt.timedelta(days=1)
    return np.asarray(idx.tz_convert(TZ_PARIS).date) <= cutoff


def stack_blocks(
    blocks: Iterable[FeatureBlock], index: pd.DatetimeIndex
) -> tuple[pd.DataFrame, Manifest]:
    """Concatenate blocks on the common UTC index; build the manifest."""
    frames: list[pd.DataFrame] = []
    manifest: Manifest = {}
    for block in blocks:
        frame = block.frame
        if not frame.index.equals(index):
            frame = frame.reindex(index)
        frames.append(frame)
        for col, delay in block.delays.items():
            if col in manifest:
                raise ValueError(f"duplicate feature column across blocks: {col}")
            manifest[col] = {
                "block": block.name,
                "delay_h": int(delay),
                "reads_target": bool(block.reads_target),
            }
    if not frames:
        return pd.DataFrame(index=index), manifest
    return pd.concat(frames, axis=1), manifest


def apply_as_of(
    X: pd.DataFrame, manifest: Manifest, as_of: pd.Timestamp
) -> pd.DataFrame:
    """Mask target-reading columns to NaN where unknown at ``as_of``.

    Only columns with ``reads_target=True`` are masked. Delay-driven columns
    are masked where ``t - delay > as_of``; publication-driven columns (see
    ``D1_PUB_HOUR_PARIS``) are masked where the D-1 publication covering
    t's Paris day has not happened yet at ``as_of``. Exogenous columns
    (calendar, archived weather forecasts) are known in advance and stay
    available on the whole horizon.
    """
    out = X.copy()
    idx = X.index
    for col, meta in manifest.items():
        if not meta.get("reads_target", False):
            continue
        if col in D1_PUB_HOUR_PARIS:
            out[col] = out[col].where(
                d1_published_mask(idx, as_of, D1_PUB_HOUR_PARIS[col])
            )
            continue
        delay = int(meta["delay_h"])
        out[col] = out[col].where((idx - pd.Timedelta(hours=delay)) <= as_of)
    return out


def assert_horizon_safe(
    manifest: Manifest, *, horizon: int, load_blocks: Iterable[str] | None = None
) -> None:
    """Target-reading features must declare delay >= ``horizon`` to be usable
    on a whole test block [as_of+1, as_of+horizon]; refuse otherwise.

    Exogenous blocks (reads_target=False) never read the target and are
    always safe.
    """
    load = (
        set(load_blocks)
        if load_blocks is not None
        else {m["block"] for m in manifest.values() if m.get("reads_target")}
    )
    bad = sorted(
        col
        for col, meta in manifest.items()
        if meta["block"] in load and int(meta["delay_h"]) < horizon
    )
    if bad:
        raise ValueError(
            f"leakage risk: load-derived features with delay < horizon "
            f"{horizon}h: {bad}"
        )

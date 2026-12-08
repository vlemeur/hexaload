"""Generate ``docs/data/accuracy.json``: score the PUBLISHED D-1 forecasts
against actuals — the page shows what was really published, not a re-simulation.

For each of the last N_DAYS days that have BOTH a published
``docs/data/forecasts/<D>.json`` (written by scripts/forecast.py) and at least
one actual hour in the processed cache: read the published JSON, score the
per-model medians against the actuals (MASE with the same 365 d y_train window
as the monitoring, so the numbers coincide with docs/data/monitoring/daily.json),
take ``rte_d1`` from the JSON, and approximate CRPS from the committed
q05/median/q95 quantiles. A day without a published JSON is simply absent (no
replay fallback — a replay used archived 00Z weather, which diverges from the
live weather the real runs used). Fully offline, runs in seconds.

``--skip-if-fresh``: exit 0 when accuracy.json already covers every expected
day up to yesterday (idempotent per day; the daily CI passes this).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from hexaload.backtest.load import load_targets
from hexaload.metrics import DEFAULT_SP, crps, mase, sample_quantiles
from hexaload.monitoring.score_live import day_test_index

ROOT = Path(__file__).resolve().parent.parent
FORECASTS = ROOT / "docs/data/forecasts"
OUT = ROOT / "docs/data/accuracy.json"
N_DAYS = 7
WINDOW_H = 24 * 365  # same y_train window as the monitoring (score_live.WINDOW_H)
N_SAMPLES = 100  # empirical CRPS ensemble size (same as backtest/run.py)
Q_LEVELS = (
    0.05,
    0.5,
    0.95,
)  # quantiles committed in the published JSON (q05/median/q95)

logger = logging.getLogger(__name__)


def _sanitize(obj):
    """NaN/Inf -> None, recursively (strict JSON has no NaN literal)."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _published_dates() -> list[str]:
    """Sorted dates with a published forecast JSON (index.json if present)."""
    idx_path = FORECASTS / "index.json"
    if idx_path.exists():
        dates = json.loads(idx_path.read_text()).get("dates", [])
    else:
        dates = [p.stem for p in FORECASTS.glob("*.json") if p.name != "index.json"]
    return sorted(d for d in dates if (FORECASTS / f"{d}.json").exists())


def _expected_days(y: pd.Series) -> list[str]:
    """The last N_DAYS published days that have at least one actual hour."""
    candidates = []
    for date_str in _published_dates():
        y_test = y.reindex(day_test_index(date_str))
        if y_test.notna().any():
            candidates.append(date_str)
        else:
            logger.info("skip %s: no actuals available", date_str)
    return candidates[-N_DAYS:]


def _fresh_enough(out: Path, expected: list[str]) -> bool:
    """True if ``out`` already covers every expected day (idempotent per day)."""
    if not out.exists():
        return False
    try:
        covered = {d["date"] for d in json.loads(out.read_text())["days"]}
    except Exception:
        return False
    return set(expected) <= covered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-if-fresh",
        action="store_true",
        help="exit 0 without recomputing when accuracy.json already covers "
        "every published day with actuals up to yesterday (idempotent per day; "
        "the daily CI passes this)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    y = load_targets()[0]

    expected = _expected_days(y)
    if args.skip_if_fresh and _fresh_enough(OUT, expected):
        logger.info(
            "accuracy.json already covers %s — nothing to do", ", ".join(expected)
        )
        return 0

    out: dict = {"days": []}
    for date_str in expected:
        j = json.loads((FORECASTS / f"{date_str}.json").read_text())
        test = day_test_index(date_str)
        y_test = y.reindex(test)
        has_actual = y_test.notna()
        if not has_actual.any():
            logger.warning("skip %s: no actuals available", date_str)
            continue
        partial = not bool(has_actual.all())
        if partial:
            logger.warning(
                "%s: actuals missing for %d/24 h — scoring on the %d available hours",
                date_str,
                int((~has_actual).sum()),
                int(has_actual.sum()),
            )
        as_of = pd.Timestamp(j["as_of"])
        # same y_train window as the monitoring -> MASE coincides with daily.json
        y_train = y.loc[:as_of].dropna().iloc[-WINDOW_H:]
        # old JSONs predate the freeze_hour field: derive it from as_of then
        freeze_hour = int(j.get("freeze_hour") or as_of.tz_convert("Europe/Paris").hour)
        drop = list(j.get("drop_features") or [])
        rte_d1 = j.get("rte_d1") or [None] * len(test)
        day: dict = {
            "date": date_str,
            "freeze_hour": freeze_hour,
            "drop_features": drop,
            "n_actual_hours": int(has_actual.sum()),
            "partial": partial,
            "actual": [float(v) for v in y_test],
            "rte_d1": rte_d1,
            "models": {},
            "mase": {},
            "crps": {},
        }
        for name, m in (j.get("models") or {}).items():
            pred = pd.Series(m["median"], index=test)
            day["models"][name] = {"median": [float(v) for v in pred]}
            if m.get("q05") is not None and m.get("q95") is not None:
                day["models"][name]["q05"] = [float(v) for v in m["q05"]]
                day["models"][name]["q95"] = [float(v) for v in m["q95"]]
                # CRPS approximated from the committed quantiles (inverse-CDF
                # sampling clamped at q05/q95, instead of the full 19-level frame)
                qdf = pd.DataFrame(
                    {"q0.05": m["q05"], "q0.5": m["median"], "q0.95": m["q95"]},
                    index=test,
                )
                samples = sample_quantiles(qdf, Q_LEVELS, N_SAMPLES, seed=0)
                day["crps"][name] = float(crps(y_test, samples))
            day["mase"][name] = float(
                mase(y_test, pred, y_train=y_train, sp=DEFAULT_SP)
            )
            logger.info(
                "%s %s MASE %.3f CRPS %.0f",
                date_str,
                name,
                day["mase"][name],
                day["crps"].get(name, float("nan")),
            )
        if any(v is not None for v in rte_d1):
            rte_pred = pd.Series(
                [np.nan if v is None else float(v) for v in rte_d1], index=test
            )
            day["mase"]["rte_prevision_j1"] = float(
                mase(y_test, rte_pred, y_train=y_train, sp=DEFAULT_SP)
            )
        out["days"].append(day)

    OUT.parent.mkdir(exist_ok=True)
    # Strict JSON: NaN/Inf -> None first, then allow_nan=False so a poisoned
    # payload fails the pipeline loudly instead of being published (JS's
    # JSON.parse rejects NaN literals and silently falls back to a stale copy)
    OUT.write_text(json.dumps(_sanitize(out), allow_nan=False) + "\n")
    logger.info("wrote %s (%d days)", OUT, len(out["days"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Daily monitoring: score the published D-1 forecasts + drift (CUSUM).

Reads the on-disk cache (offline — the forecast.yml workflow refreshes it
first) and ``docs/data/forecasts/*.json``, then writes:

- ``docs/data/monitoring/daily.json``   — per-day MAE/MASE per model + RTE,
  CUSUM on the model-vs-RTE gap
- ``docs/data/monitoring/status.json``  — served / fallback / none + degraded
  inputs

The site's /monitoring/ page fetches these client-side (JSON push, no rebuild).

    uv run --locked python scripts/monitor.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from hexaload.backtest.load import exogenous_columns, load_features, load_targets
from hexaload.monitoring import (
    compute_status,
    daily_scores,
    find_data_holes,
    json_records,
)
from hexaload.progress import setup_logging

ROOT = Path(__file__).resolve().parent.parent
FORECASTS = ROOT / "docs/data/forecasts"
OUT = ROOT / "docs/data/monitoring"

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, default=FORECASTS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(verbose=args.verbose)

    y, ref, _wx, source = load_targets()
    df = daily_scores(args.forecasts, y, ref, source=source)
    args.out.mkdir(parents=True, exist_ok=True)
    if df.empty:
        logger.info("no scored days yet")
        daily_path = args.out / "daily.json"
        daily_path.write_text(json.dumps({"days": []}) + "\n")
    else:
        # NaN -> None via object dtype: a bare NaN would be invalid strict JSON
        daily_path = args.out / "daily.json"
        daily_path.write_text(
            json.dumps({"days": json_records(df)}, default=str) + "\n"
        )
        logger.info("scored %d days -> %s", len(df), daily_path)

    # status: latest published forecast + is RTE's D-1 available for it?
    # plus input-health signals that must never stay silent: holes in the
    # target series (frozen monthly cache files) and NaN exogenous features
    # (e.g. the Open-Meteo coordinate-snapping bug) in the recent window.
    extra_degraded: list[str] = []
    y_valid = y.dropna()
    if len(y_valid):
        for hole in find_data_holes(
            y, since=y_valid.index.max() - pd.Timedelta(days=60)
        ):
            extra_degraded.append(f"target data hole: {hole}")
    X, manifest = load_features()
    if X is not None and manifest is not None and len(X):
        exo = exogenous_columns(manifest)
        # exclude the first 72 h (lag/day-aggregate warmup NaN are legitimate)
        head_cut = X.index[0] + pd.Timedelta(hours=72)
        window_start = max(X.index.max() - pd.Timedelta(days=30), head_cut)
        recent = X.loc[window_start:, exo]
        n_nan = int(recent.isna().sum().sum())
        if n_nan:
            extra_degraded.append(
                f"feature table: {n_nan} NaN exogenous cells in the last 30 days"
            )
    idx_path = args.forecasts / "index.json"
    rte_ok = False
    if idx_path.exists():
        dates = sorted(json.loads(idx_path.read_text()).get("dates", []))
        if dates:
            j = json.loads((args.forecasts / f"{dates[-1]}.json").read_text())
            rte_ok = any(v is not None for v in (j.get("rte_d1") or []))
    status = compute_status(
        args.forecasts, rte_available=rte_ok, extra_degraded=extra_degraded
    )
    status_path = args.out / "status.json"
    status_path.write_text(json.dumps(status, indent=1) + "\n")
    logger.info("status: %s (%s) -> %s", status["status"], status["date"], status_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Analyze per-fold backtest records (P1d).

Reads the raw fold records written by run_backtest.py next to every summary
(``<out stem>.folds.parquet``: fold, model, mae, rmse, mase, bias, crps) and
optionally the per-hour predictions (``<out stem>.preds.parquet``), and prints:

- per-model summary (mean MASE/MAE/bias/CRPS over folds);
- the worst folds per model (where each model breaks);
- the fold x model MASE pivot + per-fold winner counts (complementarity —
  what an online ensemble could exploit);
- with --preds: bias by Paris hour of day per model (EWMA/Mondrian design).

    uv run python scripts/analyze_folds.py results/backtest.folds.parquet
    uv run python scripts/analyze_folds.py results/backtest.folds.parquet \
        --preds results/backtest.preds.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PARIS = "Europe/Paris"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folds", type=Path, help="<out stem>.folds.parquet")
    parser.add_argument(
        "--preds", type=Path, default=None, help="<out stem>.preds.parquet"
    )
    parser.add_argument(
        "--top", type=int, default=5, help="worst folds to show per model"
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.folds)
    pd.set_option("display.width", 250)

    print("=== per-model summary (mean over folds) ===")
    summary = (
        df.groupby("model")
        .agg(
            mase=("mase", "mean"),
            mae=("mae", "mean"),
            bias=("bias", "mean"),
            crps=("crps", "mean"),
            n=("mase", "count"),
        )
        .sort_values("mase")
    )
    print(summary.round(3).to_string())

    print(f"\n=== worst {args.top} folds per model (by MASE) ===")
    for model, g in df.groupby("model"):
        worst = g.nlargest(args.top, "mase")[["fold", "mase", "mae", "bias"]]
        print(f"\n-- {model}")
        print(worst.round(1).to_string(index=False))

    print("\n=== fold x model MASE pivot (complementarity) ===")
    pivot = df.pivot_table(index="fold", columns="model", values="mase")
    print(pivot.round(2).to_string())
    winners = pivot.idxmin(axis=1).value_counts()
    print("\nper-fold winner counts:")
    print(winners.to_string())

    if args.preds is not None and args.preds.exists():
        preds = pd.read_parquet(args.preds)
        preds["err"] = preds["y_pred"] - preds["y_true"]
        preds["hour"] = (
            pd.to_datetime(preds["ts"], utc=True).dt.tz_convert(PARIS).dt.hour
        )
        print("\n=== bias by Paris hour of day (MW, pred - actual) ===")
        bias_h = preds.pivot_table(
            index="hour", columns="model", values="err", aggfunc="mean"
        )
        print(bias_h.round(0).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate ``docs/data/accuracy.json``: a replay of the last 7 days — for each
day D, the same production forecast that was actually published for D (morning
12:00 Paris freeze, or the evening 17:00 re-run — read back from
docs/data/forecasts/<D>.json), horizon 24 h, for the foundation model + the
classic GBM, against actuals and RTE's D-1 forecast. Fetched client-side by
the site's Accuracy section.

Runs offline on the data/processed cache EXCEPT the live weather for the days
that are not yet in the archive — those use the archive as-of runs (exactly
what a D-1 forecast made that day would have used). ~10-20 min (Timestral on
CPU × 7 days). Regenerate with ``just site-curves``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import pandas as pd

from hexaload.backtest.load import exogenous_columns, load_features, load_targets
from hexaload.backtest.recursive import (
    FREEZE_HOUR_PARIS,
    block_for,
    build_future_features,
    freeze_as_of,
    recursive_predict,
)
from hexaload.data.fetch import fetch_openmeteo_live_national
from hexaload.features import apply_as_of
from hexaload.metrics import DEFAULT_SP, crps, mase, sample_quantiles
from hexaload.models import DEFAULT_QUANTILES
from hexaload.models.tsfm_lora import adapter_pointer_kwargs
from hexaload.tuning.params import load_best_params
from hexaload.tuning.spaces import (
    TSFM_MODELS,
    VARIANT_MODELS,
    build_model,
    build_variant,
)

ROOT = Path(__file__).resolve().parent.parent
N_SAMPLES = 100  # empirical CRPS ensemble size (same as backtest/run.py)
OUT = ROOT / "docs/data/accuracy.json"
# timestral_lora_209m replays from the published HF adapter, only once the git
# pointer is committed (same rule as scripts/forecast.py DEFAULT_MODELS)
LORA_POINTER = ROOT / "docs/data/lora_adapter.json"
MODELS = ("timestral_209m", "hgb_features_ewma_mondrian", "ridge_features") + (
    ("timestral_lora_209m",) if LORA_POINTER.exists() else ()
)
N_DAYS = 7
WINDOW_H = 24 * 365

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


def _fresh_enough(out: Path, today_paris: pd.Timestamp) -> bool:
    """True if ``out`` already covers up to yesterday (Paris). The daily CI
    passes --skip-if-fresh: a second run the same day must not pay the 7-day
    replay twice (GitHub sometimes delivers both the morning and the evening
    cron on the same day)."""
    if not out.exists():
        return False
    try:
        last = json.loads(out.read_text())["days"][-1]["date"]
    except Exception:
        return False
    yesterday = (today_paris - pd.Timedelta(days=1)).date().isoformat()
    return bool(last) and last >= yesterday


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-if-fresh",
        action="store_true",
        help="exit 0 without recomputing when accuracy.json already covers up "
        "to yesterday Paris (idempotent per day; the daily CI passes this)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    today = pd.Timestamp.now(tz="UTC").tz_convert("Europe/Paris").normalize()
    if args.skip_if_fresh and _fresh_enough(OUT, today):
        logger.info(
            "accuracy.json already covers >= %s — nothing to do",
            (today - pd.Timedelta(days=1)).date(),
        )
        return 0

    y, ref, wx_hist, _src = load_targets()
    X, manifest = load_features()
    params = load_best_params(ROOT / "results/tuning/best_params.yaml")
    exo = exogenous_columns(manifest)

    days = [today - pd.Timedelta(days=k) for k in range(1, N_DAYS + 1)][::-1]

    # published forecasts: the judge must replay the version actually published
    # each day (morning 12:00 freeze or the evening 17:00 re-run), read back
    # from docs/data/forecasts/<D>.json — freeze hour and dropped features
    fc_dir = ROOT / "docs/data/forecasts"

    out: dict = {"days": []}
    for target_paris in days:
        target = target_paris.tz_convert("UTC")
        freeze_hour = FREEZE_HOUR_PARIS
        drop: set[str] = set()
        pub_path = fc_dir / f"{target_paris.date()}.json"
        if pub_path.exists():
            pub = json.loads(pub_path.read_text())
            freeze_hour = pd.Timestamp(pub["as_of"]).tz_convert("Europe/Paris").hour
            drop = set(pub.get("drop_features") or [])
        elif freeze_hour == FREEZE_HOUR_PARIS:
            # no published JSON for that day: default replay = 12:00 freeze,
            # same rule as scripts/forecast.py at that freeze
            drop = {"lag_rte_prevision_j1"}
        as_of = freeze_as_of(target, freeze_hour)
        if as_of >= y.index.max():
            logger.info("skip %s: not enough actuals yet", target.date())
            continue
        test = pd.date_range(target, periods=24, freq="h", tz="UTC")
        block = block_for(as_of, test)  # contiguous as_of+1h .. target+23h
        y_train = y.loc[:as_of].iloc[-WINDOW_H:]
        columns = [c for c in X.columns if c not in drop]
        X_train = apply_as_of(X, manifest, as_of).loc[y_train.index, columns]

        # weather for the target day: archive if covered (as-of run, like a
        # real D-1 forecast that day), else live API as fallback
        wx_all = wx_hist
        if wx_hist.index.max() < test[-1]:
            try:
                wx_live = fetch_openmeteo_live_national(
                    (test[0] - pd.Timedelta(hours=72)).to_pydatetime(),
                    test[-1].to_pydatetime(),
                )
                wx_all = (
                    pd.concat([wx_hist, wx_live]).groupby(level=0).last().sort_index()
                )
            except Exception as exc:
                logger.warning(
                    "live weather failed for %s (%s) — archive only", target.date(), exc
                )
        X_future = build_future_features(
            as_of=as_of,
            block=block,
            y=y,
            wx=wx_all,
            prevision_j1=ref,
            columns=columns,
        )

        y_test = y.reindex(test)
        has_actual = y_test.notna()
        if not has_actual.any():
            # actuals not published yet (e.g. first hours of a freshly cached
            # month on the real-time feed) — never score a day with no actual
            logger.warning("skip %s: no actuals available", target.date())
            continue
        partial = not bool(has_actual.all())
        if partial:
            logger.warning(
                "%s: actuals missing for %d/24 h — scoring on the %d available hours",
                target.date(),
                int((~has_actual).sum()),
                int(has_actual.sum()),
            )
        day: dict = {
            "date": str(target_paris.date()),
            "freeze_hour": freeze_hour,
            "drop_features": sorted(drop),
            "n_actual_hours": int(has_actual.sum()),
            "partial": partial,
            "actual": [float(v) for v in y_test],
            "rte_d1": [None if pd.isna(v) else float(v) for v in ref.reindex(test)],
            "models": {},
            "mase": {},
            "crps": {},
        }
        for name in MODELS:
            p = dict(params.get(name, {}))
            if name == "timestral_lora_209m":
                p.update(adapter_pointer_kwargs(LORA_POINTER))
            m = (
                build_variant(name, params)
                if name in VARIANT_MODELS
                else build_model(name, p)
            )
            if name in TSFM_MODELS:
                m.fit(y_train, X_train[exo])
                pred = m.predict(block, X_future[exo]).reindex(test)
                q = m.predict_quantiles(
                    block, X_future[exo], DEFAULT_QUANTILES
                ).reindex(test)
            else:
                m.fit(y_train, X_train)
                # recursive lags: same production freeze (12:00 Paris) as
                # scripts/forecast.py — one-shot predict would NaN all lags on
                # the second half of the target day
                pred_full, q_full = recursive_predict(
                    m,
                    y=y,
                    wx=wx_all,
                    prevision_j1=ref,
                    as_of=as_of,
                    block=block,
                    columns=columns,
                    quantiles=DEFAULT_QUANTILES,
                )
                pred = pred_full.reindex(test)
                q = q_full.reindex(test) if q_full is not None else None
            day["models"][name] = {"median": [float(v) for v in pred]}
            if q is not None:
                day["models"][name]["q05"] = [float(v) for v in q["q0.05"]]
                day["models"][name]["q95"] = [float(v) for v in q["q0.95"]]
                samples = sample_quantiles(
                    q.loc[has_actual], DEFAULT_QUANTILES, N_SAMPLES, seed=0
                )
                day["crps"][name] = float(crps(y_test[has_actual], samples))
            day["mase"][name] = float(
                mase(
                    y_test[has_actual], pred[has_actual], y_train=y_train, sp=DEFAULT_SP
                )
            )
            logger.info(
                "%s %s MASE %.3f CRPS %.0f",
                target.date(),
                name,
                day["mase"][name],
                day["crps"].get(name, float("nan")),
            )
        rte_pred = ref.reindex(test)
        if (rte_pred.notna() & has_actual).any():
            day["mase"]["rte_prevision_j1"] = float(
                mase(
                    y_test[has_actual],
                    rte_pred[has_actual],
                    y_train=y_train,
                    sp=DEFAULT_SP,
                )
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

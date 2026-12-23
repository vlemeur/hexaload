"""Offline walk-forward backtest engine (library side of scripts/run_backtest.py).

Baselines + RTE's prevision_j1 (absolute reference) + all model families,
scored fold by fold: MAE/RMSE/MASE, plus CRPS from sampled quantiles for every
model exposing ``predict_quantiles`` (baselines get split-conformal intervals
from train-fold residuals). The aggregated table is written under results/.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hexaload.backtest.baselines import (
    naive_residuals,
    predict_naive,
    predict_rte_prevision_j1,
    predict_seasonal_naive,
    residual_quantiles,
    seasonal_residuals,
)
from hexaload.backtest.features import fold_features
from hexaload.backtest.load import exogenous_columns, load_features, load_targets
from hexaload.backtest.recursive import (
    FREEZE_HOUR_PARIS,
    block_for,
    build_future_features,
    effective_as_of,
    freeze_as_of,
    recursive_predict,
)
from hexaload.backtest.walkforward import (
    DEFAULT_END,
    DEFAULT_HORIZON,
    DEFAULT_START,
    walk_forward_splits,
)
from hexaload.features import D1_PUB_HOUR_PARIS, apply_as_of, d1_published_mask
from hexaload.metrics import DEFAULT_SP, crps, mae, mase, rmse, sample_quantiles
from hexaload.models import DEFAULT_QUANTILES
from hexaload.progress import Progress
from hexaload.results.table import summarize, write_table
from hexaload.tuning.params import load_best_params
from hexaload.tuning.spaces import (
    FEATURE_MODELS,
    TSFM_MODELS,
    UNIVARIATE_MODELS,
    VARIANT_MODELS,
    build_model,
    build_variant,
)

logger = logging.getLogger("hexaload.backtest")

N_SAMPLES = 100  # ensemble size for the empirical CRPS (from sampled quantiles)


def _available_ref(ref: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    """RTE's prevision_j1 masked to what is actually published at ``as_of``.

    prevision_j1 for Paris day D is published on D-1 at 17:00 Paris wall
    clock (see features.D1_PUB_HOUR_PARIS); using the raw series at an
    earlier origin would leak the not-yet-published hours (e.g. the
    post-midnight Paris hours of a UTC-day test block).
    """
    hour = D1_PUB_HOUR_PARIS["lag_rte_prevision_j1"]
    return ref.where(d1_published_mask(ref.index, as_of, hour))


def _score_pred(
    model: str,
    pred: pd.Series,
    qpred: pd.DataFrame | None,
    *,
    test_eval: pd.Index,
    y_eval: pd.Series,
    y_train: pd.Series,
    fold: str,
) -> dict | None:
    """Score one model on one fold; None when there is nothing to score.

    The metrics drop NaN pairs silently — make partial scoring explicit
    instead: warn and record ``n_scored``/``n_hours`` so a model scored on
    fewer hours than its competitors is visible in the folds table.
    """
    pred_eval = pred.reindex(test_eval)
    n_scored = int(pred_eval.notna().sum())
    if n_scored == 0:
        logger.warning(
            "fold %s: model %s has no prediction on the scored block — no score",
            fold,
            model,
        )
        return None
    if n_scored < len(test_eval):
        logger.warning(
            "fold %s: model %s scored on %d/%d hours (NaN predictions dropped)",
            fold,
            model,
            n_scored,
            len(test_eval),
        )
    rec = {
        "fold": fold,
        "model": model,
        "mae": mae(y_eval, pred_eval),
        "rmse": rmse(y_eval, pred_eval),
        "mase": mase(y_eval, pred_eval, y_train=y_train, sp=DEFAULT_SP),
        "bias": float((pred_eval - y_eval).mean()),
        "n_scored": n_scored,
        "n_hours": int(len(test_eval)),
    }
    if qpred is not None:
        q_eval = qpred.reindex(test_eval)
        if bool(q_eval.isna().any().any()):
            logger.warning(
                "fold %s: model %s has NaN quantiles on the scored block — no CRPS",
                fold,
                model,
            )
        else:
            samples = sample_quantiles(q_eval, DEFAULT_QUANTILES, N_SAMPLES, seed=0)
            rec["crps"] = crps(y_eval, samples)
    return rec


@dataclass
class BacktestConfig:
    """One backtest run. ``params``: optional best-params YAML (tuned models)."""

    start: str = DEFAULT_START
    end: str = DEFAULT_END
    horizon: int = DEFAULT_HORIZON
    window_length: int = 24 * 365
    step_length: int = 24 * 30
    expanding: bool = False
    skip: str = ""
    params: str | None = None
    drop_features: str = ""  # comma-separated columns to remove (e.g. no-RTE variant)
    out: str = "results/backtest.parquet"
    save_folds: bool = True  # persist raw per-fold records (<out stem>.folds.parquet)
    save_predictions: bool = (
        False  # persist per-hour predictions (<out stem>.preds.parquet)
    )
    serve_config: bool = False  # P1a: emulate the morning serve (freeze J-1 12:00
    # Paris, drop lag_rte_prevision_j1, recursive predict over the block)
    serve_freeze_hour: int = FREEZE_HOUR_PARIS


def run(cfg: BacktestConfig) -> pd.DataFrame:
    y, ref, wx, source = load_targets()
    X, manifest = load_features()
    logger.info(
        "target: %d hourly steps %s -> %s (%s) | weather: %d x %d",
        len(y),
        y.index.min(),
        y.index.max(),
        "/".join(source.unique()),
        *wx.shape,
    )
    splits = walk_forward_splits(
        y,
        start=cfg.start,
        end=cfg.end,
        horizon=cfg.horizon,
        window_length=cfg.window_length,
        step_length=cfg.step_length,
        expanding=cfg.expanding,
    )
    logger.info(
        "%d walk-forward folds (window=%dh, step=%dh, horizon=%dh, %s)",
        len(splits),
        cfg.window_length,
        cfg.step_length,
        cfg.horizon,
        "expanding" if cfg.expanding else "sliding",
    )
    model_params: dict[str, dict] = {}
    if cfg.params:
        model_params = load_best_params(cfg.params)
        logger.info("tuned params from %s (%d models)", cfg.params, len(model_params))
    skip = {s.strip() for s in cfg.skip.split(",") if s.strip()}
    if cfg.serve_config:
        return _run_serve_config(
            cfg, y, ref, wx, X, manifest, splits, model_params, skip
        )
    base_names = (
        "naive",
        "seasonal_naive_24",
        "seasonal_naive_168",
        "rte_prevision_j1",
    )
    n_expected = len([n for n in base_names if n not in skip])
    if X is not None:
        n_expected += len([n for n in FEATURE_MODELS if n not in skip])
        n_expected += len([n for n in VARIANT_MODELS if n not in skip])
    n_expected += len([n for n in UNIVARIATE_MODELS if n not in skip])
    n_expected += len([n for n in TSFM_MODELS if n not in skip])
    prog = Progress(
        total=len(splits) * max(1, n_expected), desc="walk-forward", unit="model·fold"
    )
    records: list[dict] = []
    pred_rows: list[pd.DataFrame] = []
    for split in splits:
        prog.context(fold=split.label)
        y_train = y.loc[split.train]
        y_test = y.loc[split.test]
        preds: dict[str, pd.Series] = {}
        qpreds: dict[str, pd.DataFrame] = {}
        # D-1-only references (RTE prevision_j1, seasonal-naive sp=24) are only
        # defined on the first 24 h of a longer (e.g. D+7) test block
        d1_test = split.test[: min(24, len(split.test))]
        # RTE's forecast masked to what is published at the fold origin
        ref_avail = _available_ref(ref, split.train.max())
        baseline_specs = {
            "naive": (predict_naive(y_train, split.test), naive_residuals(y_train)),
            "seasonal_naive_24": (
                predict_seasonal_naive(y, split.train, d1_test, sp=24),
                seasonal_residuals(y_train, sp=24),
            ),
            "seasonal_naive_168": (
                predict_seasonal_naive(y, split.train, split.test, sp=168),
                seasonal_residuals(y_train, sp=168),
            ),
            "rte_prevision_j1": (
                predict_rte_prevision_j1(ref_avail, d1_test),
                (y_train - ref_avail.reindex(y_train.index)).dropna(),
            ),
        }
        for name, (pred, resid) in baseline_specs.items():
            if name in skip:
                continue
            preds[name] = pred
            # split-conformal intervals from train-fold residuals (as-of)
            qpreds[name] = residual_quantiles(pred, resid, DEFAULT_QUANTILES)
        X_fold = (
            fold_features(X, manifest, split)
            if X is not None and manifest is not None
            else None
        )
        drop = {c.strip() for c in cfg.drop_features.split(",") if c.strip()}
        if X_fold is not None and drop:
            X_fold = X_fold.drop(columns=[c for c in drop if c in X_fold.columns])
        if X_fold is not None:
            for name in (*FEATURE_MODELS, *VARIANT_MODELS):
                if name in skip:
                    continue
                prog.context(model=name)
                try:
                    model = (
                        build_variant(name, model_params)
                        if name in VARIANT_MODELS
                        else build_model(name, model_params.get(name))
                    ).fit(y_train, X_fold.loc[split.train])
                    preds[name] = model.predict(split.test, X_fold.loc[split.test])
                except Exception as exc:
                    logger.warning(
                        "fold %s: model %s failed (%s) — no score for this fold",
                        split.label,
                        name,
                        exc,
                    )
                    continue
                # point-only models raise NotImplementedError -> no CRPS
                with suppress(NotImplementedError):
                    qpreds[name] = model.predict_quantiles(
                        split.test, X_fold.loc[split.test], DEFAULT_QUANTILES
                    )
        for name in UNIVARIATE_MODELS:
            if name in skip:
                continue
            prog.context(model=name)
            try:
                model = build_model(name, model_params.get(name)).fit(y_train)
                preds[name] = model.predict(split.test)
            except Exception as exc:
                logger.warning(
                    "fold %s: model %s failed (%s) — no score for this fold",
                    split.label,
                    name,
                    exc,
                )
                continue
            # point-only models raise NotImplementedError -> no CRPS
            with suppress(NotImplementedError):
                qpreds[name] = model.predict_quantiles(
                    split.test, quantiles=DEFAULT_QUANTILES
                )
        # zero-shot TSFMs: exogenous columns only as known-future covariates
        exo_cols = exogenous_columns(manifest)
        for name in TSFM_MODELS:
            if name in skip:
                continue
            prog.context(model=name)
            try:
                X_tr = X_fold.loc[split.train][exo_cols] if X_fold is not None else None
                X_te = X_fold.loc[split.test][exo_cols] if X_fold is not None else None
                model = build_model(name, model_params.get(name)).fit(y_train, X_tr)
                preds[name] = model.predict(split.test, X_te)
            except Exception as exc:
                logger.warning(
                    "fold %s: model %s failed (%s) — no score for this fold",
                    split.label,
                    name,
                    exc,
                )
                continue
            with suppress(NotImplementedError):
                qpreds[name] = model.predict_quantiles(
                    split.test, X_te, DEFAULT_QUANTILES
                )
        for model, pred in preds.items():
            # D-1-only references (RTE prevision_j1, seasonal-naive sp=24):
            # with a longer horizon (D+7), score them on the first 24 h only
            if (
                model in ("rte_prevision_j1", "seasonal_naive_24")
                and len(split.test) > 24
            ):
                test_eval = split.test[:24]
            else:
                test_eval = split.test
            y_eval = y_test.loc[test_eval]
            fold = split.label
            rec = _score_pred(
                model,
                pred,
                qpreds.get(model),
                test_eval=test_eval,
                y_eval=y_eval,
                y_train=y_train,
                fold=fold,
            )
            if rec is None:
                continue
            if cfg.save_predictions:
                pred_rows.append(
                    pd.DataFrame(
                        {
                            "fold": fold,
                            "model": model,
                            "ts": test_eval,
                            "y_true": y_eval.to_numpy(),
                            "y_pred": pred.reindex(test_eval).to_numpy(),
                        }
                    )
                )
            records.append(rec)
            prog.advance(1, model=model)
    prog.close()
    return _write_outputs(cfg, records, pred_rows)


def _write_outputs(
    cfg: BacktestConfig, records: list[dict], pred_rows: list[pd.DataFrame]
) -> pd.DataFrame:
    """Summarize + write the summary table, raw fold records and predictions."""
    table = summarize(records)
    out_parquet = Path(cfg.out)
    write_table(table, out_parquet, out_parquet.with_suffix(".md"))
    logger.info("wrote %s and %s", out_parquet, out_parquet.with_suffix(".md"))
    if cfg.save_folds and records:
        folds_path = out_parquet.with_name(out_parquet.stem + ".folds.parquet")
        pd.DataFrame(records).to_parquet(folds_path, index=False)
        logger.info("wrote %s (%d fold records)", folds_path, len(records))
    if cfg.save_predictions and pred_rows:
        preds_path = out_parquet.with_name(out_parquet.stem + ".preds.parquet")
        preds = pd.concat(pred_rows, ignore_index=True)
        preds.to_parquet(preds_path, index=False)
        logger.info("wrote %s (%d rows)", preds_path, len(preds))
    return table


def _run_serve_config(
    cfg: BacktestConfig,
    y: pd.Series,
    ref: pd.Series,
    wx: pd.DataFrame,
    X: pd.DataFrame | None,
    manifest: dict | None,
    splits: list,
    model_params: dict[str, dict],
    skip: set[str],
) -> pd.DataFrame:
    """P1a: score the config the morning serve actually runs — freeze J-1 at
    ``serve_freeze_hour`` Paris, ``lag_rte_prevision_j1`` dropped when the
    freeze is 12:00 (RTE's D-1 forecast is published later on J-1), recursive
    predict over the contiguous block from as_of+1h, then slice the test day.

    Only what is actually served is evaluated: the RTE reference, the feature
    models and variants (recursive), and the TSFMs (block predict). Baselines
    and univariate stats models are not served and are skipped.
    """
    if X is None or manifest is None:
        raise ValueError("serve-config needs the feature table (just update)")
    drop = {c.strip() for c in cfg.drop_features.split(",") if c.strip()}
    if cfg.serve_freeze_hour == FREEZE_HOUR_PARIS:
        # at the 12:00 Paris freeze RTE's prevision_j1 for the target day is
        # not published yet — forecast.py drops it, so must the backtest
        drop.add("lag_rte_prevision_j1")
    columns = [c for c in X.columns if c not in drop]
    exo_cols = exogenous_columns(manifest)
    n_models = len(
        [n for n in (*FEATURE_MODELS, *VARIANT_MODELS, *TSFM_MODELS) if n not in skip]
    )
    n_models += 0 if "rte_prevision_j1" in skip else 1
    prog = Progress(
        total=len(splits) * max(1, n_models), desc="serve-config", unit="model·fold"
    )
    records: list[dict] = []
    pred_rows: list[pd.DataFrame] = []
    for split in splits:
        prog.context(fold=split.label)
        y_train = y.loc[split.train]
        y_test = y.loc[split.test]
        d1_test = split.test[: min(24, len(split.test))]
        as_of = freeze_as_of(split.test_start, hour=cfg.serve_freeze_hour)
        as_of, _gap = effective_as_of(as_of, y)
        # RTE's forecast masked to what is published at the freeze
        ref_avail = _available_ref(ref, as_of)
        y_train_s = y.loc[:as_of].iloc[-cfg.window_length :]
        X_train_s = apply_as_of(X, manifest, as_of).loc[y_train_s.index, columns]
        block = block_for(as_of, split.test)
        X_future = build_future_features(
            as_of=as_of,
            block=block,
            y=y,
            wx=wx,
            prevision_j1=ref_avail,
            columns=columns,
            horizon=cfg.horizon,
        )
        preds: dict[str, pd.Series] = {}
        qpreds: dict[str, pd.DataFrame] = {}
        if "rte_prevision_j1" not in skip:
            pred = predict_rte_prevision_j1(ref_avail, d1_test)
            preds["rte_prevision_j1"] = pred
            resid = (y_train - ref_avail.reindex(y_train.index)).dropna()
            qpreds["rte_prevision_j1"] = residual_quantiles(
                pred, resid, DEFAULT_QUANTILES
            )
        for name in (*FEATURE_MODELS, *VARIANT_MODELS):
            if name in skip:
                continue
            prog.context(model=name)
            try:
                model = (
                    build_variant(name, model_params)
                    if name in VARIANT_MODELS
                    else build_model(name, model_params.get(name))
                ).fit(y_train_s, X_train_s)
                pred_full, q_full = recursive_predict(
                    model,
                    y=y,
                    wx=wx,
                    prevision_j1=ref_avail,
                    as_of=as_of,
                    block=block,
                    columns=columns,
                    horizon=cfg.horizon,
                    quantiles=DEFAULT_QUANTILES,
                )
                preds[name] = pred_full.reindex(split.test)
                if q_full is not None:
                    qpreds[name] = q_full.reindex(split.test)
            except Exception as exc:
                logger.warning(
                    "fold %s: model %s failed (%s) — no score for this fold",
                    split.label,
                    name,
                    exc,
                )
                continue
        for name in TSFM_MODELS:
            if name in skip:
                continue
            prog.context(model=name)
            try:
                X_tr = X_train_s[exo_cols]
                X_te = X_future.loc[block][exo_cols]
                model = build_model(name, model_params.get(name)).fit(y_train_s, X_tr)
                preds[name] = model.predict(block, X_te).reindex(split.test)
                with suppress(NotImplementedError):
                    qpreds[name] = model.predict_quantiles(
                        block, X_te, DEFAULT_QUANTILES
                    ).reindex(split.test)
            except Exception as exc:
                logger.warning(
                    "fold %s: model %s failed (%s) — no score for this fold",
                    split.label,
                    name,
                    exc,
                )
                continue
        # shared scoring (same as the standard path)
        for model, pred in preds.items():
            if (
                model in ("rte_prevision_j1", "seasonal_naive_24")
                and len(split.test) > 24
            ):
                test_eval = split.test[:24]
            else:
                test_eval = split.test
            y_eval = y_test.loc[test_eval]
            fold = split.label
            rec = _score_pred(
                model,
                pred,
                qpreds.get(model),
                test_eval=test_eval,
                y_eval=y_eval,
                y_train=y_train,
                fold=fold,
            )
            if rec is None:
                continue
            records.append(rec)
            prog.advance(1, model=model)
            if cfg.save_predictions:
                pred_rows.append(
                    pd.DataFrame(
                        {
                            "fold": fold,
                            "model": model,
                            "ts": test_eval,
                            "y_true": y_eval.to_numpy(),
                            "y_pred": pred.reindex(test_eval).to_numpy(),
                        }
                    )
                )
    prog.close()
    return _write_outputs(cfg, records, pred_rows)

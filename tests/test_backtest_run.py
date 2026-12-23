"""Mini end-to-end backtest on SYNTHETIC data (no data/processed needed -> CI-safe)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hexaload.backtest import load as backtest_load
from hexaload.backtest.run import BacktestConfig, run
from hexaload.tuning.spaces import FEATURE_MODELS, TSFM_MODELS, UNIVARIATE_MODELS

ALL_MODELS = ",".join(FEATURE_MODELS + UNIVARIATE_MODELS + TSFM_MODELS)


@pytest.fixture
def synthetic_processed(tmp_path, monkeypatch):
    """Fake data/processed: hourly cons-def + weather, no TR tail, no features."""
    idx = pd.date_range("2026-10-01", periods=31 * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    t = np.arange(len(idx))
    conso = 50_000 + 5_000 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 50, len(idx))
    cons_def = pd.DataFrame(
        {
            "consommation": conso,
            # D-1 forecast = consumption 24h earlier (near-perfect on this signal)
            "prevision_j1": np.roll(conso, 24) + rng.normal(0, 30, len(idx)),
        },
        index=idx,
    )
    cons_def.index.name = "date_heure"
    cons_def.to_parquet(tmp_path / "eco2mix-national-cons-def-hourly.parquet")
    pd.DataFrame({"t2m": np.zeros(len(idx))}, index=idx).to_parquet(
        tmp_path / "openmeteo-icon_eu-hourly-national.parquet"
    )
    monkeypatch.setattr(
        backtest_load,
        "CONS_DEF_PARQUET",
        tmp_path / "eco2mix-national-cons-def-hourly.parquet",
    )
    monkeypatch.setattr(
        backtest_load,
        "WX_PARQUET",
        tmp_path / "openmeteo-icon_eu-hourly-national.parquet",
    )
    # absent on purpose: no real-time tail, no feature table -> baselines only
    monkeypatch.setattr(backtest_load, "TR_PARQUET", tmp_path / "missing-tr.parquet")
    monkeypatch.setattr(
        backtest_load, "FEATURES_PARQUET", tmp_path / "missing-features.parquet"
    )
    return tmp_path


def test_mini_backtest_baselines_only(tmp_path, synthetic_processed):
    cfg = BacktestConfig(
        start="2026-10-01",
        end="2026-11-01",
        horizon=24,
        window_length=24 * 20,
        step_length=24 * 5,
        skip=ALL_MODELS,
        out=str(tmp_path / "bt.parquet"),
    )
    table = run(cfg)
    assert set(table["model"]) == {
        "naive",
        "seasonal_naive_24",
        "seasonal_naive_168",
        "rte_prevision_j1",
    }
    assert (tmp_path / "bt.parquet").exists()
    assert (tmp_path / "bt.md").exists()
    # the near-perfect RTE reference beats the naive baseline on these folds
    mase = dict(zip(table["model"], table["mase_mean"], strict=True))
    assert mase["rte_prevision_j1"] < mase["naive"]


def test_fold_records_persisted_with_bias(tmp_path, synthetic_processed):
    """P1d: raw per-fold records (with bias) are written next to the summary."""
    cfg = BacktestConfig(
        start="2026-10-01",
        end="2026-11-01",
        horizon=24,
        window_length=24 * 20,
        step_length=24 * 5,
        skip=ALL_MODELS,
        out=str(tmp_path / "bt.parquet"),
    )
    run(cfg)
    folds = pd.read_parquet(tmp_path / "bt.folds.parquet")
    assert {"fold", "model", "mae", "rmse", "mase", "bias"} <= set(folds.columns)
    assert folds["model"].nunique() == 4
    assert folds["bias"].notna().all()
    # one row per fold x model
    assert len(folds) == folds.groupby(["fold", "model"]).ngroups


def test_save_predictions_long_format(tmp_path, synthetic_processed):
    """P1d: --save-predictions persists per-hour y_true/y_pred rows."""
    cfg = BacktestConfig(
        start="2026-10-01",
        end="2026-11-01",
        horizon=24,
        window_length=24 * 20,
        step_length=24 * 5,
        skip=ALL_MODELS,
        out=str(tmp_path / "bt.parquet"),
        save_predictions=True,
    )
    run(cfg)
    preds = pd.read_parquet(tmp_path / "bt.preds.parquet")
    assert {"fold", "model", "ts", "y_true", "y_pred"} <= set(preds.columns)
    assert len(preds) > 0
    # Paris-day folds: at the origin (23:00 Paris J-1) RTE's prevision_j1 for
    # the target day is already published (D-1 17:00 Paris) -> no NaN anywhere
    assert preds["y_pred"].notna().all()


def test_backtest_long_horizon_d1_references_scored_on_24h(
    tmp_path, synthetic_processed
):
    """h=48 (D+2-style): seasonal-naive sp=24 would read the future beyond 24 h —
    it and the RTE reference must be scored on the first 24 h of each block,
    without tripping the anti-leakage assertion."""
    cfg = BacktestConfig(
        start="2026-10-01",
        end="2026-11-01",
        horizon=48,
        window_length=24 * 20,
        step_length=24 * 5,
        skip=ALL_MODELS,
        out=str(tmp_path / "bt48.parquet"),
    )
    table = run(cfg)
    assert set(table["model"]) == {
        "naive",
        "seasonal_naive_24",
        "seasonal_naive_168",
        "rte_prevision_j1",
    }
    assert table["mase_mean"].notna().all()


def _score_inputs(n: int = 24):
    """Index, y_eval and a long-enough y_train for the MASE scale (sp=24)."""
    idx = pd.date_range("2026-01-20", periods=n, freq="h", tz="UTC")
    y_eval = pd.Series(50_000.0 + np.arange(n), index=idx)
    y_train = pd.Series(
        50_000.0 + np.arange(24 * 30),
        index=pd.date_range("2025-12-21", periods=24 * 30, freq="h", tz="UTC"),
    )
    return idx, y_eval, y_train


def test_score_pred_full_block() -> None:
    from hexaload.backtest.run import _score_pred

    idx, y_eval, y_train = _score_inputs()
    rec = _score_pred(
        "m",
        y_eval + 100.0,
        None,
        test_eval=idx,
        y_eval=y_eval,
        y_train=y_train,
        fold="2026-01-20",
    )
    assert rec is not None
    assert rec["n_scored"] == rec["n_hours"] == 24
    assert rec["mae"] == pytest.approx(100.0)
    assert "crps" not in rec


def test_score_pred_partial_nan_is_explicit(caplog) -> None:
    """NaN predictions must not be dropped silently: warn + record n_scored."""
    import logging

    from hexaload.backtest.run import _score_pred

    idx, y_eval, y_train = _score_inputs()
    pred = y_eval + 100.0
    pred.iloc[:5] = np.nan
    with caplog.at_level(logging.WARNING, logger="hexaload.backtest"):
        rec = _score_pred(
            "m",
            pred,
            None,
            test_eval=idx,
            y_eval=y_eval,
            y_train=y_train,
            fold="2026-01-20",
        )
    assert rec is not None
    assert rec["n_scored"] == 19 and rec["n_hours"] == 24
    assert rec["mae"] == pytest.approx(100.0)
    assert "scored on 19/24 hours" in caplog.text


def test_score_pred_all_nan_skips(caplog) -> None:
    import logging

    from hexaload.backtest.run import _score_pred

    idx, y_eval, y_train = _score_inputs()
    pred = pd.Series(np.nan, index=idx)
    with caplog.at_level(logging.WARNING, logger="hexaload.backtest"):
        rec = _score_pred(
            "m",
            pred,
            None,
            test_eval=idx,
            y_eval=y_eval,
            y_train=y_train,
            fold="2026-01-20",
        )
    assert rec is None
    assert "no prediction" in caplog.text


def test_score_pred_nan_quantiles_drop_crps_only(caplog) -> None:
    import logging

    from hexaload.backtest.run import _score_pred

    idx, y_eval, y_train = _score_inputs()
    q = pd.DataFrame({"q0.05": y_eval - 500.0, "q0.95": y_eval + 500.0}, index=idx)
    q.iloc[0, 0] = np.nan
    with caplog.at_level(logging.WARNING, logger="hexaload.backtest"):
        rec = _score_pred(
            "m",
            y_eval,
            q,
            test_eval=idx,
            y_eval=y_eval,
            y_train=y_train,
            fold="2026-01-20",
        )
    assert rec is not None
    assert "crps" not in rec
    assert "NaN quantiles" in caplog.text

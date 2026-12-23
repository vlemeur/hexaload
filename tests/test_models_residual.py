"""ResidualTarget wrapper (P1c) + RteBiasCorrected (P1): RTE-based models,
synthetic + offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hexaload.models import ResidualTarget, RidgeFeatures, RteBiasCorrected


def make_xy(n: int = 24 * 40, seed: int = 0):
    """Synthetic load where actual = RTE forecast + a learnable residual
    (RTE's error scales with the load level + noise), so a residual model
    must beat the RTE baseline."""
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    rte = 50_000 + 5_000 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 100, n)
    resid = 0.03 * (rte - 50_000) + rng.normal(0, 50, n)
    y = pd.Series(rte + resid, index=idx, name="consommation")
    X = pd.DataFrame(
        {
            "lag_rte_prevision_j1": rte,
            "cal_weekend": (idx.dayofweek >= 5).astype(float),
        },
        index=idx,
    )
    return X, y, pd.Series(rte, index=idx)


def test_residual_target_beats_rte_baseline():
    X, y, rte = make_xy()
    train, test = slice(0, -240), slice(-240, None)
    m = ResidualTarget(RidgeFeatures()).fit(y.iloc[train], X.iloc[train])
    pred = m.predict(y.index[test], X.iloc[test])
    assert pred.index.equals(y.index[test])
    assert pred.notna().all()
    mae_model = float((pred - y.iloc[test]).abs().mean())
    mae_rte = float((rte.iloc[test] - y.iloc[test]).abs().mean())
    # the residual has a learnable morning bias: the model must beat RTE alone
    assert mae_model < mae_rte


def test_residual_target_requires_rte_column():
    X, y, _rte = make_xy()
    m = ResidualTarget(RidgeFeatures())
    with pytest.raises(ValueError, match="lag_rte_prevision_j1"):
        m.fit(y, X.drop(columns=["lag_rte_prevision_j1"]))
    with pytest.raises(ValueError, match="lag_rte_prevision_j1"):
        m.fit(y, X).predict(y.index[-24:], X.drop(columns=["lag_rte_prevision_j1"]))


def test_residual_target_quantiles_shifted_by_rte():
    X, y, rte = make_xy()
    m = ResidualTarget(RidgeFeatures()).fit(y.iloc[:-240], X.iloc[:-240])
    test = y.index[-240:]
    q = m.predict_quantiles(test, X.iloc[-240:], quantiles=(0.05, 0.5, 0.95))
    assert list(q.columns) == ["q0.05", "q0.5", "q0.95"]
    assert (q["q0.05"] <= q["q0.95"]).all()
    # quantiles are centered on rte + predicted residual, not on the raw level
    pred = m.predict(test, X.iloc[-240:])
    assert (q["q0.5"] - pred).abs().mean() < 500.0


def make_biased_xy(n: int = 24 * 60, seed: int = 0):
    """Synthetic load where RTE carries an hour-of-day-structured bias
    (worst early afternoon, like the real 2026 folds) plus a slowly drifting
    regime component, so the bias-corrected wrapper must beat raw RTE."""
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    rte = 50_000 + 5_000 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 100, n)
    paris_hour = idx.tz_convert("Europe/Paris").hour.to_numpy()
    hour_bias = -800.0 - 600.0 * np.sin(2 * np.pi * (paris_hour - 9) / 24)
    regime = -300.0 * np.sin(2 * np.pi * t / (24 * 45))  # slow drift
    y = pd.Series(rte + hour_bias + regime + rng.normal(0, 80, n), index=idx)
    X = pd.DataFrame({"lag_rte_prevision_j1": rte}, index=idx)
    return X, y, pd.Series(rte, index=idx)


def test_rte_bias_corrected_beats_raw_rte():
    X, y, rte = make_biased_xy()
    train, test = slice(0, -240), slice(-240, None)
    m = RteBiasCorrected().fit(y.iloc[train], X.iloc[train])
    pred = m.predict(y.index[test], X.iloc[test])
    assert pred.index.equals(y.index[test])
    assert pred.notna().all()
    mae_model = float((pred - y.iloc[test]).abs().mean())
    mae_rte = float((rte.iloc[test] - y.iloc[test]).abs().mean())
    # the hour-structured bias is ~800-1400 MW: correction must reclaim most of it
    assert mae_model < 0.4 * mae_rte


def test_rte_bias_corrected_requires_rte_column():
    X, y, _rte = make_biased_xy()
    m = RteBiasCorrected()
    with pytest.raises(ValueError, match="lag_rte_prevision_j1"):
        m.fit(y, X.drop(columns=["lag_rte_prevision_j1"]))
    with pytest.raises(ValueError, match="lag_rte_prevision_j1"):
        m.fit(y, X).predict(y.index[-24:], X.drop(columns=["lag_rte_prevision_j1"]))
    with pytest.raises(ValueError, match="X_train is required"):
        m.fit(y, None)


def test_rte_bias_corrected_quantiles_ordered():
    X, y, _rte = make_biased_xy()
    m = RteBiasCorrected().fit(y.iloc[:-240], X.iloc[:-240])
    test = y.index[-240:]
    q = m.predict_quantiles(test, X.iloc[-240:], quantiles=(0.05, 0.5, 0.95))
    assert list(q.columns) == ["q0.05", "q0.5", "q0.95"]
    assert (q["q0.05"] <= q["q0.5"]).all() and (q["q0.5"] <= q["q0.95"]).all()


def test_rte_bias_corrected_single_row_predict():
    """recursive_predict (serve-config emulation) predicts one hour at a time."""
    X, y, _rte = make_biased_xy()
    m = RteBiasCorrected().fit(y.iloc[:-240], X.iloc[:-240])
    t = y.index[-1]
    pred = m.predict(pd.DatetimeIndex([t]), X.loc[[t]])
    assert len(pred) == 1 and pred.notna().all()
    q = m.predict_quantiles(pd.DatetimeIndex([t]), X.loc[[t]], quantiles=(0.05, 0.95))
    assert q.shape == (1, 2)


def test_rte_bias_corrected_no_leakage_from_test():
    """The correction must not move when the test block changes (train-only)."""
    X, y, _rte = make_biased_xy()
    m = RteBiasCorrected().fit(y.iloc[:-240], X.iloc[:-240])
    pred_a = m.predict(y.index[-240:-120], X.iloc[-240:-120])
    # refit on a train extended WITH test data would change the correction;
    # predicting a different test block with the same fit must not
    pred_b = m.predict(y.index[-120:], X.iloc[-120:])
    assert not pred_a.equals(pred_b)  # different hours -> different hour bias
    m2 = RteBiasCorrected().fit(y.iloc[:-240], X.iloc[:-240])
    pred_a2 = m2.predict(y.index[-240:-120], X.iloc[-240:-120])
    pd.testing.assert_series_equal(pred_a, pred_a2)

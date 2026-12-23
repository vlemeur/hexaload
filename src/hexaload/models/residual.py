"""Residual-target wrapper: learn RTE's forecast error instead of the level.

``ResidualTarget(inner, rte_col)`` fits ``inner`` on the residual
``y - X[rte_col]`` — RTE's D-1 forecast for the target hour, carried by the
feature table as ``lag_rte_prevision_j1`` — and reconstructs the level
forecast as ``X_future[rte_col] + predicted residual``. The inner model keeps
all feature columns (including the RTE forecast level: the residual can depend
on it).

Why: ``lag_rte_prevision_j1`` is by far the dominant feature of the GBMs
(dropping it costs ~0.16 MASE, see the norte backtest), so most of the
learnable signal is RTE's *error*, not the level. Learning the residual
directly spends the model capacity on that error.

Requires the RTE column at predict time: it is available on backtest test
blocks and at the 17:00 Paris serve freeze, but NOT at the 12:00 freeze (RTE
publishes prevision_j1 later on J-1) — there this model fails loud.

Quantiles are the inner residual quantiles shifted by the RTE point forecast
(v1 approximation: RTE's forecast is treated as certain).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hexaload.features.calendar import TZ_PARIS
from hexaload.metrics import quantile_frame

from .base import DEFAULT_QUANTILES, BaseForecaster


class ResidualTarget(BaseForecaster):
    """Wrap a feature model to train on ``y - rte`` and predict ``rte + resid``."""

    def __init__(
        self, inner: BaseForecaster, *, rte_col: str = "lag_rte_prevision_j1"
    ) -> None:
        self._inner = inner
        self._rte_col = rte_col

    def _rte(self, X: pd.DataFrame, index: pd.Index) -> pd.Series:
        if self._rte_col not in X.columns:
            raise ValueError(
                f"{type(self).__name__} needs the {self._rte_col!r} column (RTE's "
                "D-1 forecast) — unavailable at the 12:00 Paris freeze; use the "
                "17:00 freeze or a backtest fold"
            )
        return X[self._rte_col].reindex(index)

    def fit(
        self, y_train: pd.Series, X_train: pd.DataFrame | None = None
    ) -> ResidualTarget:
        if X_train is None:
            raise ValueError(
                f"{type(self).__name__} is feature-based: X_train is required"
            )
        rte = self._rte(X_train, X_train.index)
        resid = (y_train.reindex(X_train.index) - rte).dropna()
        if resid.empty:
            raise ValueError(f"{type(self).__name__}: no usable residual rows")
        self._inner.fit(resid, X_train.loc[resid.index])
        return self

    def predict(
        self, test: pd.Index, X_future: pd.DataFrame | None = None
    ) -> pd.Series:
        if X_future is None:
            raise ValueError(
                f"{type(self).__name__} is feature-based: X_future is required"
            )
        test = pd.DatetimeIndex(test)
        rte = self._rte(X_future, test)
        resid_pred = self._inner.predict(test, X_future)
        return (rte + resid_pred.reindex(test)).rename("y_pred")

    def predict_quantiles(
        self,
        test: pd.Index,
        X_future: pd.DataFrame | None = None,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> pd.DataFrame:
        if X_future is None:
            raise ValueError(
                f"{type(self).__name__} is feature-based: X_future is required"
            )
        test = pd.DatetimeIndex(test)
        q = self._inner.predict_quantiles(test, X_future, quantiles)
        rte = self._rte(X_future, test)
        return q.add(rte, axis=0)


class RteBiasCorrected(BaseForecaster):
    """RTE D-1 forecast + train-only bias correction (no inner model).

    RTE's ``prevision_j1`` carries a systematic, hour-of-day-structured bias
    on 2026 folds (mean ~ -700 MW, worst early afternoon; the level varies
    fold to fold). The correction has two train-only components:

    - **hour bias**: mean residual ``y - rte`` per Paris hour over the whole
      train fold (the stable structure);
    - **regime EWMA**: EWMA (``alpha``) of the last ``val_hours`` residuals
      *net of the hour bias* — captures the recent regime deviation.

    ``predict = rte + hour_bias[paris_hour(t)] + ewma``. Quantiles are
    split-conformal: empirical quantiles of the corrected train-tail
    residuals, shifted by the corrected point forecast.

    Same availability constraint as :class:`ResidualTarget`: needs the RTE
    column (backtest test blocks, 17:00 Paris serve; fails loud at 12:00).
    """

    def __init__(
        self,
        *,
        rte_col: str = "lag_rte_prevision_j1",
        val_hours: int = 24 * 14,
        alpha: float = 0.1,
    ) -> None:
        self._rte_col = rte_col
        self._val_hours = int(val_hours)
        self._alpha = float(alpha)
        self._hour_bias: pd.Series | None = None
        self._ewma = 0.0
        self._resid: np.ndarray | None = None

    def _rte(self, X: pd.DataFrame, index: pd.Index) -> pd.Series:
        if X is None or self._rte_col not in X.columns:
            raise ValueError(
                f"{type(self).__name__} needs the {self._rte_col!r} column (RTE's "
                "D-1 forecast) — unavailable at the 12:00 Paris freeze; use the "
                "17:00 freeze or a backtest fold"
            )
        return X[self._rte_col].reindex(index)

    def _paris_hours(self, index: pd.Index) -> np.ndarray:
        return pd.DatetimeIndex(index).tz_convert(TZ_PARIS).hour.to_numpy()

    def fit(
        self, y_train: pd.Series, X_train: pd.DataFrame | None = None
    ) -> RteBiasCorrected:
        if X_train is None:
            raise ValueError(
                f"{type(self).__name__} is feature-based: X_train is required"
            )
        rte = self._rte(X_train, X_train.index)
        resid = (y_train.reindex(X_train.index) - rte).dropna()
        if resid.empty:
            raise ValueError(f"{type(self).__name__}: no usable residual rows")
        hours = self._paris_hours(resid.index)
        # stable hour-of-day structure over the full train fold
        by_hour = resid.groupby(hours).mean()
        self._hour_bias = by_hour.reindex(range(24)).fillna(float(resid.mean()))
        # recent regime: EWMA of tail residuals net of the hour bias
        tail = resid.iloc[-self._val_hours :]
        net = (
            tail.to_numpy()
            - self._hour_bias.loc[self._paris_hours(tail.index)].to_numpy()
        )
        c = float(net[0])
        for r in net[1:]:
            c = self._alpha * float(r) + (1.0 - self._alpha) * c
        self._ewma = c
        # calibration residuals for the conformal quantiles (train tail only)
        self._resid = net - self._ewma
        return self

    def _correction(self, index: pd.Index) -> np.ndarray:
        if self._hour_bias is None:
            raise RuntimeError("call fit() before predict()")
        return self._hour_bias.loc[self._paris_hours(index)].to_numpy() + self._ewma

    def predict(
        self, test: pd.Index, X_future: pd.DataFrame | None = None
    ) -> pd.Series:
        test = pd.DatetimeIndex(test)
        rte = self._rte(X_future, test)
        return pd.Series(
            rte.to_numpy() + self._correction(test), index=test, name="y_pred"
        )

    def predict_quantiles(
        self,
        test: pd.Index,
        X_future: pd.DataFrame | None = None,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> pd.DataFrame:
        if self._resid is None:
            raise RuntimeError("call fit() before predict_quantiles()")
        return quantile_frame(self.predict(test, X_future), self._resid, quantiles)

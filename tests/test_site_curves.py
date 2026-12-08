"""site_curves script on SYNTHETIC data (CI-safe: no data/processed, no network).

The script scores the PUBLISHED forecast JSONs against actuals — no model
inference. Covered: day without published JSON absent from the window,
published day without actuals excluded, partial day (partial/n_actual_hours),
old JSON without freeze_hour/drop_features, --skip-if-fresh, strict JSON
output, and MASE coincidence with the monitoring (score_live.daily_scores).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hexaload.backtest import load as backtest_load
from hexaload.monitoring.score_live import daily_scores

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sc = load_script("site_curves")

PARIS = "Europe/Paris"
# y covers 2026-11-19 00:00 UTC .. 2026-11-25 22:00 UTC (day 26 has no actuals)
IDX = pd.date_range("2026-11-19", periods=7 * 24 - 1, freq="h", tz="UTC")
PUBLISHED = ["2026-11-22", "2026-11-23", "2026-11-25", "2026-11-26"]


def _y() -> pd.Series:
    rng = np.random.default_rng(0)
    t = np.arange(len(IDX))
    conso = 50_000 + 5_000 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 50, len(IDX))
    y = pd.Series(conso, index=IDX)
    # 2026-11-23 18:00-23:00 UTC missing -> partial day
    y.loc["2026-11-23 18:00":"2026-11-23 23:00"] = np.nan
    return y


def pin_today(monkeypatch, iso_utc: str) -> None:
    real_pd = sc.pd

    class TSProxy(real_pd.Timestamp):
        @classmethod
        def now(cls, tz=None):
            return real_pd.Timestamp(iso_utc, tz=tz or "UTC")

    class PdProxy:
        def __getattr__(self, name):
            if name == "Timestamp":
                return TSProxy
            return getattr(real_pd, name)

    monkeypatch.setattr(sc, "pd", PdProxy())


def _write_forecast(
    forecasts: Path, date_str: str, y: pd.Series, *, with_fields: bool = False
):
    test = sc.day_test_index(date_str)
    actual = y.reindex(test)
    median = [float(v) + 137.0 if pd.notna(v) else 50_000.0 for v in actual]
    payload = {
        "date": date_str,
        "as_of": str(
            pd.Timestamp(date_str, tz="UTC")
            - pd.Timedelta(days=1)
            + pd.Timedelta(hours=16)
        ),
        "horizon_h": 24,
        "models": {
            "hgb_features_ewma_mondrian": {
                "median": median,
                "q05": [m - 100.0 for m in median],
                "q95": [m + 100.0 for m in median],
                "median_d7": median,  # unused by the scorer
            }
        },
        "rte_d1": [float(v) if pd.notna(v) else None for v in actual],
    }
    if with_fields:
        payload["freeze_hour"] = 17
        payload["drop_features"] = []
    (forecasts / f"{date_str}.json").write_text(json.dumps(payload) + "\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    y = _y()
    ref = y.shift(24)  # prevision_j1 ~ persistence
    cons_def = pd.DataFrame({"consommation": y, "prevision_j1": ref}, index=IDX)
    cons_def.index.name = "date_heure"
    cons_def.to_parquet(tmp_path / "cons-def.parquet")
    wx = pd.DataFrame({"temperature_2m_c": np.full(len(IDX), 8.0)}, index=IDX)
    wx.index.name = "date_heure_utc"
    wx.to_parquet(tmp_path / "wx.parquet")
    monkeypatch.setattr(
        backtest_load, "CONS_DEF_PARQUET", tmp_path / "cons-def.parquet"
    )
    monkeypatch.setattr(backtest_load, "WX_PARQUET", tmp_path / "wx.parquet")
    monkeypatch.setattr(backtest_load, "TR_PARQUET", tmp_path / "missing-tr.parquet")

    forecasts = tmp_path / "forecasts"
    forecasts.mkdir()
    for d in PUBLISHED:
        _write_forecast(forecasts, d, y)
    (forecasts / "index.json").write_text(json.dumps({"dates": PUBLISHED}) + "\n")
    monkeypatch.setattr(sc, "FORECASTS", forecasts)
    monkeypatch.setattr(sc, "OUT", tmp_path / "accuracy.json")
    pin_today(monkeypatch, "2026-11-27 12:00:00+00:00")
    return tmp_path, y, forecasts


def run_main(monkeypatch, *extra: str) -> int:
    monkeypatch.setattr("sys.argv", ["site_curves.py", *extra])
    return sc.main()


def read_out(tmp_path) -> dict:
    raw = (tmp_path / "accuracy.json").read_text()
    assert raw.endswith("\n")
    # strict: no NaN/Infinity literals
    json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    return json.loads(raw)


def test_window_is_published_days_with_actuals(env, monkeypatch):
    tmp_path, _y, _fc = env
    assert run_main(monkeypatch) == 0
    out = read_out(tmp_path)
    # 2026-11-24 has actuals but NO published JSON -> absent
    # 2026-11-26 is published but has NO actuals -> absent
    assert [d["date"] for d in out["days"]] == [
        "2026-11-22",
        "2026-11-23",
        "2026-11-25",
    ]


def test_partial_day_is_flagged_and_scored_on_available_hours(env, monkeypatch):
    tmp_path, _y, _fc = env
    assert run_main(monkeypatch) == 0
    out = read_out(tmp_path)
    day23 = next(d for d in out["days"] if d["date"] == "2026-11-23")
    assert day23["partial"] is True
    # test block of 2026-11-23 (Paris) = 11-22 23:00Z .. 11-23 22:00Z; the NaN
    # slice 18:00-23:00Z overlaps it on 18:00-22:00Z -> 5 missing hours
    assert day23["n_actual_hours"] == 19
    assert sum(v is None for v in day23["actual"]) == 5
    assert all(math.isfinite(v) for v in day23["mase"].values())
    day22 = next(d for d in out["days"] if d["date"] == "2026-11-22")
    assert day22["partial"] is False and day22["n_actual_hours"] == 24


def test_old_json_without_freeze_fields(env, monkeypatch):
    tmp_path, _y, _fc = env
    assert run_main(monkeypatch) == 0
    out = read_out(tmp_path)
    # as_of = J-1 16:00 UTC = 17:00 Paris (CET) -> freeze_hour 17,
    # no drops (pre-fix JSON)
    for d in out["days"]:
        assert d["freeze_hour"] == 17
        assert d["drop_features"] == []


def test_new_json_fields_are_kept(env, monkeypatch):
    tmp_path, y, forecasts = env
    _write_forecast(forecasts, "2026-11-25", y, with_fields=True)
    p = forecasts / "2026-11-25.json"
    j = json.loads(p.read_text())
    j["freeze_hour"] = 12
    j["drop_features"] = ["lag_rte_prevision_j1"]
    p.write_text(json.dumps(j) + "\n")
    assert run_main(monkeypatch) == 0
    out = read_out(tmp_path)
    day25 = next(d for d in out["days"] if d["date"] == "2026-11-25")
    assert day25["freeze_hour"] == 12
    assert day25["drop_features"] == ["lag_rte_prevision_j1"]


def test_crps_approximated_from_committed_quantiles(env, monkeypatch):
    tmp_path, _y, _fc = env
    assert run_main(monkeypatch) == 0
    out = read_out(tmp_path)
    for d in out["days"]:
        for name, m in d["models"].items():
            assert "q05" in m and "q95" in m
            assert d["crps"][name] == pytest.approx(d["crps"][name])  # finite
            assert math.isfinite(d["crps"][name]) and d["crps"][name] > 0


def test_skip_if_fresh_is_idempotent_and_reacts_to_new_day(env, monkeypatch):
    tmp_path, y, forecasts = env
    assert run_main(monkeypatch, "--skip-if-fresh") == 0
    first = (tmp_path / "accuracy.json").read_text()
    assert run_main(monkeypatch, "--skip-if-fresh") == 0
    assert (tmp_path / "accuracy.json").read_text() == first  # untouched
    # a newly published day with actuals makes the file stale
    _write_forecast(forecasts, "2026-11-24", y)
    dates = sorted(
        json.loads((forecasts / "index.json").read_text())["dates"] + ["2026-11-24"]
    )
    (forecasts / "index.json").write_text(json.dumps({"dates": dates}) + "\n")
    assert run_main(monkeypatch, "--skip-if-fresh") == 0
    out = read_out(tmp_path)
    assert "2026-11-24" in [d["date"] for d in out["days"]]


def test_mase_coincides_with_monitoring(env, monkeypatch):
    tmp_path, y, forecasts = env
    assert run_main(monkeypatch) == 0
    out = {d["date"]: d for d in read_out(tmp_path)["days"]}
    ref = y.shift(24)
    mon = daily_scores(forecasts, y, ref).set_index("date")
    for date_str, day in out.items():
        for name in day["mase"]:
            if name == "rte_prevision_j1":
                assert day["mase"][name] == pytest.approx(mon.loc[date_str, "rte_mase"])
            else:
                assert day["mase"][name] == pytest.approx(
                    mon.loc[date_str, f"{name}__mase"]
                )

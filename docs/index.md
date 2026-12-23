# hexaload

National French electricity load, forecast **day-ahead (D-1)** from RTE's open
data (eco2mix national, hourly, UTC) — and benchmarked against **RTE's own D-1
forecast**, walk-forward only: 2026 hold-out, 12 folds on Paris days, sliding
365-day train window, no random split, anti-leakage by construction.
Full 2023→2026 backtests are being regenerated under this geometry.

<div class="stat-cards">
  <div class="stat"><div class="stat-num">−52%</div><div class="stat-label">MASE vs RTE's D-1 on the 2026 hold-out (Timestral 0.248 vs RTE 0.515, 12 folds)</div></div>
  <div class="stat"><div class="stat-num">0.248</div><div class="stat-label">MASE on the 2026 hold-out — 12 folds, scored once, tuned params</div></div>
  <div class="stat"><div class="stat-num">434 MW</div><div class="stat-label">CRPS on the 2026 hold-out (Timestral), 90% intervals included</div></div>
</div>

## Results on 2026 (hold-out)

<div id="holdout-table">Loading…</div>

Tuning studies and the metric formulas live on the [Methodology](method.md) page.
Full 2023→2026 backtest tables are being regenerated.

## How it works

<div class="card-grid">
  <div class="card"><h3>1 · Collect</h3><p>RTE eco2mix consumption (hourly, UTC) + Open-Meteo weather forecasts, cached on disk. Only the daily job goes to the network.</p></div>
  <div class="card"><h3>2 · Freeze</h3><p>Each fold uses only what was known at its origin: load lags are masked delay-aware, RTE's forecast by its publication time (17:00 Paris D-1); weather enters only as archived forecasts, never observations.</p></div>
  <div class="card"><h3>3 · Forecast</h3><p>Baselines → ridge / HGB / XGB → AutoETS / Theta → deep from scratch (MLP, RNN, TCN, N-HiTS, PatchTST) → zero-shot foundation models (Timestral, Chronos-Bolt), all with 19-quantile intervals.</p></div>
  <div class="card"><h3>4 · Judge</h3><p>Walk-forward is the only judge, RTE prevision_j1 the absolute reference, the 2026 hold-out scored once.</p></div>
</div>

## Forecast — tomorrow (D-1)

Published daily by the `forecast` GitHub Action (~11:50 Paris). This section
reads a JSON file client-side, so a daily push updates it without a rebuild.

<div id="forecast-charts">Loading…</div>

## Accuracy — the last 7 days, each forecast made at D-1

For each of the last 7 days: the same D-1 forecast (h=24) the models would
have published the day before — the daily job freezes at 12:00 Paris (11:50
run) then refreshes at 17:00 (17:50 run, once RTE's D-1 is out) — against
actuals and RTE's D-1 forecast. Feature models (ridge/HGB/XGB) are predicted
hour by hour over the gap between freeze and target day, feeding their own
predictions back as lags — the same recursive scheme the daily job uses.
Where RTE's forecast is not yet available at the 12:00 freeze, the models
use the 24 h load lag as its proxy.

> Live status (Dec 2026). During the late-November cold snap the published
> forecasts degraded: the exogenous-only TSFM under-forecast the load-level
> shift (mean bias up to -2.8 GW, MASE up to 1.7), while the GBM hit a
> train/serve skew — its RTE-forecast feature is masked at the 12:00 freeze,
> ahead of RTE's publication. Both quantified; fixes: a no-RTE-feature GBM
> served at the morning freeze, and Pages rebuilds on data pushes so this
> window stays current. Backtest results above remain the reference benchmark.

<div id="accuracy-chart">Loading…</div>

<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<script src="js/hexaload.js"></script>
<script>
  renderHoldout(document.getElementById("holdout-table"));
  renderForecast(document.getElementById("forecast-charts"));
  renderAccuracy(document.getElementById("accuracy-chart"));
</script>

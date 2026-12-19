# Sales Forecasting

Two from-scratch forecasters for daily sales, compared honestly with a
**rolling-origin backtest** (no single lucky train/test split):

1. **Holt-Winters** additive exponential smoothing (level + trend + weekly
   seasonality), smoothing parameters chosen by grid search.
2. **Lag-feature ridge regression**: lags 1/7/14/28, rolling means, trend,
   annual Fourier terms, day-of-week dummies and a promo flag; multi-step
   forecasts are recursive (each forecast feeds back as history).

A seasonal-naive baseline (repeat last week) is included so "good" has a
reference point.

## Data (synthetic)

910 days (2024-01-01 to 2026-06-28), mean daily
sales 1,402, generated in `src/data.py` as
trend x weekly seasonality x annual seasonality x promotion lift x noise.
**Not** real store data; the known structure makes the backtest a check of
method, not a claim about any business.

## Backtest design

6 origins spaced 28 days apart; at each
origin the models train only on earlier data and forecast the next
28 days. Lag features use only values strictly before the
forecast day (unit-tested for leakage). The promo flag for future days is
treated as known-in-advance (promotions are planned), which favours the
ridge model slightly -- see Limitations.

## Results (pooled over all origins)

| Model | MAPE | RMSE |
|---|---|---|
| Holt-Winters | 11.07% | 260.6 |
| Lag-feature ridge | 7.32% | 195.4 |
| Seasonal naive | 13.14% | 345.0 |

Lowest MAPE: **lag ridge**. Per-origin MAPE:

| Origin | Holt-Winters | Lag ridge | Seasonal naive |
|---|---|---|---|
| 2026-01-12 | 11.02% | 5.96% | 12.73% |
| 2026-02-09 | 13.64% | 9.26% | 14.40% |
| 2026-03-09 | 11.91% | 7.54% | 14.86% |
| 2026-04-06 | 13.26% | 6.57% | 19.67% |
| 2026-05-04 | 8.23% | 7.95% | 10.15% |
| 2026-06-01 | 8.36% | 6.63% | 7.06% |

Holt-Winters parameters on the full series: alpha=0.05,
beta=0.05, gamma=0.05, period=7.
Mean forecast for the next 28 days: Holt-Winters
1,946 vs lag ridge
1,845 per day. Full detail in
`results.json`.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests     # unit tests
```

## What full ARIMA / gradient boosting would add

- **ARIMA/SARIMA** would model autocorrelation in the residuals explicitly
  (e.g. a promo or weather shock echoing for a few days) and give
  statistically grounded prediction intervals; Holt-Winters is actually a
  special case of an exponential-smoothing state-space model, so the gain
  is mostly in residual diagnostics and interval calibration.
- **Gradient boosting on lag/calendar features** would capture nonlinear
  interactions ridge cannot (promo lift depending on weekday, saturation
  at high trend), usually at the cost of extrapolation: trees cannot
  project a trend beyond the training range, so detrending or a hybrid
  (boosting on Holt-Winters residuals) is the usual production pattern.
- Either way, exogenous variables (price, holidays, weather, marketing
  spend) would matter more than the choice between these model families.

## Limitations

- Synthetic series with clean weekly/annual structure flatters both
  methods; real retail data has holidays, stockouts, price changes and
  level shifts.
- Recursive ridge forecasts compound their own errors over 28 days; direct
  per-horizon models would trade that for 28 separate fits.
- Future promo flags are assumed known; if promotions are not planned
  28 days out, the ridge numbers here are optimistic.
- MAPE penalises over-forecasts asymmetrically; a business should also
  track bias and a cost-weighted error (stockout vs. overstock).

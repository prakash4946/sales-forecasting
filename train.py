"""Rolling-origin backtest: Holt-Winters vs lag ridge vs seasonal naive.

Each origin trains only on data before it and forecasts the next
``HORIZON`` days. Usage: python3 train.py (writes results.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data import generate_daily_sales
from src.model import (HoltWinters, LagRidgeForecaster, mape, rmse,
                       seasonal_naive_forecast)

HORIZON = 28
N_ORIGINS = 6
ORIGIN_STEP = 28


def backtest(frame):
    sales = frame["sales"].to_numpy()
    dow = frame["dayofweek"].to_numpy()
    promo = frame["promo"].to_numpy()
    last_origin = len(frame) - HORIZON
    origins = [last_origin - i * ORIGIN_STEP for i in reversed(range(N_ORIGINS))]
    per_origin = []
    pooled = {"holt_winters": [], "lag_ridge": [], "seasonal_naive": []}
    actuals = []
    for origin in origins:
        y_train, y_true = sales[:origin], sales[origin:origin + HORIZON]
        hw = HoltWinters(period=7).fit(y_train).forecast(HORIZON)
        ridge = LagRidgeForecaster(alpha=10.0).fit(
            y_train, dow[:origin], promo[:origin])
        ridge_pred = ridge.forecast(HORIZON, future_promo=promo[origin:origin + HORIZON])
        naive = seasonal_naive_forecast(y_train, HORIZON)
        actuals.extend(y_true.tolist())
        row = {"origin_date": str(frame["date"].iloc[origin].date()),
               "train_days": int(origin)}
        for name, pred in [("holt_winters", hw), ("lag_ridge", ridge_pred),
                           ("seasonal_naive", naive)]:
            pooled[name].extend(pred.tolist())
            row[name] = {"mape_pct": round(mape(y_true, pred), 3),
                         "rmse": round(rmse(y_true, pred), 2)}
        per_origin.append(row)
    actuals = np.array(actuals)
    summary = {name: {"mape_pct": round(mape(actuals, np.array(pred)), 3),
                      "rmse": round(rmse(actuals, np.array(pred)), 2)}
               for name, pred in pooled.items()}
    return origins, per_origin, summary


def main() -> dict:
    frame = generate_daily_sales(n_days=910, seed=42)
    origins, per_origin, summary = backtest(frame)

    # Final models on all data, forecast the next 28 days (promo unknown -> 0).
    hw = HoltWinters(period=7).fit(frame["sales"].to_numpy())
    ridge = LagRidgeForecaster(alpha=10.0).fit(
        frame["sales"].to_numpy(), frame["dayofweek"].to_numpy(),
        frame["promo"].to_numpy())
    results = {
        "data": "synthetic daily sales (src/data.py, seed=42)",
        "n_days": int(len(frame)),
        "date_range": [str(frame["date"].iloc[0].date()),
                       str(frame["date"].iloc[-1].date())],
        "mean_daily_sales": round(float(frame["sales"].mean()), 2),
        "backtest": {"horizon_days": HORIZON, "n_origins": N_ORIGINS,
                     "origin_step_days": ORIGIN_STEP,
                     "per_origin": per_origin, "pooled": summary},
        "holt_winters_params": {"alpha": hw.alpha_, "beta": hw.beta_,
                                "gamma": hw.gamma_, "period": hw.period},
        "next_28_days_mean_forecast": {
            "holt_winters": round(float(hw.forecast(HORIZON).mean()), 2),
            "lag_ridge": round(float(ridge.forecast(HORIZON).mean()), 2),
        },
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    for name, m in summary.items():
        print(f"{name:16s} MAPE={m['mape_pct']:.2f}%  RMSE={m['rmse']:.1f}")
    print(f"wrote {out.name}")
    return results


if __name__ == "__main__":
    main()

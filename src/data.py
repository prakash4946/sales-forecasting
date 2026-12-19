"""Synthetic daily retail sales series.

Sales = growing trend x weekly seasonality x annual seasonality, with a
promotion lift on random days and multiplicative noise. Synthetic data:
the structure is known by construction, which makes the backtest a check
of method rather than a claim about any real store.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Mon..Sun multipliers: weekend-heavy retail pattern.
WEEKDAY_EFFECT = np.array([0.82, 0.85, 0.90, 0.98, 1.12, 1.38, 1.18])


def generate_daily_sales(n_days: int = 910, seed: int = 42,
                         start: str = "2024-01-01") -> pd.DataFrame:
    if n_days < 365:
        raise ValueError("need at least a year of daily data")
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=n_days, freq="D")
    t = np.arange(n_days)
    trend = 950.0 + 0.55 * t + 0.00035 * t ** 2
    weekly = WEEKDAY_EFFECT[dates.dayofweek.to_numpy()]
    annual = 1.0 + 0.16 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 20) / 365.25)
    promo = (rng.random(n_days) < 0.07).astype(float)
    promo_lift = 1.0 + promo * rng.uniform(0.18, 0.45, n_days)
    noise = rng.lognormal(mean=0.0, sigma=0.07, size=n_days)
    sales = trend * weekly * annual * promo_lift * noise
    return pd.DataFrame({
        "date": dates, "sales": sales.round(2), "promo": promo,
        "dayofweek": dates.dayofweek.to_numpy(),
    })


def lag_feature_matrix(sales: np.ndarray, dayofweek: np.ndarray,
                       promo: np.ndarray | None = None,
                       start: int = 28) -> tuple[np.ndarray, np.ndarray, list]:
    """Supervised rows: predict sales[t] from lags/rolling means before t.

    Only values strictly before ``t`` are used (plus calendar features and
    the known-in-advance promo flag for day ``t``), so there is no leakage.
    """
    sales = np.asarray(sales, dtype=float)
    names = ["lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7",
             "rolling_mean_28", "trend", "sin_annual", "cos_annual", "promo"]
    names += [f"dow_{d}" for d in range(7)]
    rows, targets = [], []
    for t in range(start, len(sales)):
        row = [
            sales[t - 1], sales[t - 7], sales[t - 14], sales[t - 28],
            sales[t - 7:t].mean(), sales[t - 28:t].mean(),
            t / 365.0,
            np.sin(2 * np.pi * (t % 365) / 365.0),
            np.cos(2 * np.pi * (t % 365) / 365.0),
            float(promo[t]) if promo is not None else 0.0,
        ]
        row += [1.0 if dayofweek[t] == d else 0.0 for d in range(7)]
        rows.append(row)
        targets.append(sales[t])
    return np.array(rows), np.array(targets), names


def one_step_row(history: np.ndarray, t: int, dow: int, promo: float = 0.0):
    """Feature row for forecasting step ``t`` given observed/forecast history."""
    row = [
        history[t - 1], history[t - 7], history[t - 14], history[t - 28],
        history[t - 7:t].mean(), history[t - 28:t].mean(),
        t / 365.0,
        np.sin(2 * np.pi * (t % 365) / 365.0),
        np.cos(2 * np.pi * (t % 365) / 365.0),
        float(promo),
    ]
    row += [1.0 if dow == d else 0.0 for d in range(7)]
    return np.array(row)

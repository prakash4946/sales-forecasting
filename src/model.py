"""Holt-Winters exponential smoothing and lag-feature ridge, from scratch."""
from __future__ import annotations

import numpy as np

from src.data import lag_feature_matrix, one_step_row


class HoltWinters:
    """Additive Holt-Winters: level + trend + seasonal (period=7 default).

    Smoothing parameters are chosen by grid search on one-step-ahead
    in-sample error over the training window.
    """

    def __init__(self, period: int = 7):
        self.period = period

    def _run(self, y, alpha, beta, gamma):
        period = self.period
        # Initialise from the first two seasons.
        level = float(y[:period].mean())
        trend = float((y[period:2 * period].mean() - level) / period)
        seasonal = (y[:period] - level).astype(float).copy()
        sse, count = 0.0, 0
        for t in range(len(y)):
            s = seasonal[t % period]
            forecast = level + trend + s
            if t >= period:  # skip the initialisation season in scoring
                sse += (y[t] - forecast) ** 2
                count += 1
            prev_level = level
            level = alpha * (y[t] - s) + (1 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1 - beta) * trend
            seasonal[t % period] = gamma * (y[t] - level) + (1 - gamma) * s
        return level, trend, seasonal, sse / max(count, 1)

    def fit(self, y, grid=(0.05, 0.15, 0.3, 0.5, 0.8)):
        y = np.asarray(y, dtype=float)
        if len(y) < 3 * self.period:
            raise ValueError("series too short for Holt-Winters")
        best = None
        for alpha in grid:
            for beta in (0.01, 0.05, 0.15, 0.3):
                for gamma in grid:
                    level, trend, seasonal, mse = self._run(y, alpha, beta, gamma)
                    if best is None or mse < best[0]:
                        best = (mse, alpha, beta, gamma, level, trend, seasonal)
        (_, self.alpha_, self.beta_, self.gamma_,
         self.level_, self.trend_, self.seasonal_) = best
        self.n_train_ = len(y)
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        steps = np.arange(1, horizon + 1)
        seasonal_idx = (self.n_train_ + steps - 1) % self.period
        return self.level_ + steps * self.trend_ + self.seasonal_[seasonal_idx]


class LagRidgeForecaster:
    """Ridge regression on lag features; multi-step via recursion.

    Recursion feeds each forecast back in as history, so errors compound
    with horizon -- an honest cost of the approach, visible in the backtest.
    """

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, sales, dayofweek, promo=None):
        X, y, self.feature_names_ = lag_feature_matrix(sales, dayofweek, promo)
        self.x_mean_, self.x_scale_ = X.mean(axis=0), X.std(axis=0)
        self.x_scale_[self.x_scale_ == 0] = 1.0
        Xs = (X - self.x_mean_) / self.x_scale_
        self.y_mean_ = float(y.mean())
        gram = Xs.T @ Xs + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(gram, Xs.T @ (y - self.y_mean_))
        self.history_ = np.asarray(sales, dtype=float).copy()
        self.last_dow_ = int(dayofweek[-1])
        return self

    def forecast(self, horizon: int, future_promo=None) -> np.ndarray:
        history = list(self.history_)
        out = []
        for h in range(horizon):
            t = len(history)
            dow = (self.last_dow_ + 1 + h) % 7
            promo = float(future_promo[h]) if future_promo is not None else 0.0
            row = one_step_row(np.array(history), t, dow, promo)
            pred = float((row - self.x_mean_) / self.x_scale_ @ self.coef_
                         + self.y_mean_)
            pred = max(pred, 0.0)
            out.append(pred)
            history.append(pred)
        return np.array(out)


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float)
                                  - np.asarray(y_pred, float)) ** 2)))


def seasonal_naive_forecast(history, horizon: int, period: int = 7):
    """Baseline: repeat the last observed week."""
    history = np.asarray(history, dtype=float)
    last_week = history[-period:]
    return np.array([last_week[h % period] for h in range(horizon)])

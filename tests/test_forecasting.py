import unittest

import numpy as np

from src.data import generate_daily_sales, lag_feature_matrix
from src.model import (HoltWinters, LagRidgeForecaster, mape, rmse,
                       seasonal_naive_forecast)


class TestData(unittest.TestCase):
    def test_series_shape_and_weekend_effect(self):
        frame = generate_daily_sales(730, seed=1)
        self.assertEqual(len(frame), 730)
        weekend = frame[frame["dayofweek"] >= 5]["sales"].mean()
        weekday = frame[frame["dayofweek"] < 5]["sales"].mean()
        self.assertGreater(weekend, weekday)

    def test_lag_features_do_not_leak(self):
        sales = np.arange(100, dtype=float)
        dow = np.arange(100) % 7
        X, y, names = lag_feature_matrix(sales, dow)
        # First row predicts t=28; lag_1 must be sales[27], not sales[28].
        self.assertEqual(y[0], 28.0)
        self.assertEqual(X[0, names.index("lag_1")], 27.0)
        self.assertEqual(X[0, names.index("lag_7")], 21.0)


class TestForecasters(unittest.TestCase):
    def test_holt_winters_tracks_weekly_pattern(self):
        rng = np.random.default_rng(0)
        pattern = np.array([80, 85, 90, 100, 115, 140, 120], dtype=float)
        y = np.tile(pattern, 40) + rng.normal(0, 2, 280)
        pred = HoltWinters(period=7).fit(y).forecast(7)
        self.assertLess(mape(pattern, pred), 5.0)

    def test_lag_ridge_forecasts_positive(self):
        frame = generate_daily_sales(500, seed=2)
        model = LagRidgeForecaster().fit(frame["sales"].to_numpy(),
                                         frame["dayofweek"].to_numpy(),
                                         frame["promo"].to_numpy())
        pred = model.forecast(14)
        self.assertEqual(len(pred), 14)
        self.assertTrue((pred > 0).all())

    def test_seasonal_naive_repeats_last_week(self):
        history = np.arange(21, dtype=float)
        np.testing.assert_array_equal(
            seasonal_naive_forecast(history, 7), np.arange(14, 21, dtype=float))

    def test_metrics(self):
        self.assertAlmostEqual(mape([100, 200], [110, 180]), 10.0)
        self.assertAlmostEqual(rmse([1, 2], [1, 2]), 0.0)


if __name__ == "__main__":
    unittest.main()

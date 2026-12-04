import unittest

import numpy as np
import pandas as pd

from .noaa_weather import DATA, WINDOWS


class NoaaWeatherTest(unittest.TestCase):
    def test_bundled_weather_covers_each_episode(self):
        for name, (_, day, _) in WINDOWS.items():
            with self.subTest(station=name):
                weather = pd.read_csv(DATA / f"noaa_{name}.csv")
                start = pd.Timestamp(f"{day} 06:00", tz="UTC")
                expected = pd.date_range(
                    start - pd.Timedelta(days=1), periods=769, freq="h"
                )
                self.assertTrue(
                    (pd.to_datetime(weather.Time, utc=True) == expected).all()
                )
                np.testing.assert_allclose(
                    weather.TempF, weather.TempC * 1.8 + 32, atol=1e-4
                )
                self.assertTrue(np.isfinite(weather.TempC).all())
                self.assertTrue(weather.Humidity.between(0, 100).all())

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from .noaa_weather import DATA, WINDOWS, fill_short_gaps, simulator_weather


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

    def test_long_gap_is_entirely_missing_even_if_window_ends_inside_it(self):
        series = pd.Series([1.0, np.nan, np.nan, np.nan, 5.0, np.nan, 7.0])
        filled = fill_short_gaps(series, 2)
        self.assertTrue(filled.iloc[1:4].isna().all())
        self.assertEqual(filled.iloc[5], 6.0)

    def test_local_clock_preserves_every_weather_observation(self):
        starts = {
            "alamosa": "2023-09-24 00:00",
            "san_francisco": "2023-01-28 22:00",
            "kalispell": "2023-07-16 00:00",
            "barrow": "2023-02-04 21:00",
            "phoenix": "2023-07-08 23:00",
        }
        with tempfile.TemporaryDirectory() as work:
            for city, (_, day, _) in WINDOWS.items():
                with self.subTest(city=city):
                    destination = Path(work) / f"{city}.csv"
                    start = simulator_weather(city, day, destination)
                    self.assertEqual(start, starts[city])
                    source = pd.read_csv(DATA / f"noaa_{city}.csv")
                    converted = pd.read_csv(destination)
                    pd.testing.assert_frame_equal(
                        source.drop(columns="Time"), converted.drop(columns="Time")
                    )
                    times = pd.to_datetime(converted.Time)
                    self.assertEqual(times.iloc[24], pd.Timestamp(start))
                    self.assertTrue(
                        times.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
                    )

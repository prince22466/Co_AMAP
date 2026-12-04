"""Rebuild the bundled hourly weather from NOAA Global Hourly station-year CSVs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().with_name("noaa")
# NOAA station identifier, first episode day (06:00 UTC), evaluation panel.
WINDOWS = {
    "alamosa": ("72462023061", "2023-09-24", "noaa"),
    "san_francisco": ("72494023234", "2023-01-29", "noaa"),
    "kalispell": ("72779024146", "2023-07-16", "noaa"),
    "barrow": ("70026027502", "2023-02-05", "noaa-stress"),
    "phoenix": ("72278023183", "2023-07-09", "noaa-stress"),
}


def convert(source, station, day):
    frame = pd.read_csv(source, usecols=["STATION", "DATE", "TMP", "DEW"], dtype=str)
    if not frame.STATION.eq(station).all():
        raise ValueError(f"Unexpected station in {source}")
    fields = {}
    for key in ("TMP", "DEW"):
        parts = frame[key].str.split(",", expand=True)
        value, quality = parts[0], parts[1]
        value = pd.to_numeric(value, errors="coerce")
        fields[key] = value.where(quality.isin(list("01459")) & value.ne(9999)) / 10
    hourly = pd.DataFrame(fields)
    hourly.index = pd.to_datetime(frame.DATE, utc=True)
    hourly = hourly.resample("h").median()
    start = pd.Timestamp(f"{day} 06:00", tz="UTC")
    times = pd.date_range(start - pd.Timedelta(days=1), periods=769, freq="h")
    hourly["TMP"] = hourly.TMP.interpolate(limit=2, limit_area="inside")
    hourly["DEW"] = hourly.DEW.interpolate(limit=12, limit_area="inside")
    hourly = hourly.reindex(times)
    if hourly.isna().any().any():
        raise ValueError(f"Incomplete weather for {station} starting {start}")
    t, dew = hourly.TMP, hourly.DEW
    humidity = 100 * np.exp(17.625 * (dew / (243.04 + dew) - t / (243.04 + t)))
    return pd.DataFrame(
        {
            "Time": times.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "TempC": t,
            "TempF": t * 1.8 + 32,
            "Humidity": humidity.clip(0, 100),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()
    for name, (station, day, _) in WINDOWS.items():
        data = convert(args.source_dir / f"{station}.csv", station, day)
        data.to_csv(DATA / f"noaa_{name}.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()

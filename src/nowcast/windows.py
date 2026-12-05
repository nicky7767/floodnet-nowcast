"""Pick which time windows to cache radar for and which (sensor, time) samples to build.

Positives and "hard" negatives come from storm windows: every deployed non-tidal sensor
is a sample during a storm, whether it flooded or not (most do not).
Extra "rainy, no flood anywhere" negatives come from hourly MRMS QPE over NYC.
"""
import numpy as np, pandas as pd

PRE, POST = pd.Timedelta("3h"), pd.Timedelta("1h")  # 2 h radar history + 1 h lead, + 1 h tail


def rain_driven(events: pd.DataFrame, sensors: pd.DataFrame) -> pd.DataFrame:
    tidal = set(sensors.loc[sensors.tidally_influenced == "Yes", "sensor_id"])
    return events[~events.sensor_id.isin(tidal)].copy()


def storm_windows(events: pd.DataFrame) -> pd.DataFrame:
    """Merge [start-3h, end+1h] across all rain-driven events into disjoint windows."""
    s = pd.to_datetime(events.flood_start_time) - PRE
    e = pd.to_datetime(events.flood_end_time) + POST
    iv = sorted(zip(s, e)); out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return pd.DataFrame(out, columns=["start", "end"])


def deployed(sensors: pd.DataFrame, t) -> pd.DataFrame:
    """Non-tidal sensors installed before t (no removal date in metadata, so assumed still up)."""
    m = (sensors.tidally_influenced == "No") & (pd.to_datetime(sensors.date_installed) <= t)
    return sensors[m]


def rainy_no_flood_hours(qpe_1h_nyc_max: pd.Series, flood_windows: pd.DataFrame,
                         min_mm=5.0, n=None, seed=0) -> pd.DatetimeIndex:
    """Hours with >= min_mm/h somewhere over NYC and no storm window overlap."""
    hrs = qpe_1h_nyc_max[qpe_1h_nyc_max >= min_mm].index
    busy = np.zeros(len(hrs), bool)
    for a, b in flood_windows.itertuples(index=False):
        busy |= (hrs >= a - PRE) & (hrs <= b)
    hrs = hrs[~busy]
    if n and len(hrs) > n:
        hrs = pd.DatetimeIndex(np.random.default_rng(seed).choice(hrs, n, replace=False)).sort_values()
    return hrs

"""FloodNet events -> per-sensor 2-min depth series -> nowcast labels.

Issue time t uses radar up to t. Labels look at (t, t+H]:
  flood   = max depth in window >= thresh_in
  peak_in = max depth in window (0 if none)
  flooding_now = depth at t > 0 (persistence case; report metrics with and without it)
"""
import json
import numpy as np, pandas as pd

STEP = pd.Timedelta("2min")


def event_series(ev: pd.Series) -> pd.Series:
    """One event row -> depth (inches) on a 2-min UTC grid, linear interpolation of the raw profile."""
    t0 = pd.Timestamp(ev["flood_start_time"])
    secs = np.asarray(json.loads(ev["flood_profile_time_secs"]), float)
    depth = np.asarray(json.loads(ev["flood_profile_depth_inches"]), float)
    grid = pd.date_range(t0.ceil(STEP), t0 + pd.Timedelta(seconds=secs[-1]), freq=STEP)
    vals = np.interp((grid - t0).total_seconds(), secs, depth)
    return pd.Series(vals, index=grid)


def sensor_series(events: pd.DataFrame, start, end) -> pd.Series:
    """All events of one sensor -> continuous 2-min series over [start, end], 0 outside events."""
    grid = pd.date_range(pd.Timestamp(start).floor(STEP), pd.Timestamp(end).ceil(STEP), freq=STEP)
    s = pd.Series(0.0, index=grid)
    for _, ev in events.iterrows():
        e = event_series(ev)
        e = e[(e.index >= grid[0]) & (e.index <= grid[-1])]
        s.loc[e.index] = np.maximum(s.loc[e.index].values, e.values)
    return s


def make_labels(depth: pd.Series, horizons_min=(15, 30, 60), thresh_in=1.0) -> pd.DataFrame:
    out = pd.DataFrame(index=depth.index)
    out["depth_now"] = depth
    out["flooding_now"] = depth > 0
    for h in horizons_min:
        k = -(-h // 2)  # ceil: steps covering h minutes
        # max over the next k steps (exclusive of t): reverse rolling max, shifted
        fut = depth[::-1].rolling(k, min_periods=1).max()[::-1].shift(-1)
        out[f"peak_{h}m"] = fut
        out[f"flood_{h}m"] = fut >= thresh_in
    return out.dropna()

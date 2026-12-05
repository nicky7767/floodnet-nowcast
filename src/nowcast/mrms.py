"""MRMS PrecipRate (2-min, 0.01 deg) -> NYC crop cache -> per-sensor radar patches.

Cache unit: one .npz per time window (rate: T x H x W float16 mm/h, NaN=missing; times: int64 s).
The crop covers NYC plus ~32 km margin so a 64 km patch fits for every sensor.
Usage:
  python -m nowcast.mrms --days 2025-10-30 --out data/mrms                 # whole UTC days
  python -m nowcast.mrms --from-events data/raw --out data/mrms [--neg-hours 300]
"""
import argparse, gzip, os, pathlib, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pygrib, requests

S3 = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS"
BASE = f"{S3}/PrecipRate_00.00"
D = 0.01
# Edges sit on MRMS pixel centers (x.xx5) so indices are exact.
BBOX = dict(lat_min=40.155, lat_max=41.245, lon_min=-74.595, lon_max=-73.355)  # NYC + margin
H = round((BBOX["lat_max"] - BBOX["lat_min"]) / D)
W = round((BBOX["lon_max"] - BBOX["lon_min"]) / D)


def _url(ts):
    return f"{BASE}/{ts:%Y%m%d}/MRMS_PrecipRate_00.00_{ts:%Y%m%d-%H%M}00.grib2.gz"


def _qpe_url(ts):
    p = "RadarOnly_QPE_01H_00.00"
    return f"{S3}/{p}/{ts:%Y%m%d}/MRMS_{p}_{ts:%Y%m%d-%H}0000.grib2.gz"


def fetch_crop(ts, url=None) -> np.ndarray:
    """One timestamp -> (H, W) array, row 0 = north edge. All-NaN if the file is missing."""
    try:
        r = requests.get(url or _url(ts), timeout=60)
    except requests.RequestException:
        return np.full((H, W), np.nan, np.float32)
    if r.status_code != 200:
        return np.full((H, W), np.nan, np.float32)
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
        f.write(gzip.decompress(r.content)); p = f.name
    try:
        g = pygrib.open(p)[1]; a = g.values
        lat0, lon0 = g["latitudeOfFirstGridPointInDegrees"], g["longitudeOfFirstGridPointInDegrees"] - 360
        north_first = g["jScansPositively"] == 0
    finally:
        os.unlink(p)
    if not north_first:
        a = a[::-1]; lat0 = lat0 + (a.shape[0] - 1) * D
    i0 = round((lat0 - BBOX["lat_max"]) / D); j0 = round((BBOX["lon_min"] - lon0) / D)
    crop = np.asarray(a[i0:i0 + H, j0:j0 + W], np.float32)
    crop[crop < 0] = np.nan
    return crop


def window_name(start, end):
    return f"{pd.Timestamp(start):%Y%m%dT%H%M}_{pd.Timestamp(end):%Y%m%dT%H%M}.npz"


def cache_window(start, end, out: pathlib.Path, step_min=2, workers=8):
    """Cache every MRMS frame in [start, end]. Skips windows already on disk (safe to requeue)."""
    out.mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp(start).floor(f"{step_min}min"), pd.Timestamp(end).ceil(f"{step_min}min")
    f = out / window_name(start, end)
    if f.exists():
        return f
    times = pd.date_range(start, end, freq=f"{step_min}min")
    with ThreadPoolExecutor(workers) as ex:
        stack = np.stack(list(ex.map(fetch_crop, times))).astype(np.float16)
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rate=stack, times=times.values.astype("datetime64[s]").astype(np.int64))
    tmp.rename(f)
    return f


def cache_day(day, out: pathlib.Path, step_min=2, workers=8):
    d = pd.Timestamp(day).normalize()
    return cache_window(d, d + pd.Timedelta(hours=24) - pd.Timedelta(minutes=step_min), out, step_min, workers)


def load_window(f):
    z = np.load(f)
    return z["rate"], pd.to_datetime(z["times"], unit="s")


def nyc_hourly_max(hours, workers=8) -> pd.Series:
    """Max 1-h radar QPE (mm) over the NYC sensor area for each hour; used to find rainy no-flood hours."""
    def one(ts):
        a = fetch_crop(ts, _qpe_url(ts))[32:-32, 32:-32]  # inner area = where sensors are
        return np.nanmax(a) if np.isfinite(a).any() else np.nan
    with ThreadPoolExecutor(workers) as ex:
        return pd.Series(list(ex.map(one, hours)), index=hours)


def sensor_pixel(lat, lon):
    return round((BBOX["lat_max"] - lat) / D), round((lon - BBOX["lon_min"]) / D)


def patch(rate: np.ndarray, lat, lon, half=32):
    """(T, H, W) -> (T, 2*half, 2*half) centered on the sensor (64 km default)."""
    i, j = sensor_pixel(lat, lon)
    return rate[:, i - half:i + half, j - half:j + half]


def plan_windows(raw: pathlib.Path, out: pathlib.Path, neg_hours=0, workers=8, months=(4, 11)):
    """Storm windows from rain-driven events, plus optional rainy no-flood windows. Written to windows.csv."""
    from . import windows as W
    ev = pd.read_parquet(raw / "floodnet_events.parquet"); se = pd.read_parquet(raw / "floodnet_sensors.parquet")
    ev = W.rain_driven(ev, se)
    win = W.storm_windows(ev).assign(kind="storm")
    if neg_hours:
        t0 = pd.to_datetime(ev.flood_start_time).min().floor("D")
        t1 = pd.to_datetime(ev.flood_start_time).max().ceil("D")
        hrs = pd.date_range(t0, t1, freq="1h")
        hrs = hrs[(hrs.month >= months[0]) & (hrs.month <= months[1])]  # warm season: convective rain
        qmax = nyc_hourly_max(hrs, workers)
        qmax.to_csv(out / "nyc_hourly_qpe_max.csv")
        neg = W.rainy_no_flood_hours(qmax, win, n=neg_hours)
        win = pd.concat([win, pd.DataFrame({"start": neg - W.PRE, "end": neg + W.POST, "kind": "rain_noflood"})])
    win = win.sort_values("start").reset_index(drop=True)
    win.to_csv(out / "windows.csv", index=False)
    return win


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+"); ap.add_argument("--from-events")
    ap.add_argument("--neg-hours", type=int, default=0)
    ap.add_argument("--out", default="data/mrms")
    ap.add_argument("--step", type=int, default=2); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for d in a.days or []:
        print(cache_day(d, out, a.step, a.workers))
    if a.from_events:
        win = plan_windows(pathlib.Path(a.from_events), out, a.neg_hours, a.workers)
        print(f"{len(win)} windows, {(win.end - win.start).sum()} total")
        for i, w in enumerate(win.itertuples()):
            print(i, cache_window(w.start, w.end, out, a.step, a.workers), flush=True)

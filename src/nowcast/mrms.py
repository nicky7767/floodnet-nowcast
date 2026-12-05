"""MRMS PrecipRate (2-min, 0.01 deg) -> NYC crop cache -> per-sensor radar patches.

Cache: one .npy (T x H x W float16, mm/h, NaN=missing) + times per UTC day.
The crop covers NYC plus ~32 km margin so a 64 km patch fits for every sensor.
Usage: python -m nowcast.mrms --days 2025-10-30 2026-05-20 --out data/mrms
"""
import argparse, gzip, os, pathlib, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pygrib, requests

BASE = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/PrecipRate_00.00"
D = 0.01
# Edges sit on MRMS pixel centers (x.xx5) so indices are exact.
BBOX = dict(lat_min=40.155, lat_max=41.245, lon_min=-74.595, lon_max=-73.355)  # NYC + margin
H = round((BBOX["lat_max"] - BBOX["lat_min"]) / D)
W = round((BBOX["lon_max"] - BBOX["lon_min"]) / D)


def _url(ts):
    return f"{BASE}/{ts:%Y%m%d}/MRMS_PrecipRate_00.00_{ts:%Y%m%d-%H%M}00.grib2.gz"


def fetch_crop(ts) -> np.ndarray:
    """One timestamp -> (H, W) array, row 0 = north edge. All-NaN if the file is missing."""
    r = requests.get(_url(ts), timeout=60)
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


def cache_day(day, out: pathlib.Path, step_min=2, workers=8):
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{pd.Timestamp(day):%Y%m%d}.npz"
    if f.exists():
        return f
    times = pd.date_range(pd.Timestamp(day), periods=24 * 60 // step_min, freq=f"{step_min}min")
    with ThreadPoolExecutor(workers) as ex:
        stack = np.stack(list(ex.map(fetch_crop, times))).astype(np.float16)
    np.savez_compressed(f, rate=stack, times=times.values.astype("datetime64[s]").astype(np.int64))
    return f


def sensor_pixel(lat, lon):
    return round((BBOX["lat_max"] - lat) / D), round((lon - BBOX["lon_min"]) / D)


def patch(rate: np.ndarray, lat, lon, half=32):
    """(T, H, W) -> (T, 2*half, 2*half) centered on the sensor (64 km default)."""
    i, j = sensor_pixel(lat, lon)
    return rate[:, i - half:i + half, j - half:j + half]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True); ap.add_argument("--out", default="data/mrms")
    ap.add_argument("--step", type=int, default=2); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for d in a.days:
        print(cache_day(d, pathlib.Path(a.out), a.step, a.workers))

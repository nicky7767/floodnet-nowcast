"""Pull MRMS PrecipRate from AWS for a time window and extract point + patch stats.

Usage: python mrms_point_series.py LAT LON START_UTC END_UTC STEP_MIN OUT_CSV
"""
import gzip, io, sys, tempfile, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pygrib, requests

BASE = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/PrecipRate_00.00"
# MRMS CONUS grid: 0.01 deg, NW corner (54.995N, -129.995E), 3500 rows x 7000 cols
LAT0, LON0, D = 54.995, -129.995, 0.01


def fetch(ts, lat, lon, half=16):
    url = f"{BASE}/{ts:%Y%m%d}/MRMS_PrecipRate_00.00_{ts:%Y%m%d-%H%M}00.grib2.gz"
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        return ts, np.nan, np.nan, np.nan
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
        f.write(gzip.decompress(r.content)); p = f.name
    try:
        g = pygrib.open(p)[1]; a = g.values  # mm/hr, -3 = missing
    finally:
        os.unlink(p)
    i = int(round((LAT0 - lat) / D)); j = int(round((lon - LON0) / D))
    if g['jScansPositively'] == 1:  # row 0 is the south edge
        i = int(round((lat - g['latitudeOfFirstGridPointInDegrees']) / D))
    patch = np.asarray(a[i - half:i + half, j - half:j + half], dtype=float)
    patch[patch < 0] = np.nan
    pt = float(a[i, j]) if a[i, j] >= 0 else np.nan
    return ts, pt, np.nanmean(patch), np.nanmax(patch)


if __name__ == "__main__":
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    times = pd.date_range(sys.argv[3], sys.argv[4], freq=f"{sys.argv[5]}min")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda t: fetch(t, lat, lon), times))
    df = pd.DataFrame(res, columns=["time_utc", "rate_pt_mmhr", "rate_patch_mean", "rate_patch_max"])
    df.to_csv(sys.argv[6], index=False)
    print(df.to_string(index=False))

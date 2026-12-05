"""Build the sample table: one row per (sensor, issue time) inside cached radar windows.

Row = labels (15/30/60 min flood + peak), static sensor info, depth now, hand-made radar features,
and a pointer (window file, frame index) so the CNN can slice the raw patch later.

Usage: python -m nowcast.dataset --raw data/raw --mrms data/mrms --out data/samples.parquet
"""
import argparse, pathlib
import numpy as np, pandas as pd
from . import labels as L, mrms as M, windows as W
from .features import radar_features

HIST_MIN = 120
HORIZONS = (15, 30, 60)


def build(raw: pathlib.Path, mrms_dir: pathlib.Path, stride_min=10, neg_keep=0.25, dry_keep=0.05, seed=0):
    rng = np.random.default_rng(seed)
    ev = pd.read_parquet(raw / "floodnet_events.parquet"); se = pd.read_parquet(raw / "floodnet_sensors.parquet")
    ev = W.rain_driven(ev, se)
    ev["start"] = pd.to_datetime(ev.flood_start_time); ev["end"] = pd.to_datetime(ev.flood_end_time)
    se = se[se.tidally_influenced == "No"].copy()
    se["lat"], se["lon"] = se.latitude.astype(float), se.longitude.astype(float)
    se["low_pt"] = pd.to_numeric(se.lowest_point_height_delta_inches, errors="coerce")
    se["installed"] = pd.to_datetime(se.date_installed)
    rows = []
    for f in sorted(mrms_dir.glob("*_*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        rate, times = M.load_window(f)
        step = int((times[1] - times[0]).total_seconds() // 60)
        hist_k = HIST_MIN // step
        issue_idx = np.arange(hist_k - 1, len(times), stride_min // step)
        t_lo, t_hi = times[0], times[-1] + pd.Timedelta(minutes=max(HORIZONS))
        act = se[se.installed <= times[0]]
        evw = ev[(ev.end >= t_lo) & (ev.start <= t_hi)]
        for s in act.itertuples():
            depth = L.sensor_series(evw[evw.sensor_id == s.sensor_id], t_lo, t_hi)
            lab = L.make_labels(depth, HORIZONS)
            p = M.patch(rate, s.lat, s.lon)
            for i in issue_idx:
                t = times[i]
                if t not in lab.index:
                    continue
                y = lab.loc[t]
                pos = bool(y[[f"flood_{h}m" for h in HORIZONS]].any() or y.flooding_now)
                hist = p[i - hist_k + 1:i + 1]
                rf = radar_features(hist, step)
                wet = rf["max_8km_120m"] >= 5
                # keep all positives; subsample rainy negatives; keep few dry ones
                if not pos and rng.random() > (neg_keep if wet else dry_keep):
                    continue
                rows.append(dict(window=f.name, frame=int(i), time=t, sensor_id=s.sensor_id,
                                 lat=s.lat, lon=s.lon, low_pt=s.low_pt, borough=s.borough,
                                 depth_now=float(y.depth_now), flooding_now=bool(y.flooding_now),
                                 **{f"flood_{h}m": bool(y[f"flood_{h}m"]) for h in HORIZONS},
                                 **{f"peak_{h}m": float(y[f"peak_{h}m"]) for h in HORIZONS}, **rf))
        print(f.name, len(rows), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--mrms", default="data/mrms")
    ap.add_argument("--out", default="data/samples.parquet"); ap.add_argument("--stride", type=int, default=10)
    a = ap.parse_args()
    df = build(pathlib.Path(a.raw), pathlib.Path(a.mrms), a.stride)
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} samples, positives@60m={df.flood_60m.mean():.3f}, sensors={df.sensor_id.nunique()}")

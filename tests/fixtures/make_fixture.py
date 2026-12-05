"""Build small FloodNet-shaped parquet files for the 2025-10-30 storm (triangular depth profiles)."""
import json, pathlib, sys
import numpy as np, pandas as pd
here = pathlib.Path(__file__).parent; out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
d = json.load(open(here / "oct30.json"))
rows = []
for sid, s, e, mx in d["ev"]:
    dur = (pd.Timestamp(e) - pd.Timestamp(s)).total_seconds()
    t = np.arange(0, dur + 1, 60.0); pk = dur * 0.35
    depth = np.where(t <= pk, mx * t / max(pk, 1), mx * (dur - t) / max(dur - pk, 1)).clip(0)
    rows.append(dict(sensor_id=sid, flood_start_time=s, flood_end_time=e, max_depth_inches=mx,
                     flood_profile_time_secs=json.dumps(t.astype(int).tolist()),
                     flood_profile_depth_inches=json.dumps(np.round(depth, 2).tolist())))
pd.DataFrame(rows).to_parquet(out / "floodnet_events.parquet", index=False)
pd.DataFrame(d["sens"], columns=["sensor_id", "tidally_influenced", "date_installed", "latitude", "longitude",
                                 "lowest_point_height_delta_inches", "borough"]).to_parquet(out / "floodnet_sensors.parquet", index=False)
print("fixture ->", out)

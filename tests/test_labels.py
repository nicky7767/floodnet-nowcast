import json, sys; sys.path.insert(0, __file__.rsplit("/tests", 1)[0] + "/src")
import pandas as pd
from nowcast.labels import event_series, sensor_series, make_labels
ev = pd.DataFrame([{"flood_start_time": "2025-10-30T19:02:07", "flood_profile_time_secs": json.dumps([0, 600, 1200, 1800]),
                    "flood_profile_depth_inches": json.dumps([0, 10, 20, 0])}])
s = sensor_series(ev, "2025-10-30T17:00", "2025-10-30T21:00")
lab = make_labels(s)
assert s.max() > 19 and s.loc[:"2025-10-30T19:02"].max() == 0
row = lab.loc["2025-10-30T18:10"]; assert not row.flood_30m and row.flood_60m, row
row = lab.loc["2025-10-30T18:40"]; assert row.flood_30m and row.peak_60m > 19
print(lab.loc["2025-10-30T18:00":"2025-10-30T19:40":10].to_string())

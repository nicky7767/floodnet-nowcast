import sys; sys.path.insert(0, __file__.rsplit("/tests", 1)[0] + "/src")
import pandas as pd
from nowcast.windows import storm_windows, rainy_no_flood_hours
ev = pd.DataFrame({"flood_start_time": ["2025-10-30T19:00", "2025-10-30T20:00", "2025-11-02T10:00"],
                   "flood_end_time":   ["2025-10-30T21:00", "2025-10-30T20:40", "2025-11-02T11:00"]})
w = storm_windows(ev); assert len(w) == 2 and w.start[0] == pd.Timestamp("2025-10-30T16:00"), w
q = pd.Series([10, 10, 1], index=pd.to_datetime(["2025-10-30T18:00", "2025-11-05T12:00", "2025-11-06T12:00"]))
h = rainy_no_flood_hours(q, w); assert list(h) == [pd.Timestamp("2025-11-05T12:00")], h
print("ok")

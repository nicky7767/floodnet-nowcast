"""Hand-made radar features for the LightGBM baseline, computed from a 64 km patch history.

All rates are mm/h. Means over time windows are equal to accumulation (mm) * 60 / minutes.
"""
import numpy as np

LOOKBACKS_MIN = (10, 30, 60, 120)
RADII_KM = (1, 4, 8, 16, 32)


def _disk_masks(size=64):
    yy, xx = np.mgrid[:size, :size] - (size / 2 - 0.5)
    r = np.hypot(yy, xx)  # 1 px = ~1 km (0.01 deg; ~0.85 km E-W at NYC)
    disks = {k: r <= max(k, 1.5) for k in RADII_KM}
    ang = np.arctan2(-yy, xx)  # 0 = east, counter-clockwise
    ring = (r >= 8) & (r <= 32)
    quads = {q: ring & (np.abs(((ang - a) + np.pi) % (2 * np.pi) - np.pi) <= np.pi / 4)
             for q, a in {"E": 0, "N": np.pi / 2, "W": np.pi, "S": -np.pi / 2}.items()}
    return disks, quads


DISKS, QUADS = _disk_masks()


def radar_features(hist: np.ndarray, step_min=2) -> dict:
    """hist: (T, 64, 64) rates, last frame = issue time. NaN treated as 0 after counting."""
    f = {"radar_missing_frac": float(np.isnan(hist).mean())}
    h = np.nan_to_num(hist.astype(np.float32))
    for lb in LOOKBACKS_MIN:
        k = max(1, lb // step_min); seg = h[-k:]
        for rad in RADII_KM:
            v = seg[:, DISKS[rad]]
            f[f"mean_{rad}km_{lb}m"] = float(v.mean())
            if rad in (1, 8):
                f[f"max_{rad}km_{lb}m"] = float(v.max())
    last = h[-1]
    for q, m in QUADS.items():  # where rain is now, relative to the sensor -> crude motion signal
        f[f"ring_{q}_now"] = float(last[m].mean())
        f[f"ring_{q}_30m_ago"] = float(h[-1 - 30 // step_min][m].mean()) if len(h) > 30 // step_min else np.nan
    f["frac_gt25_8km_now"] = float((last[DISKS[8]] > 25).mean())
    f["frac_gt50_32km_now"] = float((last[DISKS[32]] > 50).mean())
    f["trend_1km_10m"] = f["mean_1km_10m"] - float(h[-10 // step_min * 2:-10 // step_min, DISKS[1]].mean())
    return f

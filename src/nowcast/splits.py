"""Train/val/test split: chronological by storm window, plus ~20% of sensors held out entirely.

Groups reported at test time:
  test_seen    : test-period samples at training sensors
  test_heldout : test-period samples at sensors never seen in training  <- headline
"""
import numpy as np, pandas as pd


def assign(df: pd.DataFrame, test_frac=0.25, val_frac=0.10, heldout_frac=0.20, seed=0) -> pd.Series:
    wins = df.groupby("window").time.min().sort_values()
    n = len(wins); n_test = max(1, round(n * test_frac)); n_val = max(1, round(n * val_frac))
    period = pd.Series("train", index=wins.index)
    period.iloc[n - n_test:] = "test"; period.iloc[n - n_test - n_val:n - n_test] = "val"
    sensors = np.array(sorted(df.sensor_id.unique()))
    held = set(np.random.default_rng(seed).choice(sensors, max(1, round(len(sensors) * heldout_frac)), replace=False))
    p = df.window.map(period); h = df.sensor_id.isin(held)
    split = np.where(p == "train", np.where(h, "drop", "train"),
             np.where(p == "val", np.where(h, "drop", "val"),
                      np.where(h, "test_heldout", "test_seen")))
    return pd.Series(split, index=df.index, name="split")

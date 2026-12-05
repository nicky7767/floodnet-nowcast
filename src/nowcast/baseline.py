"""Step 3: LightGBM baseline + two trivial references (persistence, radar threshold).

Usage: python -m nowcast.baseline --samples data/samples.parquet --out results/baseline
"""
import argparse, json, pathlib
import warnings
import lightgbm as lgb, numpy as np, pandas as pd
from .metrics import HORIZONS, best_threshold, evaluate, report
from .splits import assign

warnings.filterwarnings("ignore", category=DeprecationWarning)

NON_FEATURES = {"window", "frame", "time", "sensor_id", "split", "flooding_now"} | \
    {f"flood_{h}m" for h in HORIZONS} | {f"peak_{h}m" for h in HORIZONS}


def feature_cols(df, use_depth_now=True):
    cols = [c for c in df.columns if c not in NON_FEATURES]
    return cols if use_depth_now else [c for c in cols if c != "depth_now"]


def run(df: pd.DataFrame, use_depth_now=True, seed=0):
    df = df.copy(); df["borough"] = df.borough.astype("category")
    df["split"] = assign(df, seed=seed)
    X = feature_cols(df, use_depth_now)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    prob_fn, peak_fn, thr = {}, {}, {}
    for h in HORIZONS:
        y = f"flood_{h}m"
        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 scale_pos_weight=max(1.0, (1 - tr[y].mean()) / max(tr[y].mean(), 1e-3)),
                                 random_state=seed, verbose=-1)
        clf.fit(tr[X], tr[y], eval_set=[(va[X], va[y])], callbacks=[lgb.early_stopping(50, verbose=False)])
        pos = tr[tr[y]]
        reg = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                                random_state=seed, verbose=-1)
        reg.fit(pos[X], np.log1p(pos[f"peak_{h}m"])) if len(pos) >= 20 else None
        prob_fn[h] = (lambda d, c=clf: c.predict_proba(d[X])[:, 1])
        peak_fn[h] = (lambda d, r=reg, n=len(pos), m=pos[f"peak_{h}m"].median() if len(pos) else 0:
                      np.expm1(r.predict(d[X])) if n >= 20 else np.full(len(d), m))
        thr[h] = best_threshold(va[y].values, prob_fn[h](va))
    results, refs = {}, {}
    for g in ["test_seen", "test_heldout"]:
        d = df[df.split == g]
        if not len(d):
            continue
        results[f"lgbm/{g}"] = evaluate(d, {h: prob_fn[h](d) for h in HORIZONS}, {h: peak_fn[h](d) for h in HORIZONS}, thr)
        # persistence: "it will be flooded if it is flooded now", peak = current depth
        pers = {h: d.flooding_now.values.astype(float) for h in HORIZONS}
        refs[f"persistence/{g}"] = evaluate(d, pers, {h: d.depth_now.values for h in HORIZONS}, {h: 0.5 for h in HORIZONS})
        # radar-only rule: recent heavy rain at the sensor, threshold tuned on val
        r = lambda x: x["max_1km_30m"].values
        rthr = {h: best_threshold(va[f"flood_{h}m"].values, r(va)) for h in HORIZONS}
        refs[f"rain_rule/{g}"] = evaluate(d, {h: r(d) for h in HORIZONS}, {h: np.zeros(len(d)) for h in HORIZONS}, rthr)
    imp = pd.Series(clf.feature_importances_, index=X).sort_values(ascending=False).head(15)
    return {**results, **refs}, df.split.value_counts().to_dict(), imp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="data/samples.parquet"); ap.add_argument("--out", default="results/baseline")
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(a.samples)
    for tag, use in [("with_depth_now", True), ("radar_only", False)]:
        res, counts, imp = run(df, use)
        json.dump({"split_counts": counts, "results": res}, open(out / f"{tag}.json", "w"), indent=1)
        txt = f"== {tag} ==\nsplit counts: {counts}\n{report(res)}\n\ntop features (60m model):\n{imp.to_string()}\n"
        (out / f"{tag}.txt").write_text(txt); print(txt)

import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

HORIZONS = (15, 30, 60)


def best_threshold(y, p):
    """F1-maximizing threshold, chosen on validation data only."""
    if y.sum() == 0:
        return 0.5
    qs = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
    f1 = [precision_recall_fscore_support(y, p >= q, average="binary", zero_division=0)[2] for q in qs]
    return float(qs[int(np.argmax(f1))])


def evaluate(df: pd.DataFrame, prob: dict, peak: dict, thr: dict) -> dict:
    """prob/peak: {h: array aligned with df}. Reports all samples and the onset subset (not flooding now)."""
    out = {}
    for name, m in {"all": np.ones(len(df), bool), "onset": ~df.flooding_now.values}.items():
        for h in HORIZONS:
            y = df[f"flood_{h}m"].values[m]; p = prob[h][m]
            r = {"n": int(m.sum()), "pos": int(y.sum())}
            if 0 < y.sum() < len(y):
                r["pr_auc"] = float(average_precision_score(y, p)); r["roc_auc"] = float(roc_auc_score(y, p))
                r["base_rate"] = float(y.mean())
            pr, rc, f1, _ = precision_recall_fscore_support(y, p >= thr[h], average="binary", zero_division=0)
            r.update(precision=float(pr), recall=float(rc), f1=float(f1))
            if y.sum():
                r["peak_mae_in"] = float(np.abs(peak[h][m][y] - df[f"peak_{h}m"].values[m][y]).mean())
            out[f"{name}/{h}m"] = r
    return out


def report(results: dict) -> str:
    rows = [{"group": g, "subset_h": k, **v} for g, d in results.items() for k, v in d.items()]
    cols = ["group", "subset_h", "n", "pos", "pr_auc", "roc_auc", "precision", "recall", "f1", "peak_mae_in"]
    return pd.DataFrame(rows).reindex(columns=cols).round(3).to_string(index=False)

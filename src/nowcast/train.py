"""Train the radar model on cached windows + the sample table. Checkpoints every epoch; --resume continues.

Usage: python -m nowcast.train --data data --ckpt ckpt [--encoder 3dcnn|convlstm] [--resume]
"""
import argparse, json, pathlib, time
from collections import OrderedDict
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from . import mrms as M
from .metrics import HORIZONS, best_threshold, evaluate, report
from .model import FloodNowcaster
from .splits import assign

HIST_FRAMES, FRAME_STRIDE = 60, 2  # 2 h of 2-min frames, use every 2nd -> 30 frames


class RadarSamples(Dataset):
    def __init__(self, df, mrms_dir, sid_index, stats, cache_windows=48):
        self.df = df.reset_index(drop=True); self.dir = pathlib.Path(mrms_dir)
        self.sid = self.df.sensor_id.map(sid_index).fillna(0).astype(int).values  # unseen -> 0
        lp = self.df.low_pt
        self.static = np.stack([(self.df.lat - stats["lat"][0]) / stats["lat"][1],
                                (self.df.lon - stats["lon"][0]) / stats["lon"][1],
                                (lp.fillna(stats["low_pt"][0]) - stats["low_pt"][0]) / stats["low_pt"][1],
                                np.log1p(self.df.depth_now), lp.isna().astype(float)], 1).astype(np.float32)
        self.y = self.df[[f"flood_{h}m" for h in HORIZONS]].values.astype(np.float32)
        self.peak = np.log1p(self.df[[f"peak_{h}m" for h in HORIZONS]].values).astype(np.float32)
        self.cache, self.cap = OrderedDict(), cache_windows

    def _rate(self, w):
        if w not in self.cache:
            self.cache[w] = M.load_window(self.dir / w)[0]
            if len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        self.cache.move_to_end(w); return self.cache[w]

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]; rate = self._rate(r.window)
        seq = M.patch(rate[r.frame - HIST_FRAMES + 1:r.frame + 1:FRAME_STRIDE], r.lat, r.lon).astype(np.float32)
        seq = np.log1p(np.nan_to_num(seq).clip(0, 300))
        return torch.from_numpy(seq), torch.from_numpy(self.static[i]), self.sid[i], self.y[i], self.peak[i]


def loss_fn(logit, reg, y, peak, pos_w):
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)
    m = y > 0
    mse = F.smooth_l1_loss(reg[m], peak[m]) if m.any() else reg.sum() * 0
    return bce + mse, bce, mse


@torch.no_grad()
def predict(model, dl, dev):
    model.eval(); P, R = [], []
    for x, s, sid, _, _ in dl:
        lo, re = model(x.to(dev), s.to(dev), sid.to(dev))
        P.append(torch.sigmoid(lo).cpu()); R.append(torch.expm1(re).clamp(min=0).cpu())
    return torch.cat(P).numpy(), torch.cat(R).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--encoder", default="3dcnn"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap training samples")
    a = ap.parse_args()
    data, ck = pathlib.Path(a.data), pathlib.Path(a.ckpt); ck.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_parquet(data / "samples.parquet"); df["split"] = assign(df)
    tr = df[df.split == "train"]
    if a.max_train: tr = tr.sample(min(a.max_train, len(tr)), random_state=0)
    sids = sorted(tr.sensor_id.unique()); sid_index = {s: i + 1 for i, s in enumerate(sids)}
    stats = {c: (float(tr[c].mean()), float(tr[c].std() or 1)) for c in ["lat", "lon", "low_pt"]}
    mk = lambda d, sh: DataLoader(RadarSamples(d, data / "mrms", sid_index, stats), batch_size=a.bs, shuffle=sh,
                                  num_workers=a.workers, pin_memory=dev == "cuda", persistent_workers=a.workers > 0)
    dl_tr, dl_va = mk(tr, True), mk(df[df.split == "val"], False)
    model = FloodNowcaster(len(sids), len(HORIZONS), a.encoder).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    pr = tr[[f"flood_{h}m" for h in HORIZONS]].mean().values
    pos_w = torch.tensor(np.clip((1 - pr) / np.maximum(pr, 1e-3), 1, 50), dtype=torch.float32, device=dev)
    start, best, tag = 0, -1.0, f"{a.encoder}"
    last = ck / f"{tag}_last.pt"
    if a.resume and last.exists():
        s = torch.load(last, map_location=dev); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); start, best = s["epoch"] + 1, s["best"]; print(f"resumed at epoch {start}")
    from sklearn.metrics import average_precision_score
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, s, sid, y, pk in dl_tr:
            x, s, sid, y, pk = x.to(dev), s.to(dev), sid.to(dev), y.to(dev), pk.to(dev)
            lo, re = model(x, s, sid); loss, _, _ = loss_fn(lo, re, y, pk, pos_w)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        P, _ = predict(model, dl_va, dev); yv = dl_va.dataset.y
        ap60 = average_precision_score(yv[:, -1], P[:, -1]) if 0 < yv[:, -1].sum() < len(yv) else 0.0
        print(f"epoch {ep} loss {tot / len(tr):.4f} val PR-AUC@60m {ap60:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if ap60 > best:
            best = ap60; torch.save({"model": model.state_dict(), "sid_index": sid_index, "stats": stats,
                                     "encoder": a.encoder}, ck / f"{tag}_best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best}, last)
    # final evaluation with the best checkpoint; thresholds from val
    model.load_state_dict(torch.load(ck / f"{tag}_best.pt", map_location=dev)["model"])
    Pv, _ = predict(model, dl_va, dev)
    thr = {h: best_threshold(dl_va.dataset.y[:, k], Pv[:, k]) for k, h in enumerate(HORIZONS)}
    res = {}
    for g in ["test_seen", "test_heldout"]:
        d = df[df.split == g]
        if len(d):
            P, R = predict(model, mk(d, False), dev)
            res[f"{tag}/{g}"] = evaluate(d.reset_index(drop=True), {h: P[:, k] for k, h in enumerate(HORIZONS)},
                                         {h: R[:, k] for k, h in enumerate(HORIZONS)}, thr)
    json.dump(res, open(ck / f"{tag}_results.json", "w"), indent=1); print(report(res))


if __name__ == "__main__":
    main()

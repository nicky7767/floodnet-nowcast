"""Download FloodNet events + sensor metadata from NYC Open Data (Socrata), with paging.

Usage: python -m nowcast.fetch_floodnet --out data/raw
"""
import argparse, io, pathlib
import pandas as pd, requests

BASE = "https://data.cityofnewyork.us/resource"
DATASETS = {"events": "aq7i-eu5q", "sensors": "kb2e-tjy3"}


def fetch(dataset_id: str, page: int = 50_000) -> pd.DataFrame:
    frames, offset = [], 0
    while True:
        r = requests.get(f"{BASE}/{dataset_id}.csv",
                         params={"$limit": page, "$offset": offset, "$order": ":id"}, timeout=120)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        frames.append(df)
        if len(df) < page:
            return pd.concat(frames, ignore_index=True)
        offset += page


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/raw")
    out = pathlib.Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)
    for name, did in DATASETS.items():
        df = fetch(did); df.to_parquet(out / f"floodnet_{name}.parquet", index=False)
        print(f"{name}: {len(df)} rows -> {out}/floodnet_{name}.parquet")


if __name__ == "__main__":
    main()

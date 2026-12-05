# floodnet-nowcast

Street-flood nowcasting for NYC: for each FloodNet sensor, predict whether the street floods in the next 15/30/60 min and the peak depth, from the last 2 h of NOAA MRMS radar.

| Module | Step | What it does |
|---|---|---|
| `fetch_floodnet.py` | 2 | FloodNet events + sensor metadata from NYC Open Data |
| `windows.py` | 2 | Rain-driven storm windows, rainy no-flood negatives (tidal sensors dropped) |
| `mrms.py` | 2 | MRMS 2-min PrecipRate NYC crop cache per window, 64 km sensor patches |
| `labels.py` | 2 | Events -> 2-min depth series -> flood/peak labels at 15/30/60 min |
| `features.py`, `dataset.py` | 2 | Sample table: sensor x issue time, labels, radar features |
| `splits.py` | 3 | Chronological split by storm + 20% held-out sensors |
| `baseline.py` | 3 | LightGBM vs persistence vs rain-threshold rule |
| `model.py`, `train.py` | 4 | 3D-CNN or ConvLSTM + sensor features, two heads, checkpointed |

Run on HPC: see `hpc/README.md`. Local smoke test data: `tests/fixtures/make_fixture.py`.

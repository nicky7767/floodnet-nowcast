# floodnet-nowcast

Street-flood nowcasting for NYC: for each FloodNet sensor, predict whether the street floods in the next 15/30/60 min and the peak depth, from the last 2 h of NOAA MRMS radar.

- `src/nowcast/fetch_floodnet.py`: FloodNet events + sensor metadata (NYC Open Data)
- `src/nowcast/labels.py`: events -> 2-min depth series -> labels
- `src/nowcast/mrms.py`: MRMS PrecipRate NYC crop cache + 64 km sensor patches
- `hpc/`: NYU HPC Cloud Bursting job scripts (work in progress)

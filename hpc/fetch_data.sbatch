#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --job-name=floodcast-data
#SBATCH --output=/scratch/%u/floodcast/logs/%x-%j.out
#SBATCH --requeue
# Step 2: FloodNet download -> radar windows (resumable) -> sample table.
source /scratch/$USER/floodcast/code/hpc/_env.sh; mkdir -p $ROOT/logs $ROOT/data
NEG_HOURS=${NEG_HOURS:-300}
run python -m nowcast.fetch_floodnet --out $ROOT/data/raw
run python -m nowcast.mrms --from-events $ROOT/data/raw --out $ROOT/data/mrms --neg-hours $NEG_HOURS --workers 32
run python -m nowcast.dataset --raw $ROOT/data/raw --mrms $ROOT/data/mrms --out $ROOT/data/samples.parquet

#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --job-name=floodcast-baseline
#SBATCH --output=/scratch/%u/floodcast/logs/%x-%j.out
# Step 3: LightGBM baseline (CPU only).
source /scratch/$USER/floodcast/code/hpc/_env.sh; mkdir -p $ROOT/logs $ROOT/results
run python -m nowcast.baseline --samples $ROOT/data/samples.parquet --out $ROOT/results/baseline

#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --job-name=floodcast-data
#SBATCH --output=/scratch/%u/floodcast/logs/%x-%j.out
#SBATCH --requeue
source "$(dirname "$0")/_env.sh"; mkdir -p $ROOT/logs $ROOT/data
run python -m nowcast.fetch_floodnet --out $ROOT/data/raw
# MRMS cache is resumable: finished days are skipped on requeue.
run python -m nowcast.mrms --from-events $ROOT/data/raw --out $ROOT/data/mrms --workers 16

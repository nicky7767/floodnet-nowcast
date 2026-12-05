#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=floodcast-train
#SBATCH --output=/scratch/%u/floodcast/logs/%x-%j.out
#SBATCH --requeue
source "$(dirname "$0")/_env.sh"; mkdir -p $ROOT/logs $ROOT/ckpt
run python -m nowcast.train --data $ROOT/data --ckpt $ROOT/ckpt --resume

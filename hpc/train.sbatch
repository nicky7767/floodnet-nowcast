#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --job-name=floodcast-train
#SBATCH --output=/scratch/%u/floodcast/logs/%x-%j.out
#SBATCH --requeue
# Step 4: radar model. ENCODER=3dcnn (default) or convlstm. Resumes from the last checkpoint on requeue.
source /scratch/$USER/floodcast/code/hpc/_env.sh; mkdir -p $ROOT/logs $ROOT/ckpt
run python -m nowcast.train --data $ROOT/data --ckpt $ROOT/ckpt --encoder ${ENCODER:-3dcnn} --workers 6 --resume

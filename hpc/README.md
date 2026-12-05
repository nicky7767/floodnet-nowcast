# Running on NYU HPC Cloud Bursting

Everything for this project lives under `ROOT=/scratch/$USER/floodcast` (code, overlay, data, checkpoints, logs).
Nothing outside that folder is read or written, so other projects on the account are untouched.

## One-time setup (interactive CPU node)
```bash
srun --account=csci_ga_2271-2026fa --partition=interactive --time=01:00:00 --pty /bin/bash
export ROOT=/scratch/$USER/floodcast && mkdir -p $ROOT && cd $ROOT
git clone https://github.com/nicky7767/floodnet-nowcast code
cp /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz . && gunzip overlay-15GB-500K.ext3.gz
ls /share/apps/images        # pick a CUDA/Ubuntu image, e.g. cuda12.x...-ubuntu22.04.sif
export IMAGE=/share/apps/images/<that image>.sif
singularity exec --overlay overlay-15GB-500K.ext3:rw $IMAGE bash -c '
  cd /ext3 && wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh &&
  bash Miniconda3-latest-Linux-x86_64.sh -b -p /ext3/miniconda3 &&
  /ext3/miniconda3/bin/conda env create -f '$ROOT'/code/environment.yml'
```
If the image name differs from the `cuda*ubuntu*.sif` pattern, `export IMAGE=...` before `sbatch`.

## Pipeline
| Step | Command | Node | Rough time |
|---|---|---|---|
| 2. Data | `sbatch hpc/fetch_data.sbatch` | CPU | a few hours (radar download, resumable) |
| 3. Baseline | `sbatch hpc/baseline.sbatch` | CPU | minutes |
| 4. Model | `sbatch hpc/train.sbatch` / `ENCODER=convlstm sbatch hpc/train.sbatch` | 1 x L4 | < 1 h each |

Results: `$ROOT/results/baseline/*.txt` and `$ROOT/ckpt/*_results.json`.
Report `test_heldout` (sensors never seen in training) and the `onset` rows (sensor dry at issue time):
the `all` rows include already-flooded sensors, where plain persistence is hard to beat.

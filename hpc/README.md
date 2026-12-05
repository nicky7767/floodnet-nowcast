# Running on NYU HPC Cloud Bursting

All hackathon state is isolated under `$ROOT=/scratch/$USER/floodcast` (code, overlay, data, checkpoints).
Nothing outside that folder is read or written.

One-time setup (on a CPU interactive node):
```bash
export ROOT=/scratch/$USER/floodcast && mkdir -p $ROOT && cd $ROOT
git clone <repo-url> code
cp /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz . && gunzip overlay-15GB-500K.ext3.gz
singularity exec --overlay overlay-15GB-500K.ext3:rw /share/apps/images/<cuda-ubuntu image>.sif bash -c '
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && bash Miniconda3-latest-Linux-x86_64.sh -b -p /ext3/miniconda3 &&
  /ext3/miniconda3/bin/conda env create -f code/environment.yml'
```
Pick the image name from `ls /share/apps/images`.

Jobs: `sbatch hpc/fetch_data.sbatch` (CPU) then `sbatch hpc/train.sbatch` (1 x L4).

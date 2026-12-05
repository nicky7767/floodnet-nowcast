# Sourced by job scripts. Override IMAGE/OVERLAY if your names differ.
export ROOT=${ROOT:-/scratch/$USER/floodcast}
export IMAGE=${IMAGE:-$(ls /share/apps/images/cuda*ubuntu*.sif | tail -1)}
export OVERLAY=${OVERLAY:-$ROOT/overlay-15GB-500K.ext3}
run() { singularity exec --nv --overlay "$OVERLAY":ro "$IMAGE" bash -c \
  "source /ext3/miniconda3/etc/profile.d/conda.sh && conda activate floodcast && cd $ROOT/code && PYTHONPATH=src $*"; }

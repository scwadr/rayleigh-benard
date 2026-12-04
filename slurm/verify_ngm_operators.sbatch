#!/bin/bash
#SBATCH --job-name=rb_ngm_operators
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --constraint=amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/storage/scratch1/2/ashelestov3/%x-%j.out

set -euo pipefail
repo="${SLURM_SUBMIT_DIR:?Submit from repository root}"
runtime="/storage/scratch1/2/ashelestov3/ngm-verification/runtime_${SLURM_JOB_ID}"
mkdir -p "$runtime/tmp" "$runtime/cache" "$runtime/pycache"
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" PYTHONPYCACHEPREFIX="$runtime/pycache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
module load anaconda3
source activate "${DEDALUS_ENV:-dedalus3}"
cd "$runtime"
mpiexec -n "$SLURM_NTASKS" python "$repo/dedalus/verify_ngm_operators.py" \
  --output-root /storage/scratch1/2/ashelestov3/ngm-verification "$@"

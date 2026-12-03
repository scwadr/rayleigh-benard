#!/bin/bash
#SBATCH --job-name=rb_stress_audit
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --constraint=amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/scratch1/2/ashelestov3/%x-%j.out

set -euo pipefail
repo="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
runtime="/storage/scratch1/2/ashelestov3/field-plots/runtime_${SLURM_JOB_ID}"
mkdir -p "$runtime/tmp" "$runtime/matplotlib" "$runtime/cache" "$runtime/pycache"
export TMPDIR="$runtime/tmp" MPLCONFIGDIR="$runtime/matplotlib" XDG_CACHE_HOME="$runtime/cache"
export PYTHONPYCACHEPREFIX="$runtime/pycache" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load anaconda3
source activate "${SPIDER_ENV:-SPIDER}"
cd "$runtime"
srun --ntasks=1 python "$repo/scripts/audit_stress_snapshot.py" \
  --output-root /storage/scratch1/2/ashelestov3/field-plots "$@"

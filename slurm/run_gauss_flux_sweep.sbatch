#!/bin/bash
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --partition=cpu-gnr
#SBATCH --constraint=graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --time=08:00:00
set -euo pipefail
action=${1:?expected width or collect}
folder=${2:?expected sweep archive}
runtime=${3:?expected execution sources}
module load anaconda3
source activate "${SPIDER_ENV:-SPIDER}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cache="$runtime/cache_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-collect}"
mkdir -p "$cache"
export XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/matplotlib" TMPDIR="$cache"
export PYTHONPYCACHEPREFIX="$cache/pycache"
export GAUSS_REPO_ROOT="$PWD"
cd "$runtime"
srun --ntasks=1 bash "$runtime/slurm/run_gauss_flux_sweep.sh" "$action" "$folder"

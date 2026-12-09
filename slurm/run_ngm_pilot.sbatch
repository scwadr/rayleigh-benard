#!/bin/bash
#SBATCH --job-name=rb_ngm_pilot
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --constraint=amd
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=/storage/scratch1/2/ashelestov3/%x-%A_%a.out

set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dedalus3
set -u

repo=${SLURM_SUBMIT_DIR:?Submit from the repository root}
models=(none ngm2 ngm4)
model=${models[$SLURM_ARRAY_TASK_ID]}
root=/storage/scratch1/2/ashelestov3/ngm-pilots
mkdir -p "$root"
work=$(mktemp -d "$root/${SLURM_ARRAY_JOB_ID}_${model}_XXXXXX")
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
echo "model=$model output=$work/run"
mpiexec -n "$SLURM_NTASKS" python -m mpi4py "$repo/dedalus/run_ngm_pilot.py" \
    "$@" --model "$model" --output "$work/run"

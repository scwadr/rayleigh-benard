#!/bin/bash
#SBATCH --job-name=ngm_force_split
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --constraint=amd
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/storage/scratch1/2/ashelestov3/%x-%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dedalus3
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
workflow=$(realpath -e "${1:?Pass the one-step feedback workflow directory}")
work=$(mktemp -d "$workflow/force_split_${SLURM_JOB_ID}_XXXXXX")
cd "$work"
cp "$SLURM_SUBMIT_DIR/dedalus/decompose_ngm_force.py" .
# Use the operator source archived with the original trajectories.
cp "$workflow/src/ngm_closures.py" .
if [[ ${2:-} == retained-stages ]]; then
    cp "$SLURM_SUBMIT_DIR/dedalus/retained_stage_force.py" .
    echo "Retained-force reports: $work"
    exec mpiexec -n "$SLURM_NTASKS" python -m mpi4py retained_stage_force.py "$workflow" "$work"
fi
mpiexec -n "$SLURM_NTASKS" python -m mpi4py decompose_ngm_force.py "$workflow" "$work/report.json"

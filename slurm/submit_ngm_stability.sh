#!/bin/bash
# Submit from the repository root. Slurm executes a snapshot of this script.
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --partition=cpu-gnr
#SBATCH --constraint=graniterapids
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
set -eo pipefail

if [[ $1 == --worker ]]; then
    shift
    module load anaconda3
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate dedalus3
    set -u
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
    exec mpiexec -n "$SLURM_NTASKS" python -m mpi4py src/rayleigh_benard.py "$@"
fi

set -u
scratch=/storage/scratch1/2/ashelestov3
root=${RB_SCRATCH:-$scratch/rayleigh-benard}
delta=${DELTA:-0.03712011342456736}
model=${1:-}
case "$model" in
    ngm6)
        if [[ -n ${2:-} ]]; then
            fit=$(realpath -e "$2")
        else
            fit=$(python3 - "${SPIDER_ARCHIVES:-$root/gauss-discovery}" "$delta" <<'PY'
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
width = float(sys.argv[2])
files = sorted(root.rglob("ngm6_*.json"), key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)
for path in files:
    fit = json.loads(path.read_bytes())
    if (fit.get("baseline") == "prescribed Gaussian NGM4"
            and set(fit.get("selected", {})) == {"tau", "phi"}
            and math.isclose(fit["delta"], width, rel_tol=1e-10)):
        print(path.resolve())
        break
else:
    sys.exit(f"No fitted NGM6 at Delta={width} under {root}. Set SPIDER_ARCHIVES to the sweep or archive root.")
PY
)
        fi ;;
    gauss-ngm4|ngm4) ;;
    *) echo "Usage: bash $0 {ngm6 FIT.json|gauss-ngm4|ngm4}" >&2; exit 2 ;;
esac
checkpoint=$(realpath -e "${CHECKPOINT:-$scratch/check_paper_stabilized/check_paper_stabilized_s1.h5}")
mkdir -p "$root/runs"
run=$(mktemp -d "$(realpath "$root")/runs/${model}_XXXXXXXX")
mkdir -p "$run"/{src,logs,tmp,cache}
cp dedalus/{paper-test/rayleigh_benard,paper_workflow,ngm_closures}.py slurm/submit_ngm_stability.sh "$run/src/"
git rev-parse HEAD > "$run/repository-commit.txt"
args=()
if [[ $model == ngm6 ]]; then
    echo "$fit" > "$run/fit-source.txt"
    cp "$fit" "$run/ngm6-fit.json"
    args+=(--ngm6-fit "$run/ngm6-fit.json")
fi
export TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/cache"
echo "Run directory: $run"
sbatch --parsable --job-name="$model" --chdir="$run" --output="$run/logs/%x-%j.out" \
    --ntasks="${MPI_RANKS:-8}" --mem="${MEMORY:-256G}" --time="${WALLTIME:-01:00:00}" \
    "$run/src/submit_ngm_stability.sh" --worker --model "$model" --output "$run/trajectory" \
    --checkpoint "$checkpoint" --index "${WRITE_INDEX:-0}" --delta "$delta" \
    --dt "${DT:-2.4039e-5}" --steps "${TEST_STEPS:-10}" --save-every 1 --diagnostics-every 1 "${args[@]}" \
    | tee "$run/job-id.txt"

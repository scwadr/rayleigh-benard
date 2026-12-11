#!/bin/bash
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --constraint=amd
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dedalus3
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
stage=$1
run=$2
if [[ $stage == compare ]]; then
    exec python "$run/src/compare_ngm_fullres.py" "$run" "$3" --rtol "$4"
fi
if [[ $stage == compare-stage1 ]]; then
    exec python "$run/src/audit_stage1.py" "$run"
fi
models=(none ngm2 ngm4)
task=$SLURM_ARRAY_TASK_ID
model=${models[task % 3]}
dt=$5
steps=$7
fields=$8
diagnostics=$9
variant=standard
trace_args=()
if [[ $stage == test ]]; then
    trace_args+=(--trace-state)
elif [[ $stage == diagnose || $stage == diagnose-dns ]]; then
    trace_args+=(--trace-state --trace-terms)
elif [[ $stage == diagnose-feedback ]]; then
    model=ngm4
    branches=(momentum buoyancy)
    variant=${branches[task]}
    trace_args+=(--trace-state --trace-terms --feedback "$variant")
    echo "NGM4 active feedback: $variant"
elif [[ $stage == diagnose-padding ]]; then
    model=ngm4
    paddings=(1.5 2.0)
    variant=${paddings[task]}
    trace_args+=(--feedback momentum --padding-test "$variant")
elif [[ $stage == diagnose-hzz-refinement || $stage == diagnose-retained-refinement ]]; then
    model=ngm4
    branches=(control omit_hzz_dx)
    variant=${branches[task]}
    trace_args+=(--feedback momentum --stage-test --all-stage-refinement refined --hzz-test "$variant")
    if [[ $stage == diagnose-retained-refinement ]]; then trace_args+=(--audit-retained); fi
elif [[ $stage == diagnose-refinement || $stage == diagnose-all-stage-refinement ]]; then
    model=ngm4
    branches=(control refined)
    variant=${branches[task]}
    flag=--stage1-refinement
    if [[ $stage == diagnose-all-stage-refinement ]]; then flag=--all-stage-refinement; fi
    trace_args+=(--feedback momentum --stage-test "$flag" "$variant")
elif [[ $stage == diagnose-stages || $stage == diagnose-stage1 ]]; then
    controls=(none ngm4)
    model=${controls[task]}
    trace_args+=(--feedback momentum --stage-test)
    if [[ $stage == diagnose-stage1 ]]; then trace_args+=(--audit-stage1); fi
fi
if [[ $stage == test && $task -ge 3 ]]; then
    variant=half_dt
    dt=$(python -c 'import sys; print(float(sys.argv[1])/2)' "$dt")
    steps=$((2 * steps))
    fields=$((2 * fields))
    diagnostics=$((2 * diagnostics))
fi
out="$run/$stage/$variant/$model"
mkdir -p "$out-work"
cd "$out-work"
if [[ $stage == test || $stage == production ]]; then
    mpiexec -n "$SLURM_NTASKS" python -m mpi4py "$run/src/rayleigh_benard.py" \
        --model "$model" --checkpoint "$3" --index "$4" --dt "$dt" --delta "$6" \
        --steps "$steps" --save-every "$fields" --diagnostics-every "$diagnostics" --output "$out"
    if [[ $stage == test && $task == 0 ]]; then
        python "$run/src/compare_ngm_fullres.py" "$run" test --rtol "${TEST_RTOL:-1e-4}" --replay-only
    fi
    exit 0
fi
mpiexec -n "$SLURM_NTASKS" python -m mpi4py "$run/src/run_ngm_pilot.py" \
    --model "$model" --nx 4096 --nz 1536 --checkpoint "$3" --index "$4" \
    --dt "$dt" --delta "$6" --steps "$steps" --save-every "$fields" \
    --diagnostics-every "$diagnostics" --output "$out" "${trace_args[@]}"
if [[ $stage == diagnose-stages || $stage == diagnose-stage1 || $stage == diagnose-*refinement ]]; then
    mpiexec -n "$SLURM_NTASKS" python -m mpi4py "$run/src/trace_ngm_stages.py" "$out"
    cp "$out/EVOLVED" "$out/COMPLETE"
elif [[ $stage == diagnose-padding ]]; then
    for phase in initial in_memory reloaded; do
        mpiexec -n "$SLURM_NTASKS" python -m mpi4py "$run/src/decompose_ngm_force.py" \
            "$out" "$out/$phase.json" --padding-phase "$phase"
    done
    cp "$out/EVOLVED" "$out/COMPLETE"
fi

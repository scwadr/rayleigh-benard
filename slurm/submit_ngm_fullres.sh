#!/bin/bash
# Submit from the repository root on PACE.
set -euo pipefail
mode=${1:-test}
case "$mode" in
    test|full|diagnose|diagnose-dns|diagnose-feedback|diagnose-padding|diagnose-stages|diagnose-stage1|diagnose-refinement|diagnose-all-stage-refinement|diagnose-hzz-refinement|diagnose-retained-refinement) ;;
    *) echo "Usage: bash slurm/submit_ngm_fullres.sh {test|full|diagnose|diagnose-dns|diagnose-feedback|diagnose-padding|diagnose-stages|diagnose-stage1|diagnose-refinement|diagnose-all-stage-refinement|diagnose-hzz-refinement|diagnose-retained-refinement}" >&2; exit 2 ;;
esac
scratch=/storage/scratch1/2/ashelestov3
input=$(realpath -e "${CHECKPOINT:-$scratch/check_paper_stabilized/check_paper_stabilized_s1.h5}")
root=${OUTPUT_ROOT:-$scratch/ngm-fullres}
mkdir -p "$root"
run=$(mktemp -d "$(realpath "$root")/workflow_XXXXXXXX")
mkdir "$run/src"
cp dedalus/{ngm_closures,run_ngm_pilot,compare_ngm_fullres}.py slurm/{ngm_fullres.sbatch,submit_ngm_fullres.sh} "$run/src/"
git rev-parse HEAD > "$run/repository-commit.txt"
index=${WRITE_INDEX:-0}
if ! [[ $index =~ ^[0-9]+$ ]]; then
    echo "WRITE_INDEX must identify a fixed, nonnegative write in the source file" >&2
    exit 2
fi
dt=${DT:-1e-5}
delta=${DELTA:-0.03712011342456736}
tol=${TEST_RTOL:-1e-4}
echo "Workflow directory: $run"

placement=(--constraint=amd)
if [[ -n ${PACE_PARTITION:-} ]]; then
    placement=(--partition="$PACE_PARTITION")
    if [[ $PACE_PARTITION == cpu-gnr ]]; then
        placement+=(--constraint=graniterapids)
    fi
fi
submit() {
    local id
    id=$(sbatch --parsable "${placement[@]}" --chdir="$run" --output="$run/%x-%A_%a.out" "$@") || return 1
    echo "${id%%;*}"
}
worker="$run/src/ngm_fullres.sbatch"
simulate() {
    local stage=$1 steps=$2 fields=$3 diagnostics=$4 array=$5
    shift 5
    submit --job-name="ngm_$stage" --array="$array" \
        --ntasks="${MPI_RANKS:-64}" --time="${WALLTIME:-08:00:00}" "$@" \
        "$worker" "$stage" "$run" "$input" "$index" "$dt" "$delta" "$steps" "$fields" "$diagnostics"
}
compare() {
    submit --job-name="ngm_check_$1" --ntasks=1 --mem=16G --time=01:00:00 \
        --dependency="afterok:$2" --kill-on-invalid-dep=yes "$worker" compare "$run" "$1" "$tol"
}

if [[ $mode == diagnose-padding || $mode == diagnose-stages || $mode == diagnose-stage1 || $mode == diagnose-*refinement ]]; then
    cp dedalus/decompose_ngm_force.py "$run/src/"
    if [[ $mode != diagnose-padding ]]; then cp dedalus/trace_ngm_stages.py "$run/src/"; fi
    if [[ $mode == diagnose-stage1 ]]; then cp dedalus/audit_stage1.py "$run/src/"; fi
    if [[ $mode == diagnose-*refinement ]]; then cp dedalus/refine_stage1.py "$run/src/"; fi
    tasks=0-1
    if [[ $mode == diagnose-retained-refinement ]]; then tasks=1; fi
    if [[ $mode == diagnose-hzz-refinement || $mode == diagnose-retained-refinement ]]; then
        cp dedalus/audit_hzz.py "$run/src/"
    fi
    dt=${DT:-1e-6}
    MPI_RANKS=${MPI_RANKS:-8}
    WALLTIME=${WALLTIME:-00:30:00}
    job=$(simulate "$mode" 1 1 1 "$tasks" --mem="${MEMORY:-256G}")
    echo "${mode#diagnose-} test array $job" | tee -a "$run/jobs.txt"
    if [[ $mode == diagnose-stage1 ]]; then
        analysis=$(submit --job-name=ngm_stage1_compare --ntasks=1 --mem=8G --time=00:10:00 \
            --dependency="afterok:$job" --kill-on-invalid-dep=yes "$worker" compare-stage1 "$run")
        echo "stage1 comparison $analysis" | tee -a "$run/jobs.txt"
    fi
    exit 0
fi
if [[ $mode == diagnose* ]]; then
    steps=${TRACE_STEPS:-8}
    tasks=1-2
    if [[ $mode == diagnose-dns ]]; then tasks=0; fi
    if [[ $mode == diagnose-feedback ]]; then tasks=0-1; fi
    job=$(simulate "$mode" "$steps" "$steps" "$steps" "$tasks")
    echo "force diagnostic array $job" | tee -a "$run/jobs.txt"
    exit 0
fi
test_steps=${TEST_STEPS:-10}
dt=${DT:-2.4039e-5}
cp dedalus/paper-test/rayleigh_benard.py dedalus/paper_workflow.py "$run/src/"
realpath -e "${PAPER_SNAPSHOTS:-$scratch/snaps_paper}" > "$run/paper-snapshots.txt"
test_job=$(MPI_RANKS=${TEST_MPI_RANKS:-${MPI_RANKS:-8}} WALLTIME=${TEST_WALLTIME:-${WALLTIME:-01:00:00}} \
    simulate test "$test_steps" 1 1 0-5 --mem="${TEST_MEMORY:-256G}")
echo "test array $test_job" | tee -a "$run/jobs.txt"
gate=$(compare test "$test_job")
echo "test comparison $gate" | tee -a "$run/jobs.txt"
if [[ $mode == full ]]; then
    prod=$(simulate production "${STEPS:-100}" "${FIELD_EVERY:-1}" "${DIAG_EVERY:-1}" 0-2 \
        --dependency="afterok:$gate" --kill-on-invalid-dep=yes)
    echo "production array $prod" | tee -a "$run/jobs.txt"
    analysis=$(compare production "$prod")
    echo "production comparison $analysis" | tee -a "$run/jobs.txt"
fi

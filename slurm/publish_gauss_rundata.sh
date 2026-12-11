#!/usr/bin/env bash
# Run from the PACE checkout. An optional argument selects a specific sweep.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
root=${SPIDER_ARCHIVES:-/storage/scratch1/2/ashelestov3/rayleigh-benard/gauss-discovery}
sweep=${1:-}
if [[ -z "$sweep" ]]; then
    marker=$(find "$root" -mindepth 3 -maxdepth 3 -path '*/flux_scale_sweep_*/figures_*/COMPLETE' \
        -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')
    [[ -n "$marker" ]] || { echo "No completed Gauss figure sweep in $root" >&2; exit 1; }
    sweep=$(dirname "$(dirname "$marker")")
fi
cd "$sweep"
sweep=$(pwd -P)
name=${sweep##*/}
[[ "$name" == flux_scale_sweep_* ]] || { echo "Expected a flux_scale_sweep directory" >&2; exit 1; }
figure_marker=$(find . -mindepth 2 -maxdepth 2 -path './figures_*/COMPLETE' -printf '%T@ %p\n' |
    sort -nr | sed -n '1s/^[^ ]* //p')
[[ -n "$figure_marker" && -s "$(dirname "$figure_marker")/metrics.csv" ]] ||
    { echo "No completed figure metrics in $sweep" >&2; exit 1; }

branch="results/$name"
echo "Publishing $sweep to $branch"
work=$(mktemp -d)
git -C "$repo" worktree add --quiet --detach "$work" HEAD
trap 'git -C "$repo" worktree remove "$work" || echo "Publication worktree retained at $work" >&2' EXIT
dest="$work/rundata/$name"
mkdir -p "$dest"
cp -r "$(dirname "$figure_marker")/." "$dest/"
cp scale_plan.json interpolated.csv "$dest/"
# Preserve width and attempt paths so candidates and errors can be traced.
find . -type f \( -name 'gauss.csv' -o -name 'general-discovery_*.json' \
    -o -name 'ngm6_*.json' -o -name 'ngm6-products.npz' -o -name 'sixth-order-candidate_*.json' \
    -o -name 'failure_*.json' -o -name 'unavailable*.json' -o -name 'calibrations.json' \
    -o -name 'saved_models.json' -o -name 'model-sources_*.json' -o -name 'array_job.txt' \
    -o -name 'plot_job.txt' \) -exec cp --parents -t "$dest" -- {} +
git -C "$work" add -- "rundata/$name"
git -C "$work" commit -qm "Archive Gauss sweep $name"
git -C "$work" push origin "HEAD:refs/heads/$branch"
echo "Published $branch at $(git -C "$work" rev-parse --short HEAD)"

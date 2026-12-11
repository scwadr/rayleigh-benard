# Agent instructions

- Commit each logical change.
- Use Git exclusively to sync repository files between this workspace and PACE.
  Never connect to PACE via SSH or SCP. Provide Bash and Slurm commands for
  the user to run from their PACE shell.
- Programs run only on remote headless Georgia Tech PACE. Do not run scientific
  tests or pipelines locally; use static source, notebook JSON, and whitespace
  checks. State what was and was not validated.
- Both pipelines use the pinned external `PySPIDER`; leave it unmodified and
  do not reintroduce a vendored implementation. The `pyspider-runtime` cell in
  `COnvection-FILTER-Copy2.ipynb` handles package selection and source snapshots.
- Keep the native Gauss workflow definitions in its discovery notebook. Slurm
  launchers should select notebook cells instead of maintaining Python copies.
- Preserve Copy2's tagged workflow cells. Keep model discovery and run archiving
  in notebook cells; save unique archives of candidates, errors, settings, data
  identity, source/package snapshots, and simulation parameters. Never overwrite
  prior archives or mislabel inferred provenance/training fits as validated.
- Keep the Gauss preprocessing notebook and the two Copy2 discovery notebooks as
  source. Clear execution outputs and counts before committing notebooks.
- Keep source code, workflow configuration, and documentation in Git. Store
  all research materials on PACE scratch, including papers, reference exports,
  inputs, snapshots, checkpoints, executed notebooks, metrics, plots, archives,
  logs, and caches. Record scratch paths and the source commit in run metadata.
  Use a unique directory per run and preserve earlier archives.

On PACE, create the scratch directories before submission:

```bash
export RB_SCRATCH=/storage/scratch1/2/ashelestov3/rayleigh-benard
mkdir -p "$RB_SCRATCH"/{runs,reference,materials,gauss-discovery}
export RB_DATA="$(mktemp -d "$RB_SCRATCH/runs/run_XXXXXXXX")"
export SPIDER_ARCHIVES="$RB_SCRATCH/gauss-discovery"
mkdir -p "$RB_DATA"/{logs,preprocessed,tmp,cache}
export TMPDIR="$RB_DATA/tmp" XDG_CACHE_HOME="$RB_DATA/cache"
git rev-parse HEAD > "$RB_DATA/repository-commit.txt"
```

From the PACE shell, copy existing research materials on PACE to scratch.
Verify the copy before removing the original.
Point workflow inputs and outputs to scratch with the settings in
[README.md](README.md), [docs/gauss.md](docs/gauss.md),
[docs/sweeps.md](docs/sweeps.md), and [docs/dedalus.md](docs/dedalus.md).
Pass `sbatch --output="$RB_DATA/logs/%x-%j.out"` when submitting a standalone
job. The sweep launchers direct their own logs to scratch.

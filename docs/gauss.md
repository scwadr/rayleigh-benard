# Native Gauss workflows on PACE

Use `prepare-numpy-files-chebyshev-gauss.ipynb` for both Gauss notebooks.
The original recovery notebook and the separate [Copy2 discovery port](#copy2-discovery-port)
have different libraries and run controls. Both use the unmodified pinned external
PySPIDER selected by `pyspider_runtime.py`. Run commands from the repository root.

Filtering evaluates a Gaussian convolution onto a new, support-safe interior
Gauss grid. It is not a wall-filter implementation or an interpolation-only
comparison with Copy2. The discovery port uses full-height Gauss integration;
the original recovery notebook currently overrides its scheme with truncated-grid
integration. Do not assume that the two notebooks have identical quadrature.

## Installation

### Use a Git checkout without pip

This option leaves installed packages unchanged. In a PACE terminal, clone to
a new directory, separate from the checkout used by your running sweep:

```bash
git clone --branch upstream-plus-quadrature https://github.com/pjo0213/PySPIDER.git "$HOME/PySPIDER-gauss"
git -C "$HOME/PySPIDER-gauss" checkout --detach ccc892cdc84fb183c13531a7fa654132acbe1818
```

In a fresh Jupyter kernel, run this configuration cell **before** the recovery
notebook's first code cell:

```python
import os
os.environ["SPIDER_CHECKOUT"] = os.path.expanduser("~/PySPIDER-gauss")
```

Then run the recovery notebook's existing code cells in order. The first code
cell puts this checkout's `src` directory first on this kernel's import path,
checks the pinned commit and clean package source, and prints the actual imported
path. The archive records the checkout and snapshots its package source. An old
installed `PySPIDER_SR` can remain in the environment; its distribution metadata
is not used to identify the active source checkout. Restart the kernel before
changing source checkouts. Do not update this checkout while its jobs are running.

For the batch launcher, set the same selection before submitting:

```bash
export SPIDER_CHECKOUT="$HOME/PySPIDER-gauss"
SPIDER_PREPROCESS=1 sbatch --export=ALL slurm/paper-test/run_gauss_recovery.sbatch
```

Existing dependencies still need to be available in the kernel (Python >=3.12,
NumPy, SciPy, z3-solver, findiff, numba-kdtree, JAX/JAXlib and h5py). This bypasses
installation of PySPIDER itself, not its dependencies. The batch launcher also
needs nbconvert and the `spider-gauss` kernel registration shown below. For
interactive Jupyter, an existing compatible kernel is sufficient.

You may use the existing environment for this option if its dependencies already
work, since no installed files are changed. Keep this project's notebooks and
output paths separate from the running sweep as well. No pip command below is
needed when using `SPIDER_CHECKOUT`.

### Alternative: install the pinned package

Use PACE, from this repository root. The examples use the existing `SPIDER`
Conda environment, Python >=3.12, and the repository's account/QOS defaults.
Install into a separate environment if retaining an installed old pin for
comparison. The package version remains 2.1.0, so force reinstall the exact pin:

```bash
module load anaconda3
source activate SPIDER
python -m pip install --no-deps --force-reinstall -r requirements-chebyshev-gauss.txt
python -m pip check
python -m ipykernel install --user --name spider-gauss --display-name 'SPIDER Gauss'
```

The environment also needs JAX/JAXlib, h5py, nbconvert and ipykernel, along with
the fork's dependencies. `--no-deps` preserves the existing scientific stack;
resolve missing dependencies before submitting. The notebook verifies the VCS
commit in the installed distribution's `direct_url.json`, not just its version,
and verifies that the imported package comes from that distribution.

## Original recovery workflow

First run preprocessing and a 32-domain diagnostic:

```bash
export SPIDER_SOURCE=/storage/scratch1/2/ashelestov3/snaps_paper/snaps_paper_s1.h5
export SPIDER_DATA=/storage/scratch1/2/ashelestov3/preprocessed_paper_data_gauss.npz
SPIDER_PREPROCESS=1 sbatch --export=ALL slurm/paper-test/run_gauss_recovery.sbatch
squeue -u "$USER"
```

Preprocessing refuses to overwrite an existing NPZ. If already prepared, omit
`SPIDER_PREPROCESS=1`; to regenerate, choose a new `SPIDER_DATA` name. The input
currently uses the production file's coordinate hash keys and physical z bounds
[0,1]. A different simulation requires checking those keys and bounds in the
preprocessing notebook. Snapshot pressure, buoyancy, velocity and vorticity
tasks must exist; vorticity is retained only in the data archive.

The batch script requests one process, four CPUs, 512 GB and 12 hours as starting
resource estimates. Adjust `sbatch --mem=... --time=...` to the dataset and queue;
these are not measured requirements. It uses serial matrix assembly because
forking after JAX initialization is unsafe. It creates executed notebooks under
`executed-notebooks/<job-id>/` and a Slurm log `rb_gauss-<job-id>.out`.

The original notebook currently hard-codes 32 domains; edit its domain cell before
using the environment settings below to compare larger runs. Request regression:

```bash
SPIDER_TEST_NDOMAINS=256 SPIDER_DIAGNOSTIC_ONLY=0 SPIDER_SEED=1 \
  sbatch --export=ALL slurm/paper-test/run_gauss_recovery.sbatch
SPIDER_TEST_NDOMAINS=512 SPIDER_DIAGNOSTIC_ONLY=0 SPIDER_SEED=2 \
  sbatch --export=ALL slurm/paper-test/run_gauss_recovery.sbatch
```

The checked-in notebook currently hard-codes 32 domains. To honor the batch
domain counts above, replace its `ndomains = 32 #int(...)` assignment with
`ndomains = int(os.environ.get("SPIDER_TEST_NDOMAINS", "256"))`. The launcher
defaults to a 32-domain diagnostic. Other controls: `SPIDER_FILTER_DX` (default 50),
`SPIDER_ARCHIVES` (default `run-archives`), `SPIDER_CONDA_ENV` (batch environment),
and optional `SPIDER_RUN_PROVENANCE` (a user-supplied JSON run record to archive).
Do not set the parallel override for this combined JAX/recovery workflow.

## What to inspect

1. **Input and filter checks.** Grid checks and uniform x/time checks must pass.
   Time differences come from `np.diff(t)` with no factor of ten. Quadrature
   polynomial and constant-filter checks run before filtering the data.
   `filter-checks.json` records constant, linear and second-moment errors.
   Compare the second-moment error with delta²/12; substantial error means the
   filter is underresolved. Passing these checks does not establish derivative
   commutation or conservation for the turbulent fields.
2. **Prescribed momentum residual.** Inspect `known-momentum.json` and printed
   contribution norms for dt(u) + u.grad(u) + grad(p) - nu*lap(u) - b*z_hat
   + div(tau). The reported residual is norm(sum contributions) divided by the
   sum of their norms. Smaller is better; there is no established universal
   acceptance tolerance. If it is large, investigate filtering, differentiation,
   data conventions and simulation parameters before trusting regression.
   Repeat with more domains and compare filter widths on the same data.
3. **Matrix geometry.** Inspect `matrix-diagnostics.json`, including singular
   values, row/column counts and numerical ranks. A true equation creates a
   near-null direction, so rank loss alone is not a failure. Many unconstrained
   directions or fewer training rows than candidate terms can make recovery
   ambiguous. More domains help sampling but do not cure exact dependencies.
4. **Candidates and stability.** Compare accepted equation coefficient ratios
   with the prescribed momentum coefficients after normalizing dt(u) to one.
   Inspect train and test errors and all support sizes, not just the printed
   winner. Repeat seeds and domain counts. Random row splits can put overlapping
   domains, and different tensor components of one domain, in both sets;
   they are not independent physical validation. Thesis selection needs a
   separate time block or simulation and recorded validation/selection reasons.
5. **Failure records.** A run lacking `complete.json` is incomplete. Check
   `failed.json`, attempt failure records and the Slurm log. Earlier failures
   (loading/filtering/matrix construction) may leave only partial checkpoints.
   A singular regression is not evidence for a physical equation.

Rayleigh=1e8 and Prandtl=1 are assumptions from repository source. Confirm them,
the velocity components, boundary conditions, resolution, dealiasing and time
integration configuration against the production run. Dedalus tau lifts and
discretization errors are additional possible contributors to a nonzero balance.

## Archives and validation status

Every recovery execution creates a timestamp-plus-UUID directory and snapshots
both notebooks, requirements, this guide, the shared dependency requirements/runtime helper, all Dedalus sources and
the imported PySPIDER package. It records git revision/dirty status, installed packages,
data path/size/mtime/SHA256, physical coefficients, settings, exact domains,
original and pruned matrices, term ordering, pruning and balance diagnostics.
Each regression attempt records its selection, settings, split rows, returned
candidate coefficient arrays and errors, even when the candidate is rejected.
The fork exposes best candidates at each support size, not every transient
optimizer iterate; those returned candidates are all preserved. Physical and
internally scaled coefficient/error conventions are explicitly distinguished.

Previous run directories are preserved. Source snapshots are labeled inferred
configuration, not confirmed simulation provenance. Candidates are labeled
training fits; the thesis-selected set is empty. Keep the executed notebook and
Slurm log with the archive when transferring results. NPZ hashing adds an I/O
pass, and source/matrix snapshots require extra storage.

Repeated pruning/archive execution now creates a new timestamp-plus-UUID archive
before writing matrices. NPZ writes use exclusive creation, just like JSON.
The new archive inherits input identity and source snapshots, records its parent,
and separately saves the notebook currently on disk. Repeating the final
regression cell copies its matrix checkpoints to a fresh archive, so switching
from diagnostics to regression does not require rebuilding matrices. A changed
domain count still requires rerunning domain/matrix construction and diagnostics.


## Copy2 discovery port

`COnvection-FILTER-Copy2-Chebyshev-Gauss.ipynb` is a separate, tagged discovery
notebook. The existing Copy2 and Gauss recovery notebooks are unchanged. It uses
the same pinned external PySPIDER selected by `pyspider_runtime.py`; no package
implementation is copied into the repository.

### Port coverage

| Tag | Work |
| --- | --- |
| `pace:setup` | Native input validation, unique archive, source/package snapshots, Gauss filtering and full measured stress/buoyancy flux |
| `pace:library` | Copy2 complexity-4/two-observable library, original symbolic exclusions, full-height Gauss integration, known momentum diagnostic |
| `pace:homogeneous` | Copy2 AIC sweep and jump-threshold recovery with random weak-row splits |
| `pace:closures` | All general tau trace/STF and phi candidates through the configured term count |
| `pace:inhomogeneous` | The six Copy2 exploratory forced-column experiments, recording actual target terms and skipped impossible term counts |
| `pace:baseline_residuals` | Gradient baseline calibration, shared/per-irrep stress fits, fitted/theoretical frozen-baseline correction searches and all returned candidates |
| `pace:archive` | General candidates before optional searches, final discovery summary and source-only simulation configuration |

Model discovery and archiving remain in notebook cells. Cell metadata records
the original Copy2/Gauss cell for review. Vorticity is included to retain Copy2's
library ordering; the Gauss preprocessor already saves it as `W`. General closure
predictors still use only resolved u, p and b with spatial derivatives.

This ports discovery, including its optional residual searches. Copy2's later
pointwise flux plots, integral-scale measurement and cross-width sweep/reuse
runner are not part of this entry point. Do not send this notebook to
`run_filter_sweep.py`, reuse uniform-grid fits, or apply its uniform-grid metrics
to these nonuniform arrays. Those modes are rejected when supplied in configuration.

### Scientific differences from Copy2

- Load native Gauss samples and reverse the historical velocity-name swap.
  Validate coordinates and use the actual uniformly sampled time differences.
- Use periodic x filtering and physical dz quadrature for Gaussian convolution
  onto a complete support-safe interior Gauss grid. This is not a wall filter.
- Pass `grids=[x,y,t]` and full mapped `chebyshev-gauss` quadrature to every
  shared, baseline and correction dataset. Every integration domain spans the
  entire interior z grid. There is no truncated-grid override or use of nominal
  mean dz for differentiation.
- Use `(domain_width-1)*dx` and `(domain_time-1)*dt` for characteristic scales;
  Copy2's historical factor of ten is not carried over.
- Baseline fields use periodic centered x differences and coordinate-aware
  second-order z differences. Their pointwise squared errors use physical Gauss
  weights, not equal weights per z node. These remain derivative approximations
  requiring resolution checks on PACE.
- Preserve Copy2's discovery libraries, symbolic exclusions, solver settings and
  candidate budgets. No numerical pruning is imposed on the shared library;
  closure/residual sublibraries retain their original zero/duplicate pruning.
  Singular regression failures remain failures, with their logs preserved.
- Discovery stages matrix input fields in temporary files inside the current
  archive stage. A fresh Python process maps the fields read-only and starts the
  pinned PySPIDER domain workers. Allow scratch space for one copy of the input
  fields for the largest assembly. The worker limit defaults to the Slurm CPUs
  per task, bounded by CPU affinity. Without a per-task value it uses the node allocation,
  or up to 64 affinity-visible CPUs when Slurm provides neither value. Set
  `"workers": 1` for the serial reference. The matrix archive records the
  worker count used. Repeated matrix keys use serial assembly to preserve rows
  and columns. Serial/parallel numerical comparison and timing require PACE.

The known momentum balance is a diagnostic, not an acceptance threshold. No
claim of numerical equivalence with Copy2 or physical validation is made.

### NGM2, NGM4 and NGM6 candidate discovery only

In a fresh kernel, leave `baseline_residuals` enabled. Run code cells **1–7**
and **17–27**, in order, counting the configuration cell as 1. Cells 1–7
prepare the measured SGS fields and weak integration. Cell 17 fits the
NGM2 gradient coefficient for stress and buoyancy flux. Cells 18–24 search
corrections to fitted and theoretical baselines using a library that includes
Hessian products. Cell 24 reports baseline and corrected target-relative
errors on the training weak rows. Cell 26 fits NGM6 and cell 27 archives the run as `ngm_only`.
The NGM path builds its own matrices and can skip the shared library,
momentum diagnostic and general recovery in cells 8–16. A sparse correction
from the broader library needs its terms inspected to identify an NGM4 form.

### Run on PACE

Prepare `preprocessed_paper_data_gauss.npz` with the existing Gauss preprocessing
notebook and use the [installation instructions above](#installation).
The batch entry point additionally uses `nbclient` and `nbformat` (normally
installed with nbconvert). From the repository root:

```bash
export SPIDER_DATA=/storage/scratch1/2/ashelestov3/preprocessed_paper_data_gauss.npz
sbatch --export=ALL slurm/paper-test/run_gauss_discovery.sbatch
```

All discovery families are enabled by default, with 256 sampled domains,
x/time sizes 64/40, physical filter width `50*dx`, maximum general term count 6
(including the target), and maximum correction predictor count 5.
Set `SPIDER_CHECKOUT` as in the existing Gauss workflow if using a pinned checkout.
`SPIDER_CONDA_ENV` defaults to `SPIDER`; `SPIDER_KERNEL` defaults to `spider-gauss`.

For a smaller first general-discovery check, create a configuration on PACE:

```bash
cat > /path/to/gauss-discovery-check.json <<'JSON'
{
  "domains": 32,
  "homogeneous": false,
  "inhomogeneous": false,
  "baseline_residuals": false,
  "closure_max_terms": 3
}
JSON
export SPIDER_DISCOVERY_CONFIG=/path/to/gauss-discovery-check.json
sbatch --export=ALL slurm/paper-test/run_gauss_discovery.sbatch
```

This reduced run does not validate the skipped discovery families. Omit the
configuration for the full port, or set all three stage switches to true and
restore the desired budgets. In interactive Jupyter, edit the first configuration
cell or inject `RUN_CONFIG` before running; it takes precedence over the JSON file.
`data_path`, `output_root`, `Rayleigh`, `Prandtl`, `filter_delta_dx`, and `seed`
are also configurable. The seed controls domain sampling; original regression
seeds/defaults are retained. Confirm simulation parameters against the actual run.

### Replay saved models on PACE

Run these commands from the updated worktree in the SPIDER environment. Each command
writes a new scratch directory. Pass a notebook's printed `DISCOVERY RUN` directory
to `score-run`, or a six-width sweep directory to the other two commands.

```bash
python gauss_flux_sweep.py score-run "$run"       # one filter width; gauss.csv
python gauss_flux_sweep.py reuse "$sweep"        # six widths; metrics and Figure 2
python gauss_flux_sweep.py extend-ngm6 "$sweep"  # reuse P1-P3; fit missing sixth-order models
```

The archive cell after the closure regressions saves coefficients, term names
and executable index contractions in JSON on scratch. Replay filters the same
DNS fields, checks the input SHA-256, coordinates, width and PySPIDER source
identity, and evaluates those contractions directly. Legacy archives with only
term names use the symbolic library to resolve them. Replay skips weak matrix
assembly and sparse regression. Within the requested directory the sweep picks
a returned fit at each width, preferring runs with NGM6 and then the most recent
run. The exact inputs are listed in `saved_models.json`. A missing general fit
blocks a six-width replay; individual missing predictor budgets yield gaps.
A single-run replay can also read an NGM-only archive. Saved combined stress
and flux baseline fits and recognized one-term Hessian corrections get separate
CSV rows from prescribed NGM2/4 and the reference-width calibration transfers.

The last scientific stage (`pace:ngm6`) measures the residual after prescribed
NGM4. It fits two alternative one-predictor contractions of third derivatives,
weighted by physical Gauss quadrature and elapsed time. The Gaussian Taylor
contraction has directional multiplicities 1, 3, 3, 1. The alternative contracts
gradients of Laplacians. Both use units of Delta^6/10368. Stress and buoyancy
flux each select the support and multiplier with the lowest training residual.
The earlier two thirds of snapshots supply training data, with at least two
snapshots reserved for evaluation. The candidate JSON records NGM4 and corrected
mean squared errors on both time intervals. The Figure 2 flux curves use **all**
snapshots for comparability with Copy2. Independent DNS runs are needed to
assess generalization. The notebook saves the candidates, selected fits and
partial sufficient statistics under `pace_ngm6_*`. The six-width collector
writes `gauss_ngm_orders_vs_delta.png` and PDF when sixth-order fits exist.

### Archives and success checks

For the six-width Figure 2 comparison, run `python gauss_flux_sweep.py submit`
from the repository root in the SPIDER environment. To finish an earlier sweep,
run `python gauss_flux_sweep.py resume /absolute/scratch/flux_scale_sweep_...`.
The launcher submits pending widths as Slurm array tasks using
`slurm/run_gauss_flux_sweep.sbatch` and schedules the plot job after the array.
Like the interpolated sweep, each width requests 64 CPUs, node memory, and
eight hours. Set `GAUSS_WALLTIME` before submission to override the width time
request for your allocation. Each submission records its sources, job IDs,
and Slurm logs in a new `batch_*` directory under the sweep.

On retry, filtering repopulates the fields for pointwise scoring. Returned
matrix archives from the same width are reusable when the input identity,
PySPIDER sources, data/assembly cells, sampling settings and symbolic library
match. The executed notebook records the reused archive. The Figure 2 search
requests P1–P3 with the original maximum search size. A singular power
initialization triggers a recorded retry with PySPIDER's combinatorial
initializer. A persistent singularity leaves the affected target and budget
unavailable. Missing stress components appear as gaps in the full-tensor
curve. The other candidates and prescribed fluxes are still scored.

Default output root:
`/storage/scratch1/2/ashelestov3/rayleigh-benard/gauss-discovery/`.
The Slurm log prints a unique execution directory and the notebook's unique
`DISCOVERY RUN` directory. The former retains source/executed notebooks, including
the partial executed notebook on ordinary Python/kernel failures. A killed job
may not reach cleanup; its last per-candidate checkpoint remains useful.

Stage 22 archives each correction library as soon as its assembly returns.
Stage 23 writes a residual-problem NPZ and term metadata for each target,
tensor representation, and baseline mode before searching support sizes.
Every candidate, including the zero-correction baseline, gets its own JSON
with the equation and weak-row training errors. Each solver attempt has a
start record. Singular solves and invalid returned target coefficients get
failure records and the search continues. A completed run with any such
failures is marked `COMPLETE_WITH_ERRORS`. The checkpoint path in each
candidate or failure record is relative to its stage directory.

Each scientific stage attempt gets a new directory. Reports use exclusive writes
and UUID names. `STAGE_RETURNED` only indicates that a cell returned (including
disabled optional cells). Exceptions produce `FAILED` and a traceback; an archive
directory alone never establishes success. Re-executing a cell preserves earlier
attempts; rerun dependent stages in order after changing upstream fields/settings.
Use a fresh kernel and full run for reproducible scientific comparisons.

The final `pace_archive-*` stage saves `discovery_*.json`, `completion_*.json`, and
either `COMPLETE` or `COMPLETE_WITH_ERRORS`. Check Slurm exit status, the completion
record, homogeneous failures, requested stage switches, candidate lists, finite
residuals, and filter/known-momentum diagnostics together. Captured homogeneous
errors are explicitly distinguished from a clean return. A run stopped before the
final stage is incomplete even if its general candidates were already archived.

Archives include all returned candidates and error histories, weak matrices,
terms/column weights, integration domains/weights/scales, coordinates/quadrature,
data SHA-256, effective settings, source/package snapshots and identities,
environment versions, and simulation configuration parsed without importing DNS.
Source-derived simulation provenance is labelled inferred; optional
`SPIDER_RUN_PROVENANCE` is labelled user supplied. Saved notebook source cannot
prove that an interactively edited unsaved cell was executed.

Local validation is restricted to notebook JSON, Python AST/compilation, static
port review and whitespace checks. No filtering, PySPIDER import/regression,
Dedalus, or scientific pipeline has been run locally. Full numerical validation,
domain-count/seed checks, derivative/quadrature convergence and scientific model
assessment must be performed on PACE.

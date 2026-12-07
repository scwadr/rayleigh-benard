# Copy2 sweeps on PACE

Both pipelines now use the external package in `requirements-pyspider.txt`.
Install it in the PACE environment before these commands (see [README](../README.md)).
The sweep snapshots the selected package on scratch and records its revision
and source hashes. This consolidation preserves Copy2's scientific cells.

## What will run

Both submissions use the same completed integral-scale measurement and scale
plan. New plans normally contain Delta/li = **0.05, 0.2, 0.4, 0.6, 0.8, 1.0**.
The five original widths may be reduced uniformly to fit available filter
support; 0.05 stays exact. Read the measurement log for the actual plan.

| Submission mode | Work at each width | Comparison curves |
| --- | --- | --- |
| `discover` | Filter data, discover general tau/phi closures (or reuse compatible saved fits), evaluate discovered and prescribed fluxes, archive all candidates | Discovered models versus prescribed gradient and gradient-plus-Hessian |
| `prescribed` | Filter data, evaluate prescribed fluxes, archive results; no library integration or model discovery | Prescribed gradient versus prescribed gradient-plus-Hessian |

Discovery mode is the same general-discovery mode introduced before the 0.05
and scratch-isolation changes. It still skips the optional frozen-baseline
residual searches that failed in the original sweep. It is not the original
unrestricted notebook execution. These are Figure-2-style comparisons on the
convection data, not reproductions of the paper's F1/F2 datasets.

Each width is a separate Slurm array task and Python process. A failed width
does not cancel sibling tasks or the other submission. The default `%1` runs
at most one width per array at a time; the two arrays may run concurrently.
Each width requests 64 CPUs, the node's available memory, and eight hours.
Shared input/site failures can independently affect multiple tasks.

Automatic plotting uses `afterok` on the whole array and therefore requires
every task to succeed. If the minimum-index task fails, it never submits the
plot job; if another task fails, the submitted plot dependency cannot succeed.
In either case, successful archives remain intact. Do not interpret a missing
plot as missing successful data. This follows the documented
[Slurm array dependency behavior](https://slurm.schedmd.com/job_array.html).

## Launch on PACE

Update the PACE checkout with these changes, then run the commands from that
checkout. The Slurm scripts activate `${SPIDER_ENV:-SPIDER}` via `anaconda3`.
The default input is
`/storage/scratch1/2/ashelestov3/preprocessed_paper_data.npz`.

First submit measurement, unless a completed plan already includes 0.05:

```bash
bash slurm/submit_filter_workflow.sh measure
```

The helper prints a unique scratch submission directory and job ID. Wait for
measurement to succeed, then read its `logs/rb_measure_li-*.out`. The log prints
the measurement directory containing `scale_plan.json` and `COMPLETE`.
Set `PLAN` to that actual absolute path, not the placeholder below:

```bash
PLAN=/storage/scratch1/2/ashelestov3/rayleigh-benard/filter_sweeps/measure_TIMESTAMP_ID/li_TIMESTAMP_ID/scale_plan.json

# Separate submission 1: general discovery plus prescribed benchmarks.
SWEEP_ARRAY=0-5%1 bash slurm/submit_filter_workflow.sh discover \
  --scale-plan "$PLAN"

# Separate submission 2: prescribed benchmarks only.
SWEEP_ARRAY=0-5%1 bash slurm/submit_filter_workflow.sh prescribed \
  --scale-plan "$PLAN"
```

If the plan contains only five widths (an older plan, or a support-limited plan
with a duplicate removed), use `SWEEP_ARRAY=0-4%1` for both submissions. Old
plans are immutable and do not automatically gain 0.05.

Record the two printed submission directories and array job IDs. The helper
uses `mktemp -d` separately for every invocation, with `discover_` and
`prescribed_` prefixes; the two runs cannot share their generated directories
with these commands. Each also stores its job ID in `submission.txt`.

Existing archives are never overwritten. Fresh discovery runs use the pinned
PySPIDER implementation. Add `--reuse-runs /path/to/completed/new-package/runs`
only for archives created with the same package identity and compatible inputs
and settings. Legacy vendored-SPIDER fits are rejected for reuse, but remain
available for archive-only inspection/plotting. The prescribed-only submission
evaluates its own benchmarks in its own directory.

## Where everything goes

All generated workflow files are under this scratch base:

```text
/storage/scratch1/2/ashelestov3/rayleigh-benard/filter_sweeps/
  measure_TIMESTAMP_RANDOM/
    submission.txt
    logs/rb_measure_li-*.out
    bootstrap/                         initial runtime/cache files
    li_TIMESTAMP_RANDOM/
      scale_plan.json, measurement.json, li_moments.npz, COMPLETE
      executed_notebook.ipynb, source_* source snapshots
      runtime/                         temporary files, caches, working source copy

  discover_TIMESTAMP_RANDOM/           first independent submission
    submission.txt
    logs/rb_filter_check-ARRAY_TASK.out
    bootstrap/                         plot-job bootstrap/runtime files
    sweep_ARRAY/
      comparison_job.txt               present after plot submission
      logs/figure2-JOB.out
      runtime/task_TASK/               array-task bootstrap/cache files
      TIMESTAMP_delta_dx_WIDTH_RANDOM/  unique per-width run
        execution.json, executed_notebook.ipynb, COMPLETE or FAILED
        shared_closures.json, shared_closure_progress.json (when fitted)
        discovery_TIMESTAMP_RANDOM/    equations, coefficients, libraries, provenance
        flux_TIMESTAMP_RANDOM/         flux.json, flux.csv, flux_moments.npz, sources
        runtime/                       working source copy, caches, temporary files
      comparison_runtime_RANDOM/       plotting caches and working source copy
      figure2_delta_TIMESTAMP_RANDOM/   cross-width plots and audit

  prescribed_TIMESTAMP_RANDOM/         second independent submission
    ...same directory structure with its own job IDs...
```

Discovery plots are `figure2_tau_P1_vs_delta.*` through `P5` and the equivalent
`figure2_phi_P1_vs_delta.*` through `P5` with default predictor budgets. The
prescribed-only plots are `figure2_tau_N0_vs_delta.*` and
`figure2_phi_N0_vs_delta.*`. Each is saved as PNG, PDF and SVG. Every comparison
directory also contains `analysis.json`, `analysis.txt`, `metrics.csv`, source
copies, the scale measurement/plan, and a completion or failure marker.
Plots have closure accuracy, local-flux accuracy and mean-flux ratio panels.

Input data is read in place. Source snapshots and execution working directories
are on scratch; Python bytecode, temporary files, and configured scientific
library caches are redirected there. The original checkout supplies read-only
source/Git provenance; Git optional index writes are disabled. No output is
intentionally written to project/home storage. Previously downloaded logs and
plots in the local repository are not deleted or moved.

## Monitor and inspect failures

Replace `ARRAY_ID` with each submission's actual job ID:

```bash
squeue -j ARRAY_ID
sacct -j ARRAY_ID --format=JobID,State,ExitCode,Elapsed
```

For a failed width, inspect its submission log and per-width `execution.json`
or `FAILED` file. A node kill or hard timeout can prevent final markers from
being written; use Slurm state as well. Do not resubmit the whole array merely
because one width failed. Successful per-width archives remain usable.

To rerun only plotting/auditing after a complete sweep, set `SWEEP` to its
actual `sweep_ARRAY` directory and use the matching mode:

```bash
bash slurm/submit_filter_workflow.sh plot \
  --compare-runs "$SWEEP" --scale-plan "$PLAN" --discovery-benchmarks

# For the separate prescribed-only sweep instead:
bash slurm/submit_filter_workflow.sh plot \
  --compare-runs "$SWEEP" --scale-plan "$PLAN" --prescribed-only
```

Add `--verify-only` to audit without plotting. This does not relaunch discovery
or field evaluation. The full-plan audit rejects missing widths; it does not
silently draw an incomplete curve. Plot submission logs get their own fresh
`plot_TIMESTAMP_RANDOM/` directory, while plots/audits are saved under `SWEEP`.

This run sheet was checked against the submission scripts and notebook output
paths. No numerical run or submission was performed from the development host.

## Complete notebook run

On PACE, run preparation/discovery/archive cells from the top, then the single
replacement flux cell (`dc5ac1e7`). Skip the two legacy flux cells;
they remain only for historical reference. The default filter
width is **Delta/dx=50**. The order is:

1. Imports, controls, loading, filtering, measured tau/phi, and library integration.
2. Broad homogeneous AIC sweep and jump search.
3. General tau and phi discovery from the original shared library.
4. Consolidated original inhomogeneous regression experiments.
5. Fitted/theoretical gradient comparisons and residual discovery.
6. Discovery archive, then the replacement cell combining tiled flux evaluation,
   flux archiving and optional single-width plots.
7. Optional original diagnostic plots for interactive notebook use only.

The `filter-sweep-comparison` cell compares archived scales only when
`SWEEP_COMPARE_CONFIG` is set; `measure-integral-scale` measures ell_i only when
`LI_CONFIG` is set. Otherwise they do nothing. Do not rerun the crop cell alone: like the original,
it crops arrays in place. Start from loading for a new filter width.

For optional overrides, define `RUN_CONFIG` before the controls cell, for example
`RUN_CONFIG = {'delta_dx': 25, 'workers': 32}`. Without overrides, original
scientific defaults apply. Gradient comparisons run by default.


## Explicitly reduced runs

Overrides include `--closure-max-terms`,
`--maximum-correction-terms`, `--domains`, `--domain-width`, `--domain-time`,
`--time-start`, `--time-stop`, and `--alpha`. These change the run and are archived.

- `--skip-inhomogeneous-experiments` remains a compatibility no-op: those
  experiments are always excluded. `--homogeneous-max-k` is no longer accepted.
- `--skip-baseline-residuals` (alias `--skip-second-order`) omits gradient calibration
  and residual searches; general discovery still runs, and prescribed first/second-order
  flux benchmarks remain. Add `--flux-include-general` for general-candidate fluxes.
- `--skip-flux` omits flux evaluation.

SGS discovery and library integration can still be expensive. A reduced
execution check is possible, but is not equivalent to the complete run:

```bash
sbatch --array=0-0 slurm/run_filter_sweep.sbatch --domains 64 --time-stop 80 --maximum-correction-terms 1 --skip-flux
```


## Flux execution controls

`--flux-tile-size`, `--flux-workers`, `--flux-batch-size`, and `--flux-cache-mib`
tune the tiled evaluation without changing the averaging window. Cache limits
are per active worker. All times use trapezoidal weights; spatial tile moments
are weighted by retained point counts. These are ratios of integrated moments,
not averages of per-frame accuracies. Arrays and candidate workspaces add to
the cache memory requirement.

For archive-only P1/P2/P3 versus prescribed-model plots and snapshot diagnostics,
see [diagnostics](diagnostics.md).

## Relation to the paper

The local paper `2D_Incompressible_SGS_Paper_2 (44).pdf`, pages 3–9,
defines Figure 2(a), (b), and (c) as velocity flows F1, F2, and F3. They
are not stress and scalar-flux panels. F1 has inverse-cascade initial
conditions; F2 has freely decaying initial conditions. These benchmarks use
viscosity 1e-5, a periodic square of side 2*pi, and five models: NGMR,
NGM4, similarity, dynamic mixed, and dynamic Smagorinsky.

The supplied convection workflow is a different data set. Its tau and phi
plots are useful analogous diagnostics, but cannot reproduce F1/F2 or the
four unavailable benchmark models. The paper's NGMR includes the residual
evolution equation (3.7); algebraic corrections discovered by the notebook
are not this model. Original F1/F2 DNS data and the remaining model
implementations are needed for the full paper comparison. The scalar phi
expansion is an extension to convection, not a curve in this paper.

## What matches and what differs

Source inspection confirms that the flux cell uses the prescribed stress
formulas (3.1)–(3.4): gradient coefficient Delta^2/12, Hessian coefficient
Delta^4/288, and both mixed-derivative contributions. It contracts stress
with the symmetric velocity gradient for energy flux. The accuracy uses
the ratio of time-integrated moments in (3.8)–(3.9), with trapezoidal time
weights and spatial/component contractions. The three plotted metrics are
closure accuracy, local-flux accuracy, and mean modeled/reference flux.

The current filter uses Gaussian sigma=Delta/sqrt(12), finite support,
edge padding, and retained fine-grid values. The paper additionally
projects onto a coarse grid with resolution Delta. The notebook's
`alpha*(delta+1)` initial trimming has a fallback that leaves these arrays
untrimmed, followed by a fixed 50-point crop. Full sweep runs then apply
the baseline-fit support crop plus derivative margin. The new prescribed
mode preserves that same support crop so existing results can be reused;
it does not correct the underlying filtering convention or introduce the
paper's projection. First derivatives use numpy.gradient and Hessians use
sixth-order finite differences. These are not an assertion of numerical
equivalence to the paper's spectral workflow.

The comparison labels the results as convection stress/scalar flux and
records these limitations in `analysis.txt`. Matching formulas and archive
integrity are not independent numerical validation of the computed fields.


## Validation and package migration

Keep the legacy revision and candidate in separate processes/environments and
use the same NPZ, domains, weights, term order, seeds and regression settings.
Compare shared tau/phi matrices and, if supported, optional baseline/residual
matrices: shapes, term ordering, column scales, finite values, relative matrix
errors and singular-value structure. Also evaluate each known/archived equation
on both matrices. Report observed differences instead of assuming exact equality.

Then compare fresh closure fits and flux outputs, and rerun the native Gauss
diagnostic plus recovery. Check prescribed-only and discovery runs, snapshot
imports, fresh archive creation, and rejection of mismatched legacy reuse.
Fresh runs must never overwrite the successful baseline archives. No numerical
acceptance threshold or passing result is asserted by this audit.


Historical restoration and migration audits, and old job-specific recovery commands,
remain in Git history. Current workflows still require PACE numerical validation;
source preservation and archive integrity do not establish numerical equivalence.

# Copy2 discovery on the native Gauss grid

`COnvection-FILTER-Copy2-Chebyshev-Gauss.ipynb` is a separate, tagged discovery
notebook. The existing Copy2 and Gauss recovery notebooks are unchanged. It uses
the same pinned external PySPIDER selected by `pyspider_runtime.py`; no package
implementation is copied into the repository.

## Port coverage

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

## Scientific differences from Copy2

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
- Matrix construction is serial to avoid forking after JAX initializes threads.
  Full-height domains and complexity-6 corrections can be expensive; resource
  requests are estimates, not measured requirements.

The known momentum balance is a diagnostic, not an acceptance threshold. No
claim of numerical equivalence with Copy2 or physical validation is made.

## Run on PACE

Prepare `preprocessed_paper_data_gauss.npz` with the existing Gauss preprocessing
notebook and use the environment/kernel installation in `CHEBYSHEV_GAUSS_RUN.md`.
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

## Archives and success checks

Default output root:
`/storage/scratch1/2/ashelestov3/rayleigh-benard/gauss-discovery/`.
The Slurm log prints a unique execution directory and the notebook's unique
`DISCOVERY RUN` directory. The former retains source/executed notebooks, including
the partial executed notebook on ordinary Python/kernel failures. A killed job
may not reach cleanup; its last per-candidate checkpoint remains useful.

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

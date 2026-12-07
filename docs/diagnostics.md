# Model comparison and stress diagnostics

## Stress and energy-flux snapshot diagnostic

Submit from the repository root on PACE, in the environment used for analysis:

```bash
sbatch slurm/audit_stress_snapshot.sbatch --time-index 50
```

The default input is the repository's `rundata` comparison, containing the six
widths from sweep 14103830. For another completed **discovery** comparison use
`--comparison /absolute/path/to/figure2_delta_...`. Do not pass a sweep root or
the prescribed-only comparison. All planned widths are required. The input NPZ
and the original discovery archives must still exist at their recorded PACE
paths: the script reads the archived notebook and `coordinates.npz` from them.
No regression, library integration, simulation, or time-average recomputation
is performed. Existing archives and the pinned external PySPIDER are unchanged.

The Slurm launcher requests 32 GB, four CPUs, and four hours; these are estimates,
not measured resource requirements. It saves logs and outputs on scratch. Allow
space for one uncompressed input field trajectory (about 14 GB for the original
286-frame data) plus the saved snapshot arrays. It extracts one NPZ member at a
time, hashes it, memory-maps the requested frame, then removes that temporary
member. Velocity hashes are checked against the measurement plan. Buoyancy's
member hash is recorded; the original plan contains no buoyancy hash to verify.

Each unique `field-plots/stress_audit_.../` contains:

- `width_000/` through `width_005/`: one directory per increasing filter width.
- `archived_fields.png`: rows tau_xx, tau_xy, tau_yy, Pi_u; columns definition,
  NGM4, P2, P3. All four columns share a color range within each row.
- `archived_errors.png`: corresponding signed model-minus-definition maps.
- `consistent6_fields.png` and `consistent6_errors.png`: the same comparison
  using sixth-order first derivatives for both NGM4 and strain.
- `fields.npz` in each width directory: coordinates, time, and full tensor/flux
  arrays for both conventions, without plotting downsampling.
- `instantaneous_metrics.csv`: A, relative L2 error, cosine alignment, norm ratio,
  and the underlying moments, for full tau, trace, STF, xx/xy/yy, and Pi.
- `instantaneous_accuracy.png`: A(tau) and A(Pi) across all widths.
- Source reports/notebooks/scripts, selected coefficient records, component
  contraction checks, divergence RMS, trace-flux RMS, and spatial mean Pi in
  the audit JSON files. `COMPLETE` is written only on success; exceptions produce
  `FAILED` with a traceback. Earlier outputs are never overwritten.

## Definitions and checks

For each width the reference is computed directly from the original velocity
frame, using the archived Copy2 Gaussian filter:

`tau_ij = filter(u_i u_j) - filter(u_i) filter(u_j)`.

Copy2's stored velocity-key swap is retained: horizontal u is NPZ `V`, vertical
v is NPZ `U`. Products are formed **before** filtering. The fixed 50-point crop,
archived filter-support crop, and eight-point derivative margin are applied to
every model and reference. Grid coordinates are checked against the archived
discovery coordinates. The cropped domain changes with width, as in the figures.

`Pi_u = -S_ij tau_ij`, with `S_ij = (d_i ubar_j + d_j ubar_i)/2`.
This is the local SGS kinetic-energy transfer, not buoyancy conversion, the
divergence of the stress, or a transport flux vector. Both xy and yx contribute;
an independent xx + 2xy + yy contraction is checked. Trace contributions are
retained, and their RMS is reported because numerical divergence need not vanish.

NGM4 is `Delta^2/12 * (d_k u_i)(d_k u_j)` plus
`Delta^4/288 * (d_k d_m u_i)(d_k d_m u_j)`. Both mixed Hessian contributions are
included. The diagnostic evaluates the seven active P2/P3 term forms in the
downloaded comparison using explicit contractions, independently of the
notebook's symbolic term evaluator. Unknown active terms are rejected. It checks
the equation-to-RHS sign and normalization, and reconstructs full stress as
`STF(rank-2 RHS) + (trace RHS)/2 * identity`. Full tensor norms are checked against
the sum of STF norm squared and half the trace norm squared.

Instantaneous `A = <reference:model> / max(<reference:reference>, <model:model>)`.
For tensors the contraction includes all four entries, including xy twice.
This score penalizes amplitude mismatch as well as structural mismatch. Its
cosine and norm-ratio factors are saved separately. A single-timestep score
should not equal the earlier ratio of time-integrated moments. The earlier
time-averaged scores are saved separately in each width's audit for context.

## What source and archive inspection established

1. P2 and P3 in the figure mean two/three requested predictors **per trace/STF
   fit**, corresponding to archived candidate IDs 3/4 because the forced target
   counts as an equation term. The existing comparison already subtracts that
   target correctly. The diagnostic preserves these IDs and records actual
   nonzero counts; it does not substitute candidates 2/3.
2. The selected P2/P3 models in `rundata` are not NGM4 plus fitted corrections.
   They contain gradient products, buoyancy-gradient products, and, for some
   budgets/widths, velocity times second derivatives. None of these selected
   models contains NGM4's Hessian-square term. A larger predictor count does not
   make them a nested extension of NGM4.
3. Discovery minimizes a scaled weak-equation regression objective. It does not
   maximize the pointwise A(tau) or A(Pi) used in the figure. Better weak residuals
   do not establish better pointwise scores or energy transfer.
4. The archived evaluator mixes derivative conventions: NGM4's first-gradient
   term and strain use `numpy.gradient`, whereas discovered terms and Hessians
   use `findiff` with accuracy six. The `consistent6` experiment isolates this
   difference without refitting or overwriting the original convention. It is a
   sensitivity diagnostic, not an automatic correction of the published scores.
5. Copy2's original `alpha*(delta+1)` trim/fallback and edge-padded filtering are
   preserved. This is a known convention difference, not corrected here. No
   coarse-grid spectral projection is added. The historical archives use legacy
   SPIDER sources; evaluating their stored coefficients here does not relabel
   them as fits from the current pinned PySPIDER.

These findings explain why superiority over NGM4 is not guaranteed. They do
not prove that the earlier numerical implementation is error-free. The new
field outputs, derivative sensitivity, and component-level checks must be run
and reviewed on PACE before drawing that conclusion. Even successful checks
remain a priori diagnostics on the original discovery data.

Local validation: Python syntax/AST and notebook JSON checks, archived source
hash checks using the original LF line endings, all 24 selected trace/STF
candidate identities and supported active term forms, and Git whitespace checks.
No field evaluation, filtering, rendering, or scientific pipeline was executed
locally. The diagnostic does not execute the archived symbolic evaluator and
does not establish numerical agreement with its original time average.

## Compare archived sweep models

Run on a PACE compute node with the analysis environment activated:

```bash
MPLBACKEND=Agg python scripts/compare_sweep_models.py /absolute/path/to/figure2_archive
```

The input directory is the downloaded `rundata` equivalent: it must contain
`metrics.csv`, `analysis.json`, and `COMPLETE`. No discovery notebook, PySPIDER
import, original DNS arrays, filtering, or regression is needed. This standalone
archive reader also works on the feature branch without importing main's workflow.

The default compares discovered P1, P2, P3, the nonlinear/gradient/Clark model,
and NGM4. The last two are the prescribed gradient and gradient-plus-Hessian
models, respectively. P4/P5 are excluded. Override with
`--budgets 1 2` if desired. P denotes requested predictors, excluding the target;
stress uses that budget separately for trace and symmetric trace-free fits.
Unequal-budget stress pairs and zero-predictor candidates are excluded.

A unique `model_comparison_<timestamp>_<id>/` directory contains:

- `models_vs_dns.png` and `.pdf`: one figure, with stress on the left and scalar
  flux on the right. Stress axes use the paper's notation: `A(tau)`, `A(Pi)`,
  and `<Pi^LES>/<Pi^DNS>`. The horizontal axis is `delta = Delta/ell_i` when a
  measured scale plan is present. The caption uses "A priori benchmarks".
  Scalar axes use `phi` and `Pi_phi` and are explicitly labeled a convection
  extension; the model names in that column denote analogous scalar expansions.
- `selected_models.csv`: the plotted rows with candidate IDs and source paths.
- `pairwise_score_differences.csv`: scores A and B and their difference for each
  pair of models at each width. Higher accuracy is better; mean-flux ratio should
  be closer to one, so a positive difference is not automatically an improvement.
- Source hashes, a script copy, interpretation notes, and a completion marker.

Use `--output-root /absolute/scratch/path` to change the output parent. Previous
archives/results are never overwritten. Undefined metrics remain gaps. Missing
model/width combinations or duplicates raise errors instead of selecting a model.
The script trusts the prior archive audit; it does not revalidate DNS moments.

### What the paper compares

The repository paper, Section 3.2, equations (3.8)-(3.9), and Figure 2 (page 9),
compares each model with quantities computed from filtered DNS. Its models are
NGMR, NGM4, similarity, dynamic mixed, and dynamic Smagorinsky. Panels (a), (b),
and (c) are flows F1, F2, and F3. Each has stress accuracy, local energy-flux
accuracy, and mean modeled/DNS energy-flux ratio. Accuracy is a magnitude-aware
cross-correlation, with tensor contractions and spatial/time integration:

`A(reference, model) = integral(reference * model) / max(integral(reference**2), integral(model**2))`.

It is not Pearson correlation. All three plotted metrics ideally equal one.
Our discovered P2 is not automatically NGM4, and P3 is not NGMR: the latter
includes a separate residual evolution equation. The scalar comparison is a
convection extension. These plots compare training-data performance of our
models against their common reference, not independent validation on F1/F2.

Pairwise score differences are not model-to-model field differences. Computing
the latter requires model/model cross-moments or reevaluation of the fields;
the model/reference scores alone do not determine them.

Validation: Python syntax and whitespace checks only. Plotting and numerical
execution must be validated on PACE; no local scientific execution was performed.

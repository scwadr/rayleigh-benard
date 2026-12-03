# Stress and energy-flux definition diagnostic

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

# A posteriori benchmarks in Dedalus

## Full-resolution unfiltered restart on PACE

From the repository root on PACE, submit the full-resolution restart and
timestep test with this command.

```bash
bash slurm/submit_ngm_fullres.sh test
```

The test logs the initial state and every completed step, including maximum
absolute velocity component and buoyancy. A nonfinite-state exception gives
the step, simulation time, and affected fields. The earlier PACE test 16881826
found nonfinite NGM2 and NGM4 states at both tested timesteps. Its checks were
at the final step, so the onset time is unknown. To investigate at the same
elapsed time (0.0001) with smaller steps, use a test-only submission:

```bash
DT=1e-6 TEST_STEPS=100 bash slurm/submit_ngm_fullres.sh test
```

On PACE array 16882160, NGM2 first reported a nonfinite state at steps 7 and
8 for dt=1e-6 and 5e-7 respectively. NGM4 failed at step 3 for both.
To locate the early growth at the previously tested width and timestep, submit
the two closure trajectories with force tracing enabled:

```bash
DT=1e-6 TRACE_STEPS=8 bash slurm/submit_ngm_fullres.sh diagnose
```

Each `ngm_diagnose-*.out` contains `term step=` lines for momentum and
buoyancy advection and SGS forcing. Each line gives the largest absolute
component on the dealiased grid and its x and z coordinates, at the restart
and after each finite step. Inspect steps 0 and 1 first. Different terms can
peak at different locations. This diagnostic submits two jobs and preserves
their logs if either trajectory overflows.

PACE diagnostic 16882460 located both NGM4 force maxima at the uppermost
dealiased grid point after step 1. To check whether this also happens when
DNS alone advances the state, sample both closures on one DNS trajectory:

```bash
DT=1e-6 TRACE_STEPS=8 bash slurm/submit_ngm_fullres.sh diagnose-dns
```

Compare the `ngm2_*` and `ngm4_*` force peaks in `ngm_diagnose-dns-*.out`
with the corresponding active-model logs at the same steps. Step 0 compares
the operator evaluations on the shared restart. Later steps compare the
effect of evolving the fields under different equations.

DNS control 16882572 reproduced the NGM4 restart peaks. At step 1 its momentum
and buoyancy peaks remained 0.5943 and 9.4117. The coupled run reached 6.67e7
and 1.12e6 at the same step. To isolate the two feedback terms on the common
restart, use:

```bash
DT=1e-6 TRACE_STEPS=1 bash slurm/submit_ngm_fullres.sh diagnose-feedback
```

Task 0 applies the NGM4 momentum closure only. Task 1 applies the NGM4 buoyancy
closure only. Both measure both NGM4 forces at steps 0 and 1. Compare the
magnitudes and locations in each log against both the DNS and fully coupled
runs. A one-step completion provides diagnostic data only.

To split the momentum force on the two completed step-1 velocity fields,
submit this offline analysis from the repository root:

```bash
sbatch slurm/decompose_ngm_force.sbatch /storage/scratch1/2/ashelestov3/ngm-fullres/workflow_IrN4g1e4
```

The job loads the scale-one checkpoints and evaluates the archived closure
operators on the dealiased grid. In each branch, compare the reloaded NGM4
peak with its in-run trace first. High derivatives can be sensitive to the
grid-space checkpoint round trip. Each line gives the signed component at
its own absolute maximum, the component and coordinates, and the signed value
at the full NGM4 peak (same point and component for every term in the branch).
Use this last column to identify reinforcement or cancellation. The four
directional contributions are NGM2 and the NGM4-minus-NGM2 increment, each
split by the outer x or z derivative of the stress. A unique report inside
the input workflow records the peaks and pointwise reconstruction checks for
both branches.

For the numerical audit, the checkpoint-producing paper stabilizer and paper
production driver use the same impermeable, stress-free walls, pressure gauge,
Fourier/Chebyshev bases and first-order tau lifts as the pilot. The older
top-level `dedalus/rayleigh_benard.py` uses no-slip walls and another checkpoint.
The paper production run uses RK443 with a fixed step of 2.4039e-5 and 3/2
dealiasing. The reported active/passive comparisons use RK443, 1e-6 and
dealiasing 2. The DNS viscous term is implicit. NGM4 adds an explicit
divergence of products of second velocity derivatives. Its stability and
near-wall accuracy on the full grid require separate checks.

The same decomposition job also reports the endpoint residuals for vertical
velocity and the vertical derivative of horizontal velocity at both plates.
For each outer derivative, the `Hxx`, `Hxz`, and `Hzz` rows resolve the
fourth-order stress into pure horizontal, mixed (multiplicity two), and pure
vertical velocity-Hessian products. Read their signed `at_ngm4_peak` values
after checking that their sum reconstructs the archived directional increment
over the grid within the reported tolerance. A failed reconstruction is a
numerical finding to investigate before interpreting the separate terms.
Small endpoint residuals establish the imposed velocity conditions on the
saved field; they do not measure the accuracy of its higher derivatives.

To vary padding during evolution, submit the paired one-step test from the
repository root. Both tasks use the same unfiltered checkpoint write, RK443,
4096 by 1536 modes, physical width, and momentum-only NGM4 at dt=1e-6.

```bash
bash slurm/submit_ngm_fullres.sh diagnose-padding
```

Array tasks 0 and 1 evolve with padding 1.5 and 2.0 respectively. Each task
copies the velocity coefficients onto a common factor-2 diagnostic basis and
measures both wall residuals and the signed Hzz force contributions at the
full-force peak. Reports are written at restart (`initial.json`), immediately
after RK443 and before final output (`in_memory.json`), and after loading the
new full checkpoint (`reloaded.json`). All phases include reconstruction
residuals and peak coordinates. Inspect the six summary lines in the submitted
directory with `grep -h '^padding=' "$run"/ngm_diagnose-padding-*.out`.
Compare the two initial rows first, then compare in-memory rows across runs
and the in-memory/reloaded pair within each run. A successful one-step job
indicates diagnostic completion only. The solver captures rank-local float64
velocity coefficients at the three measurement points. Each phase is analyzed
in a fresh MPI process after the solver exits. This keeps the RK solver and
the full Hessian reconstruction out of memory at the same time. The EVOLVED
marker records successful capture and reload; COMPLETE follows all three
reconstructions. Defaults are eight ranks, 256 GiB and
30 minutes per task; MPI_RANKS, MEMORY and WALLTIME override those requests.

To locate the onset within RK443, use `bash slurm/submit_ngm_fullres.sh diagnose-stages`.
Task 0 evolves DNS and task 1 evolves momentum-only NGM4, both for one step
with evolution padding 1.5. The default timestep is 1e-6. Each captures the
restart (stage 0), the three completed intermediate states immediately before
their next explicit RHS evaluations, and the state returned by solver.step
(stage 4). The observer delegates each RHS evaluation to the installed Dedalus
implementation and checks its stage count and times. RK stage order follows
the tableau, so the stage times need not increase monotonically.

After evolution a separate MPI process measures horizontal-velocity curvature
on a common factor-2 grid, upper-wall slip, and the absolute amplitudes of the
eight highest vertical Chebyshev modes of horizontal velocity. Global mode
values are maxima over horizontal real Fourier coefficients. The two fixed-x
profiles also record peak curvature, endpoint curvature and slip, and the same
eight modes. Compare like stages in the two `stages.json` files under
`diagnose-stages/standard/{none,ngm4}/`. Coordinates and signed peak values
are recorded for the moving curvature maximum.

To submit the test, dependent production simulations, and final comparison
together, use this command. Each submission creates a new workflow directory.
The full workflow runs its own test.

```bash
bash slurm/submit_ngm_fullres.sh full
```

Both commands print the job IDs and the archive directory under
`/storage/scratch1/2/ashelestov3/ngm-fullres/`. The default input is write
index 0 of `/storage/scratch1/2/ashelestov3/check_paper_stabilized/check_paper_stabilized_s1.h5`,
the full-state checkpoint used by the paper production driver. The stabilization
script can write a checkpoint during error cleanup, so select an input from a
successful DNS job. Keep the input and any HDF5 shard files available through
the comparison. Set `CHECKPOINT` and `WRITE_INDEX` to select a different fixed write.

The test and production jobs execute a snapshot of
`dedalus/paper-test/rayleigh_benard.py`. All three standard trajectories
restart the complete, unfiltered 4096 by 1536 state with the paper stress-free
walls, fixed buoyancy, RK443, 3/2 dealiasing and fixed timestep 2.4039e-5.
The two model runs add momentum and buoyancy SGS terms at physical width
0.03712011342456736. The no-closure run replays the paper equations.

| Stage | Default execution | Result |
| --- | --- | --- |
| Test | 10 paper steps per model plus 20 half steps over the same interval | `field_errors.csv` compares timesteps. `paper_field_errors.csv` compares standard runs with archived paper DNS. |
| Production | 100 paper steps, duration 0.0024039, fields and diagnostics every step | `field_errors.csv` compares all three trajectories against archived paper DNS at matching times. |
| Final comparison | Latest synchronized paper and model writes | Field panels and mean wind profiles use the archived DNS. Transport time series use the new trajectories, including the DNS replay. |

By default the reference is `/storage/scratch1/2/ashelestov3/snaps_paper`.
Set `PAPER_SNAPSHOTS` to the directory of paper HDF5 sets or a single
set file. Keep virtual datasets and their shards together.
The report records each matched file, write index and physical time. If the
paper handler stopped writing one step before the endpoint, the figures use the
last common write and the report records both endpoint times. A missing interior
write or an ambiguous timestamp fails comparison.

The standard test DNS task also writes `test/paper_replay/report.json` and
`field_errors.csv` independently so its comparison survives a closure failure.

Relative L2 errors use physical-volume weighting for velocity and buoyancy
fluctuation. The default tolerance of 1e-4 applies to the timestep test and
the DNS replay. NGM-to-paper errors are measurements. Initial run fields must
agree to 1e-12 relative error. The volume Nusselt number includes modeled
vertical buoyancy flux. The late-window statistics describe this short interval.

`DELTA`, `TEST_RTOL`, `MPI_RANKS`, `WALLTIME`, and `OUTPUT_ROOT` are also
configurable. Each paper test task defaults to 8 MPI ranks on one AMD node,
256 GB total requested memory and one hour. Use `TEST_MPI_RANKS`, `TEST_MEMORY`,
and `TEST_WALLTIME` for test-specific overrides. An explicit `MPI_RANKS` or
`WALLTIME` applies to tests unless its test-specific override is set.
Set `PACE_PARTITION=cpu-gnr` to request the partition and require the
`graniterapids` node feature on simulations and comparisons. Verify the
effective partition and feature with `squeue -o '%.18i %.14P %f %R'`.
The default placement is AMD.
Production defaults to 64 MPI ranks, node memory and eight hours. Use the measured test runtime
and memory on PACE to size production. Record the printed directory as `run`
to check the submitted jobs and results:

```bash
cat "$run/jobs.txt"
sacct -X -j "$(awk '{print $NF}' "$run/jobs.txt" | paste -sd,)" --format=JobID,State,ExitCode,Elapsed
cat "$run/test/comparison/report.json"
cat "$run/production/comparison/report.json"   # full workflow
```

Each comparison writes its own `COMPLETE` after successful analysis. For a
failed simulation inspect its `ngm_*.out` in the printed directory. For a failed
timestep test inspect `field_errors.csv` and the comparison log before choosing
another timestep. Each workflow archives the submitted source, logs and per-run
settings. Retain the complete HDF5 output directories together with their shards.

## NGM2/NGM4 exploration: concrete first implementation

The prescribed models can be added to this Dedalus formulation as live symbolic
RHS expressions. The repository now includes `dedalus/ngm_closures.py`, an
experimental builder of stress components, buoyancy flux, their negative
divergences, and Pi diagnostics. It supports independent `none`, `ngm2`, and
`ngm4` choices for momentum and buoyancy. It does not modify the production DNS,
initialize a coarse state, implement a wall filter, or launch an LES.

The first executable step is an operator check on PACE, from the repository root:

```bash
sbatch slurm/verify_ngm_operators.sbatch
```

It uses `dedalus3`, not the SPIDER environment, and saves a unique directory under
`/storage/scratch1/2/ashelestov3/ngm-verification/`. The check constructs analytic
divergence-free, impermeable, stress-free velocity and fixed-wall buoyancy on a
32-by-32 Fourier/Chebyshev grid. Closed-form derivatives through third order
independently check all stress/flux components, negative divergences, mixed
Hessian multiplicity, and transfer signs. Reusing the same expressions after
changing the velocity tests that they track live fields. Coupled, uncoupled,
and zero-closure cases are included. This checks operators, not RK integration,
LES stability, wall-filter commutation, or agreement with filtered DNS.

### Run the time-stepping pilot on PACE

From the repository root submit the three independent trajectories together.

```bash
job=$(sbatch --parsable slurm/run_ngm_pilot.sbatch)
job=${job%%;*}
sacct -j "$job" -X --format=JobID,State,ExitCode,Elapsed
```

Array indices 0, 1 and 2 evolve the coarse baseline, NGM2 and NGM4 respectively.
The job loads Anaconda and activates `dedalus3`. The driver advances both
momentum and buoyancy using RK443 on a 512-by-256 grid with dealiasing 2.
The default 100 steps of size 1e-5 cover 0.001 free-fall time units. Every
member starts from the same analytic convection roll with stress-free,
impermeable walls and a fixed-wall buoyancy perturbation. This short run
exercises feedback. A turbulent DNS comparison requires a separately prepared
common initial state and synchronized references.

After all three elements finish, look for three COMPLETED states, zero exit
codes and a completion line in each log.

```bash
scratch=/storage/scratch1/2/ashelestov3
grep -H 'NGM pilot COMPLETE' "$scratch"/rb_ngm_pilot-"${job}"_*.out
```

Each completion line identifies a fresh run directory. It contains the settings,
driver and closure sources, HDF5 snapshots (including kinetic energy, volume
Nusselt number, divergence and active closure terms), a final full-state
checkpoint, and a `COMPLETE` file recording the final time and step count.
The driver checks all state fields for finite values at the output cadence and
after the final step. Compare model trajectories at matching physical times.

For a timestep sensitivity run with the same duration use
`sbatch slurm/run_ngm_pilot.sbatch --dt 5e-6 --steps 200 --save-every 20`.
For a prepared initial state pass `--checkpoint /absolute/path/to/state_s1.h5
--index -1` to the batch script. Supply a full scale-one Dedalus checkpoint on
the pilot grid with the same geometry and boundary conditions. The index selects
a write within the file. Prepare the DNS filter and constrained projection
separately before using this option for a DNS comparison.

### Suggested coarse-grid pilot matrix

Use the existing physical width `Delta = 0.03712011342456736` (the archived
`Delta/ell_i=0.4` point) for the first pilot. Keep Delta fixed in physical units
when changing the LES grid; its old `Delta/dx_DNS = 38.010996...` is not the LES
grid-spacing ratio. A 512-by-256 grid, followed by 1024-by-512 at the same Delta,
is a candidate resolution pair to test, not an established resolved LES grid.
Retain Lx=4, Lz=1, Ra=1e8, Pr=1 and identical initial resolved states.

| Run | Momentum SGS | Buoyancy SGS | Purpose |
| --- | --- | --- | --- |
| Coarse baseline | none | none | Error from coarse representation alone |
| NGM2 | NGM2 | NGM2 | Coupled second-order Gaussian expansion |
| NGM4 | NGM4 | NGM4 | Coupled fourth-order Gaussian expansion |
| Momentum ablations | NGM2 or NGM4 | none | Isolate momentum feedback |
| Scalar ablations | none | NGM2 or NGM4 | Isolate buoyancy feedback |

Each row evolves its own trajectory. Adding SGS to the existing fully resolved
DNS can test code plumbing, but changes the DNS equations and is not the intended
coarse-grid a posteriori experiment. Keep a separate, unmodified DNS continuation
as the reference. Start with the first three runs, then use the ablations if the
coupled result deteriorates. No discovered P models are needed for this pilot.

Before these runs, implement a shared initializer that records the DNS checkpoint,
write index and physical time; applies a declared boundary-compatible filter;
projects onto the chosen Fourier/Chebyshev space while enforcing incompressibility
and the velocity boundary constraints; and handles the homogeneous buoyancy
fluctuation `b-(1-z)` separately from the fixed conductive profile. Reconstruct
pressure through the constraints. Save one common initial state for all three
models. A resolution change through `load_state` or interpolation alone is not
evidence that this full initialization protocol has been performed. The same
filter/projection must be applied to synchronized DNS reference outputs.

Use the archived edge-padded/interior-only comparisons as an algebra check, not
as the definition of a full-domain wall filter. A boundary-compatible reference
will be a new, explicitly documented experiment. If a distance-dependent Delta,
wall damping, clipping, or eddy viscosity is added later, label that as a modified
model and retain the original pilot separately.

### Two convection-specific consequences

For a smooth exactly incompressible 2D velocity, the isotropic NGM2 formula gives
`Pi_u = -S:tau_NGM2 = 0` pointwise. For example, write the velocity-gradient
matrix as `[[a,b],[c,-a]]`, form its Gram matrix, and contract with its symmetric
part: the terms cancel. This is an algebraic identity, not an expected result
for buoyancy flux. It is included in the analytic check. Therefore NGM2 must not
be assumed to supply a conventional dissipative SGS energy sink. Numerical
divergence and projection errors can break that cancellation; report them.

At a flat wall, impermeability implies `w=0` and `d_x w=0`, but does **not** imply
`d_z w=0`. Fixed wall buoyancy implies `d_x b=0`, but does not set `d_z b=0`.
The NGM2 scalar model consequently gives
`phi_z = Delta^2/12 * (d_z w)(d_z b)` at the wall, potentially nonzero.
NGM4 adds further contributions. Do not silently set modeled wall heat flux to
zero or omit it from Nusselt diagnostics. For unit height and unit buoyancy drop,
the total vertical heat flux is `J_z = w*b + phi_z - kappa*d_z b`, and its
horizontal/time mean divided by kappa is the corresponding Nu.

Record the SGS mechanical boundary work as well:
`d<E>/dt = <b*w> - nu<|grad u|^2> - <Pi_u> - surface(u_i*tau_ij*n_j)/volume`,
under the ideal impermeable stress-free conditions that remove the other
mechanical boundary fluxes. Include discrete tau/constraint residuals when
auditing the numerical balance. The full stress can remain in the momentum
equation; do not remove its trace in just one member of a comparison.

### Driver work still needed before interpreting a posteriori results

- Replace hard-coded paths/grid/time controls with a per-run configuration and
  immutable manifest: model choices, Delta, initializer, sources, environment,
  resolution, dealiasing, timestep, and any wall modifications.
- Set a meaningful duration and output cadence. Current production overrides
  its advertised stop time with only 100 fixed steps, total time 0.0024039.
- Test timestep caps and successive halvings. The advective CFL object is
  currently unused in production, and activating it alone would not control
  the SGS derivatives. Failure under an explicit model must be preserved and
  investigated, not silently repaired with extra dissipation.
- Use dealias=2 initially for cubic transfer/budget diagnostics, or verify a
  quadrature-equivalent evaluation; quadratic RHS terms alone have a lower
  padding requirement. Check the actual projected energy budget.
- Compare early-time projected fields and later-time Nu, kinetic energy,
  spectra/profiles, dissipation, divergence, SGS transfer and budget residuals.
  Save full restart state independently for each model and retain failure logs.

PACE operator job 16663127 reported PASS for the analytic checks. The pilot's time-stepping results require separate PACE runs.

## What must evolve

The production solver is `dedalus/paper-test/rayleigh_benard.py`. It evolves
velocity `u` and buoyancy `b`, with pressure `p`, Fourier x, Chebyshev z,
stress-free impermeable walls, and fixed wall temperatures. It currently has no
SGS closure. Its `tau_u1`, `tau_u2`, etc. are numerical boundary-enforcement tau
fields, not the physical SGS stress tensor. Use distinct names such as
`sgs_stress` and `sgs_buoyancy_flux`.

There are three distinct experiments:

| Experiment | Fields used to evaluate closure | Feedback into equations | Interpretation |
| --- | --- | --- | --- |
| Diagnostic evaluation | Filtered DNS | None | A priori benchmarks |
| Diagnostic evaluation on an LES trajectory | That LES's evolving u and b | Only the selected driving closure | Comparison on one trajectory |
| Independent LES per model | Each model's own evolving u and b | Its own stress and scalar flux | A posteriori benchmarks |

Saving five closures on one velocity field does not produce five independent
LES predictions. Use one run per driving model for a posteriori comparison,
including an otherwise identical coarse run without a closure.

## Algebraic closures: separate output fields, not new prognostic variables

The nonlinear/gradient/Clark model, NGM4, and archived P1-P3 models are algebraic.
Construct their expressions from the evolving resolved fields. Pass the same
expressions to the PDE RHS and the analysis file handler. Do not freeze a NumPy
evaluation at initialization, or refresh a forcing field only after each complete
RK step: the nonlinear expressions must use the current RK-stage state.

For the prescribed models, with physical width Delta fixed for each run:

    tau_ij = Delta^2/12 * sum_k (d_k u_i)(d_k u_j)
             + Delta^4/288 * sum_kl (d_k d_l u_i)(d_k d_l u_j)
    phi_i  = Delta^2/12 * sum_k (d_k u_i)(d_k b)
             + Delta^4/288 * sum_kl (d_k d_l u_i)(d_k d_l b)

Omit the second term for the gradient model. In 2D, the Hessian contraction is
the xx contribution plus twice the xz contribution plus the zz contribution.
The scalar formula is a convection extension, not a model benchmark in the paper.
Use physical derivatives of u and b for these expressions, not the solver's
tau-lifted auxiliary `grad_u` and `grad_b` used for viscous/diffusive terms.

Component expressions provide an easily reviewed first implementation:

    stress_force_x = -(dx(tau_xx) + dz(tau_xz))
    stress_force_z = -(dx(tau_xz) + dz(tau_zz))
    scalar_force   = -(dx(phi_x) + dz(phi_z))
    Pi = -(tau_xx*dx(u_x) + tau_xz*(dz(u_x)+dx(u_z)) + tau_zz*dz(u_z))
    Pi_phi = -(phi_x*dx(b) + phi_z*dz(b))

Here `dx`/`dz` denote Dedalus differentiation operators, not grid spacings.
The velocity components must follow the Dedalus (x,z) convention; explicitly
map the archive's swapped/preprocessed component convention before porting fits.
Tensor/VectorField storage is available, but is unnecessary simply to save an
operator expression. Schematic integration into the current solver:

```python
# Define sgs_stress and sgs_buoyancy_flux as symbolic expressions first.
problem.add_equation(
    "dt(b) - kappa*div(grad_b) + lift(tau_b2) = "
    "-u@grad(b) - div(sgs_buoyancy_flux)")
problem.add_equation(
    "dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift(tau_u2) = "
    "-u@grad(u) - div(sgs_stress)")
# After building the solver, with a new scratch output directory:
snapshots.add_task(sgs_stress, name='sgs_stress')
snapshots.add_task(sgs_buoyancy_flux, name='sgs_buoyancy_flux')
snapshots.add_task(Pi, name='energy_flux')
snapshots.add_task(Pi_phi, name='scalar_variance_flux')
```

This is an integration sketch, not a runnable patch. Do not add algebraic stress
to the IVP unknown list without its defining equation. No additional initial
condition is required when it remains an expression of u and b.

## Exporting P1-P3 faithfully

Use the selected IDs in `rundata/metrics.csv` and the corresponding
`discovery_bundle.closure_models` in `sources/width_NNN/source_flux.json`.
Use `rhs_coefficients`, whose signs already solve for the target, rather than
copying signs from the printed homogeneous equation. Only nonzero terms are
needed. Build an explicit supported-term translator; do not eval printed strings.
Reject unknown terms and verify tensor index contractions and projections.

P counts predictors excluding the forced target. For these archives, P1-P3
correspond to requested_terms 2-4. Stress consists of separately fitted trace q
and symmetric trace-free tensor S; reconstruct `tau = S + q*Identity/2` in 2D.
Apply the STF projection to each rank-two expression as the archive evaluator
does, rather than interpreting its printed indices as a full unprojected stress.

At width_000, P2 includes a buoyancy-gradient product in both the trace and STF
stress fits. P3 adds velocity/second-derivative products. Scalar fits also include
terms beyond the gradient contraction. These are not automatically NGM4 or NGMR.
Support and coefficients can differ at other widths. Freeze the exact selected
model at one archived Delta for the first test; do not continuously refit it or
assume a universal Delta scaling for every fitted coefficient.

The isotropic stress can be absorbed into pressure for an incompressible flow,
but retaining full stress initially makes archive comparisons easier. If it is
absorbed later, record the pressure transformation; pressure-dependent fitted
terms must not silently change meaning.

## NGMR really does require an additional evolving field

The paper's online model is equations (3.15a-c), not merely the unregularized
residual equation (3.7). It evolves the symmetric trace-free Reynolds stress
R, uses the algebraic k in (3.12), and introduces regularizations (3.13)-(3.14).
In 2D, represent R with two independent scalar fields, Rxx and Rxz, with
Rzz = -Rxx. Include these fields in the IVP state and checkpoints, with their
evolution equations, initial conditions, and boundary treatment.

The paper's periodic-flow equations do not specify the missing convection-wall
conditions. Its sixth-order regularizations also require a deliberate bounded-
domain formulation and corresponding boundary conditions/tau treatment. Copying
the periodic model into this Fourier-Chebyshev solver is not sufficient. NGMR
also supplies no buoyancy SGS closure; that remains a separate convection model.

## Main numerical issues before calling this an LES benchmark

1. **Filtering and walls.** Existing fits/flux tests use interpolated fields,
   edge-padded Gaussian filtering, and an interior crop. A full-domain solver
   cannot crop away the walls. Specify a boundary-compatible filter, reference
   fields, and wall SGS flux/traction treatment; examine filter/derivative
   commutation errors. Any wall damping or closure modification changes the model
   and must be recorded and checked separately.
2. **Coarse representation.** Choose Nx, Nz independently of Delta and document
   the projection. Chebyshev spacing is nonuniform, so Delta/dx alone does not
   set vertical resolution. Initialize every model from the same filtered,
   projected DNS state satisfying incompressibility and boundary conditions.
   Do not assume loading the existing fine checkpoint performs this operation.
3. **Derivative consistency.** Archived metrics use finite differences on the
   interpolated grid; Dedalus uses spectral derivatives. On PACE, compare the
   ported expressions against archived evaluations on a common physical state
   and interior, then assess derivative convergence rather than expect identity.
4. **Stability.** The production script computes a CFL object but actually uses
   a fixed timestep and stops after 100 steps. An advective CFL criterion alone
   does not cover explicit SGS/high-derivative restrictions. Check timestep and
   resolution convergence, budgets, and high-mode energy before long runs.
   Do not silently clip backscatter or add dissipation to make a model survive.
5. **Dealiasing.** The existing 3/2 setting is appropriate for quadratic terms.
   Review the polynomial degree of each added expression; flux diagnostics are
   cubic even when the closure itself is quadratic. Evaluate diagnostic products
   with sufficient padding or verify equivalent accurate contractions.

## Proposed PACE validation sequence

First validate the algebraic gradient and NGM4 operators on fixed fields,
including mixed Hessians, sign, component order, and stress symmetry. Then port
the exact P1-P3 archive expressions, including trace/STF reconstruction. These
operator checks are prerequisites to interpreting a posteriori failures.

Start with one filter width and separate coarse runs: no closure, gradient,
NGM4, P1, P2, P3. For each, prescribe both the stress and scalar-flux choice;
stress-only, scalar-only, and coupled tests can distinguish their effects.
Use identical initial states, physical parameters, forcing and wall conditions.
Preserve independent checkpoints and manifests containing model IDs, physical
coefficients, source hashes, Delta, grid, timestep controls, and modifications.

Track kinetic energy, enstrophy, energy spectra (horizontal spectra and vertical
profiles for this geometry), mean energy flux, buoyancy flux, wall heat transport,
divergence error, high-mode content, and energy/scalar budget residuals. Heat
transport must include the modeled vertical scalar flux as well as resolved
advection and molecular diffusion. Save fields less frequently than scalar
diagnostics to control I/O.

Compare short-time fields to synchronized filtered DNS on the same resolved
space. For longer chaotic trajectories compare statistics and spectra over
matched intervals, with sampling uncertainty, rather than require pointwise
agreement indefinitely. Include closure transport and wall terms in the energy
budget: volume SGS transfer alone is not the entire bounded-domain balance.

The existing 101-snapshot burst is suitable for initial operator/short-time
checks; it does not establish adequate duration for long-time statistical
benchmarks. Freeze the measured initial/reference ell_i when labeling a fixed-
Delta run, or report a time-dependent ell_i explicitly without changing Delta.

## Sources and validation status

- Repository paper: Sections 3.2-3.4, especially (3.7), (3.12)-(3.15).
- [Dedalus fields and operators](https://dedalus-project.readthedocs.io/en/latest/notebooks/dedalus_tutorial_2.html)
- [Dedalus problems and solvers](https://dedalus-project.readthedocs.io/en/latest/notebooks/dedalus_tutorial_3.html)
- [Dedalus analysis tasks](https://dedalus-project.readthedocs.io/en/latest/notebooks/dedalus_tutorial_4.html)
- [Dedalus dealiasing](https://dedalus-project.readthedocs.io/en/latest/notebooks/dedalus_tutorial_1.html)

Checked solver source, archived JSON model definitions, notebook projection
logic, paper text, and official documentation. No Dedalus import, operator
evaluation, scientific test, or PACE simulation was executed for this design.
### First-stage boundary and forcing audit

Submit `bash slurm/submit_ngm_fullres.sh diagnose-stage1` on PACE. Two
one-step trajectories use the same checkpoint, 1.5 padding, and a default
step of 1e-6. A dependent job writes `stage1_comparison.json` in the printed
workflow directory. Each trajectory also writes `stage1_rows.json` under
`diagnose-stage1/standard/{none,ngm4}/`.

At the first intermediate RHS callback the stage-one linear solve has finished
and the RK buffers still hold its RHS and the applied stage-zero explicit load.
The audit identifies the upper slip equation through the solver's own
equation-row packing. It computes the maximum absolute coefficient residual
of `(M + dt H11 L) X1 - RHS1` on those rows. Compare
`matrix_residual_slip_units` (divided by dt H11), `rhs_slip_units`,
`direct_slip_coeff`, and `matrix_lhs_minus_direct_slip`. The independently
differentiated endpoint maximum `direct_slip_grid` uses physical-space units;
a spatial maximum can differ from a maximum over individual Fourier coefficients.

The audit verifies the equation fields against the packed RK forcing buffer,
then subtracts the converted momentum advection evaluated on each run's
captured initial velocity. The DNS remainder provides a numerical floor.
The comparison also differences the two actual total momentum loads pointwise
before taking maxima, reports the initial velocity coefficient mismatch, and
applies dt A10 to give the explicit stage-one RHS contribution. This weighted
load is evaluated before the implicit velocity/pressure solve.

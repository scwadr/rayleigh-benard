"""Advance a Rayleigh-Benard IVP with a coupled NGM closure."""

import argparse
import json
import math
from pathlib import Path
import shutil

import dedalus
import dedalus.public as d3
import h5py
from mpi4py import MPI
import numpy as np

from ngm_closures import build_ngm


def check_state(solver, comm, step, trace):
    # Field layout changes may communicate. Visit every field on every rank.
    local = np.empty(len(solver.state))
    for i, field in enumerate(solver.state):
        data = field["g"]
        if not np.isfinite(data).all():
            local[i] = np.inf
        elif trace and field.name in ("u", "b"):
            local[i] = np.max(np.abs(data), initial=0)
        else:
            local[i] = 0
    global_max = np.empty_like(local)
    comm.Allreduce(local, global_max, op=MPI.MAX)
    bad = [f.name for f, value in zip(solver.state, global_max) if not np.isfinite(value)]
    message = f"step={step} sim_time={solver.sim_time:.12g}"
    if bad:
        raise FloatingPointError(f"Nonfinite state {message} fields={','.join(bad)}")
    if trace:
        for field, value in zip(solver.state, global_max):
            if field.name in ("u", "b"):
                message += f" max_abs_{field.name}={value:.8g}"
    if comm.rank == 0:
        print(message, flush=True)


def trace_terms(terms, comm, coordinates, step):
    for name, expression in terms.items():
        field = expression.evaluate()
        field.change_scales(2)
        magnitude = np.abs(field["g"])
        peak = (-1., None, None)
        if magnitude.size:
            magnitude[~np.isfinite(magnitude)] = np.inf
            index = np.unravel_index(np.argmax(magnitude), magnitude.shape)
            ix, iz = index[-2:]
            x, z = coordinates
            peak = (float(magnitude[index]), float(x.ravel()[ix]), float(z.ravel()[iz]))
        peaks = comm.gather(peak, root=0)
        if comm.rank == 0:
            value, x_peak, z_peak = max(peaks, key=lambda item: item[0])
            print(f"term step={step} name={name} max_abs={value:.8g} "
                  f"x={x_peak:.12g} z={z_peak:.12g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("none", "ngm2", "ngm4"), required=True)
    parser.add_argument("--feedback", choices=("both", "momentum", "buoyancy"), default="both")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--nx", type=int, default=512)
    parser.add_argument("--nz", type=int, default=256)
    parser.add_argument("--delta", type=float, default=0.03712011342456736)
    parser.add_argument("--dt", type=float, default=1e-5)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--diagnostics-every", type=int, help="Use sparse u/b/vorticity snapshots and separate scalar diagnostics")
    parser.add_argument("--trace-state", action="store_true", help="Check the restart and every step; log velocity and buoyancy maxima")
    parser.add_argument("--trace-terms", action="store_true", help="Log SGS and advective peaks at the restart and each finite step")
    parser.add_argument("--padding-test", type=float, choices=(1.5, 2.0),
                        help="Run one momentum-only NGM4 step at this evolution padding")
    parser.add_argument("--stage-test", action="store_true", help="Capture RK443 stages at padding 1.5")
    parser.add_argument("--audit-stage1", action="store_true", help="Inspect stage-one matrix rows and stored explicit load")
    refinement = parser.add_mutually_exclusive_group()
    refinement.add_argument("--stage1-refinement", choices=("control", "refined"))
    refinement.add_argument("--all-stage-refinement", choices=("control", "refined"))
    parser.add_argument("--hzz-test", choices=("control", "omit_hzz_dx"))
    parser.add_argument("--audit-retained", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Prepared same-grid Dedalus state")
    parser.add_argument("--index", type=int, default=-1, help="Write index within checkpoint")
    args = parser.parse_args()
    mode = args.stage1_refinement or args.all_stage_refinement
    if args.audit_retained and args.hzz_test != "omit_hzz_dx":
        parser.error("audit-retained requires the omit_hzz_dx branch")
    if args.hzz_test and args.all_stage_refinement != "refined":
        parser.error("hzz-test requires all-stage refinement in both branches")
    if mode and (not args.stage_test or args.model != "ngm4"):
        parser.error("refinement requires the momentum-only NGM4 stage test")
    if args.audit_stage1 and not args.stage_test:
        parser.error("audit-stage1 requires stage-test")
    if args.stage_test and (args.padding_test or args.steps != 1 or not args.checkpoint
                            or args.model not in ("none", "ngm4") or args.feedback != "momentum"):
        parser.error("stage-test requires one momentum-only or DNS checkpoint step")
    if args.padding_test and (args.steps != 1 or args.model != "ngm4" or args.feedback != "momentum"
                              or not args.checkpoint or not args.diagnostics_every):
        parser.error("padding-test requires a checkpoint, one NGM4 momentum step and diagnostics-every")
    if min(args.steps, args.save_every) < 1 or not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("steps, save-every and dt must be positive, and dt must be finite")
    if args.nx < 8 or args.nx % 2 or args.nz < 8:
        parser.error("nx must be even and both grid sizes must be at least 8")
    if args.diagnostics_every is not None and args.diagnostics_every < 1:
        parser.error("diagnostics-every must be positive")

    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    comm = dist.comm
    out = args.output.resolve()
    if comm.rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        for src in (Path(__file__), Path(__file__).with_name("ngm_closures.py")):
            shutil.copy2(src, out / src.name)
    comm.Barrier()
    padding = 1.5 if args.stage_test else (args.padding_test or 2)
    xb = d3.RealFourier(coords["x"], size=args.nx, bounds=(0, 4), dealias=padding)
    zb = d3.ChebyshevT(coords["z"], size=args.nz, bounds=(0, 1), dealias=padding)
    bases = (xb, zb)
    p = dist.Field(name="p", bases=bases)
    b = dist.Field(name="b", bases=bases)
    u = dist.VectorField(coords, name="u", bases=bases)
    tau_p = dist.Field(name="tau_p")
    tau_b1 = dist.Field(name="tau_b1", bases=xb)
    tau_b2 = dist.Field(name="tau_b2", bases=xb)
    tau_u1 = dist.VectorField(coords, name="tau_u1", bases=xb)
    tau_u2 = dist.VectorField(coords, name="tau_u2", bases=xb)
    ex, ez = coords.unit_vector_fields(dist)
    ux, w = u @ ex, u @ ez
    dz = lambda field: d3.Differentiate(field, coords["z"])
    lift = lambda field: d3.Lift(field, zb.derivative_basis(1), -1)
    grad_u = d3.grad(u) + ez * lift(tau_u1)
    grad_b = d3.grad(b) + ez * lift(tau_b1)
    ra, pr = 1e8, 1.0
    nu, kappa = (ra / pr)**-0.5, (ra * pr)**-0.5
    stress_model = "none" if args.feedback == "buoyancy" else args.model
    scalar_model = "none" if args.feedback == "momentum" else args.model
    sgs = build_ngm(d3, coords, u, b, ex, ez, delta=args.delta,
                    stress_model=stress_model, scalar_model=scalar_model)
    force, scalar_force = sgs["sgs_force"], sgs["sgs_scalar_force"]
    if args.hzz_test == "omit_hzz_dx":
        from ngm_closures import hzz_dx_force
        force = force - hzz_dx_force(d3, coords, u, ex, ez, args.delta)
    dux = dz(ux)
    problem = d3.IVP([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2], namespace=locals())
    problem.add_equation("trace(grad_u) + tau_p = 0")
    momentum_eq = len(problem.eqs)
    problem.add_equation("dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift(tau_u2) = -u@grad(u) + force")
    problem.add_equation("dt(b) - kappa*div(grad_b) + lift(tau_b2) = -u@grad(b) + scalar_force")
    for wall in (0, 1):
        problem.add_equation(f"b(z={wall}) = {1-wall}")
        problem.add_equation(f"w(z={wall}) = 0")
        if wall == 0:
            bottom_slip_eq = len(problem.eqs)
        else:
            top_slip_eq = len(problem.eqs)
        problem.add_equation(f"dux(z={wall}) = 0")
    problem.add_equation("integ(p) = 0")
    solver = problem.build_solver(d3.RK443)

    initial = {"kind": "analytic convection roll"}
    if args.checkpoint:
        path = args.checkpoint.resolve()
        with h5py.File(path, "r") as checkpoint:
            if checkpoint["tasks/b"].shape[1:] != (args.nx, args.nz):
                raise ValueError("Expected a same-resolution scale-one checkpoint")
            missing = {field.name for field in solver.state}.difference(checkpoint["tasks"])
            if missing:
                raise ValueError(f"Incomplete restart state: missing {sorted(missing)}")
        write, _ = solver.load_state(path, index=args.index)
        initial = {"kind": "same-grid checkpoint", "path": str(path),
                   "index": args.index, "write_number": int(write)}
    else:
        # Streamfunction A sin(kx) sin(pi*z) enforces slip and impermeability.
        x, z = dist.local_grids(xb, zb)
        k, amplitude = np.pi / 2, 0.05
        u["g"][0] = amplitude * np.pi * np.sin(k*x) * np.cos(np.pi*z)
        u["g"][1] = -amplitude * k * np.cos(k*x) * np.sin(np.pi*z)
        b["g"] = 1 - z + 0.02 * np.cos(k*x) * np.sin(np.pi*z)

    start = float(solver.sim_time)
    if comm.rank == 0:
        settings = dict(model=args.model, nx=args.nx, nz=args.nz, delta=args.delta,
                        dt=args.dt, steps=args.steps, save_every=args.save_every,
                        initialization=initial, start_time=start, Ra=ra, Pr=pr,
                        diagnostics_every=args.diagnostics_every, trace_state=args.trace_state,
                        trace_terms=args.trace_terms, stress_model=stress_model, scalar_model=scalar_model,
                        domain=[4, 1], dealias=padding, timestepper="RK443",
                        dedalus_version=dedalus.__version__, mpi_size=comm.size)
        if args.stage1_refinement:
            settings["stage1_refinement"] = args.stage1_refinement
        if args.all_stage_refinement:
            settings["all_stage_refinement"] = args.all_stage_refinement
        if args.hzz_test:
            settings["hzz_test"] = args.hzz_test
        if args.audit_retained:
            settings["audit_retained"] = True
        (out / "settings.json").write_text(json.dumps(settings, indent=2))

    if args.padding_test or args.stage_test:
        def capture_phase(label):
            # Preserve the live coefficients before any checkpoint grid round trip.
            np.save(out / f"{label}_rank{comm.rank}.npy", u.copy()["c"], allow_pickle=False)
            if comm.rank == 0:
                (out / f"{label}_time.json").write_text(json.dumps(float(solver.sim_time)))

        if args.padding_test:
            capture_phase("initial")

    sparse = args.diagnostics_every is not None
    if sparse:
        # Keep each time series in one HDF5 set for the synchronized comparison.
        snapshots = solver.evaluator.add_file_handler(out / "snapshots", max_writes=args.steps + 1)
        diagnostics = solver.evaluator.add_file_handler(out / "diagnostics", max_writes=args.steps + 1)
    else:
        snapshots = solver.evaluator.add_file_handler(out / "snapshots", iter=args.save_every)
        diagnostics = snapshots
    for field in ((u, b) if sparse else (u, b, p)):
        snapshots.add_task(field, name=field.name)
    if sparse:
        snapshots.add_task(-d3.div(d3.skew(u)), name="vorticity")
    elif args.model != "none":
        for name, expression in sgs.items():
            snapshots.add_task(expression, name=name)
    if not sparse:
        snapshots.add_task(d3.div(u), name="div_u")
    diagnostics.add_task(d3.Integrate(u @ u) / 8, name="mean_kinetic_energy")
    heat_flux = w*b + sgs["sgs_phi_z"] - kappa*dz(b)
    diagnostics.add_task(d3.Integrate(heat_flux) / (4*kappa), name="volume_Nu")
    # Each full state is independently restartable, including the final write.
    restart = solver.evaluator.add_file_handler(out / "checkpoint", max_writes=1)
    restart.add_tasks(solver.state, layout="g")
    if args.trace_state:
        check_state(solver, comm, 0, True)
    if args.trace_terms:
        terms = dict(momentum_advection=-(u @ d3.grad(u)), buoyancy_advection=-(u @ d3.grad(b)))
        if args.model != "none":
            measured = sgs
            if args.feedback != "both":
                measured = build_ngm(d3, coords, u, b, ex, ez, delta=args.delta,
                                     stress_model=args.model, scalar_model=args.model)
            terms.update(momentum_sgs=measured["sgs_force"], buoyancy_sgs=measured["sgs_scalar_force"])
        else:
            # Sample both closures on the same DNS trajectory after building the IVP.
            for model in ("ngm2", "ngm4"):
                passive = build_ngm(d3, coords, u, b, ex, ez, delta=args.delta,
                                    stress_model=model, scalar_model=model)
                terms[f"{model}_momentum_sgs"] = passive["sgs_force"]
                terms[f"{model}_buoyancy_sgs"] = passive["sgs_scalar_force"]
        points = dist.local_grids(xb, zb, scales=2)
        trace_terms(terms, comm, points, 0)
    if sparse:
        solver.evaluate_handlers_now(dt=args.dt, handlers=[snapshots, diagnostics])
    loop_start = MPI.Wtime()
    for step in range(1, args.steps + 1):
        if args.stage_test:
            # RK443 evaluates F on completed stages 1..3 via evaluate_group,
            # then returns the fourth stage.
            original_group = solver.evaluator.evaluate_group
            stage = 0
            capture_phase("stage0")

            def record_stage(number):
                if args.hzz_test and number in (3, 4):
                    from audit_hzz import compare_force
                    compare_force(solver, momentum_eq, number - 1, u, b, coords, ex, ez,
                                  args.delta, args.hzz_test, out, args.audit_retained)
                if args.all_stage_refinement or (args.stage1_refinement and number == 1):
                    from refine_stage1 import inspect_stage
                    inspect_stage(solver, args.dt, number, bottom_slip_eq, top_slip_eq,
                                  mode, out, legacy=bool(args.stage1_refinement))
                capture_phase(f"stage{number}")

            def observe_group(group, *group_args, **kw):
                nonlocal stage
                if group == "F":
                    stage += 1
                    if stage >= 4 or solver.sim_time != start + args.dt * d3.RK443.c[stage]:
                        raise RuntimeError("Unexpected RK443 intermediate stage order or time")
                    record_stage(stage)
                    if args.audit_stage1 and stage == 1:
                        from audit_stage1 import capture
                        capture(solver, u, ex, coords, top_slip_eq, momentum_eq, args.dt, out, args.model)
                return original_group(group, *group_args, **kw)

            solver.evaluator.evaluate_group = observe_group
            try:
                solver.step(args.dt)
            finally:
                solver.evaluator.evaluate_group = original_group
            if stage != 3 or solver.sim_time != start + args.dt:
                raise RuntimeError("Incomplete RK443 stage trace")
            record_stage(4)
        else:
            solver.step(args.dt)
        if args.padding_test:
            capture_phase("in_memory")
        if args.trace_state or step % (args.diagnostics_every or args.save_every) == 0 or step == args.steps:
            check_state(solver, comm, step, args.trace_state)
        if args.trace_terms:
            trace_terms(terms, comm, points, step)
        if sparse and step < args.steps:
            handlers = []
            if step % args.save_every == 0:
                handlers.extend((snapshots, restart))
            if step % args.diagnostics_every == 0:
                handlers.append(diagnostics)
            if handlers:
                solver.evaluate_handlers_now(dt=args.dt, handlers=handlers)

    if not solver.sim_time > start:
        raise RuntimeError("Solver time did not advance")
    final_handlers = [snapshots, diagnostics, restart] if sparse else [snapshots, restart]
    solver.evaluate_handlers_now(dt=args.dt, handlers=final_handlers)
    comm.Barrier()
    if args.padding_test:
        final_time, final_iteration = solver.sim_time, solver.iteration
        solver.load_state(out / "checkpoint/checkpoint_s1.h5", index=0)
        if solver.sim_time != final_time or solver.iteration != final_iteration:
            raise ValueError("Reloaded checkpoint time or iteration differs from the completed step")
        capture_phase("reloaded")
    if comm.rank == 0:
        result = dict(model=args.model, steps=args.steps, final_time=float(solver.sim_time),
                      integration_and_output_seconds=MPI.Wtime() - loop_start)
        marker = "EVOLVED" if args.padding_test or args.stage_test else "COMPLETE"
        (out / marker).write_text(json.dumps(result, indent=2))
        print(f"NGM pilot {marker} {out}", flush=True)


if __name__ == "__main__":
    main()

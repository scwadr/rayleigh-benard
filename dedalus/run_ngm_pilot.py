"""Advance a coarse Rayleigh-Benard IVP with a coupled NGM closure."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("none", "ngm2", "ngm4"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--nx", type=int, default=512)
    parser.add_argument("--nz", type=int, default=256)
    parser.add_argument("--delta", type=float, default=0.03712011342456736)
    parser.add_argument("--dt", type=float, default=1e-5)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, help="Prepared same-grid Dedalus state")
    parser.add_argument("--index", type=int, default=-1, help="Write index within checkpoint")
    args = parser.parse_args()
    if min(args.steps, args.save_every) < 1 or not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("steps, save-every and dt must be positive, and dt must be finite")
    if args.nx < 8 or args.nx % 2 or args.nz < 8:
        parser.error("nx must be even and both grid sizes must be at least 8")

    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    comm = dist.comm
    out = args.output.resolve()
    if comm.rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        for src in (Path(__file__), Path(__file__).with_name("ngm_closures.py")):
            shutil.copy2(src, out / src.name)
    comm.Barrier()
    xb = d3.RealFourier(coords["x"], size=args.nx, bounds=(0, 4), dealias=2)
    zb = d3.ChebyshevT(coords["z"], size=args.nz, bounds=(0, 1), dealias=2)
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
    sgs = build_ngm(d3, coords, u, b, ex, ez, delta=args.delta,
                    stress_model=args.model, scalar_model=args.model)
    force, scalar_force = sgs["sgs_force"], sgs["sgs_scalar_force"]
    dux = dz(ux)
    problem = d3.IVP([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2], namespace=locals())
    problem.add_equation("trace(grad_u) + tau_p = 0")
    problem.add_equation("dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift(tau_u2) = -u@grad(u) + force")
    problem.add_equation("dt(b) - kappa*div(grad_b) + lift(tau_b2) = -u@grad(b) + scalar_force")
    for wall in (0, 1):
        problem.add_equation(f"b(z={wall}) = {1-wall}")
        problem.add_equation(f"w(z={wall}) = 0")
        problem.add_equation(f"dux(z={wall}) = 0")
    problem.add_equation("integ(p) = 0")
    solver = problem.build_solver(d3.RK443)

    initial = {"kind": "analytic convection roll"}
    if args.checkpoint:
        path = args.checkpoint.resolve()
        with h5py.File(path, "r") as checkpoint:
            if checkpoint["tasks/b"].shape[1:] != (args.nx, args.nz):
                raise ValueError("Expected a prepared scale-one checkpoint on the pilot grid")
        write, _ = solver.load_state(path, index=args.index)
        initial = {"kind": "prepared checkpoint", "path": str(path),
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
                        domain=[4, 1], dealias=2, timestepper="RK443",
                        dedalus_version=dedalus.__version__, mpi_size=comm.size)
        (out / "settings.json").write_text(json.dumps(settings, indent=2))

    snapshots = solver.evaluator.add_file_handler(out / "snapshots", iter=args.save_every)
    for field in (u, b, p):
        snapshots.add_task(field, name=field.name)
    if args.model != "none":
        for name, expression in sgs.items():
            snapshots.add_task(expression, name=name)
    snapshots.add_task(d3.div(u), name="div_u")
    snapshots.add_task(d3.Integrate(u @ u) / 8, name="mean_kinetic_energy")
    heat_flux = w*b + sgs["sgs_phi_z"] - kappa*dz(b)
    snapshots.add_task(d3.Integrate(heat_flux) / (4*kappa), name="volume_Nu")
    # No automatic cadence. Write the restart explicitly at the final time.
    restart = solver.evaluator.add_file_handler(out / "checkpoint")
    restart.add_tasks(solver.state, layout="g")
    for step in range(1, args.steps + 1):
        solver.step(args.dt)
        if step % args.save_every == 0 or step == args.steps:
            # Visit every field on every rank, including after a local failure.
            finite = True
            for field in solver.state:
                finite &= bool(np.isfinite(field["g"]).all())
            if not comm.allreduce(finite, op=MPI.LAND):
                raise FloatingPointError(f"Nonfinite state at step {step}")
            if comm.rank == 0:
                print(f"step={step} sim_time={solver.sim_time:.12g}", flush=True)

    if not solver.sim_time > start:
        raise RuntimeError("Solver time did not advance")
    solver.evaluate_handlers_now(dt=args.dt, handlers=[snapshots, restart])
    solver.log_stats()
    comm.Barrier()
    if comm.rank == 0:
        result = dict(model=args.model, steps=args.steps, final_time=float(solver.sim_time))
        (out / "COMPLETE").write_text(json.dumps(result, indent=2))
        print(f"NGM pilot COMPLETE {out}", flush=True)


if __name__ == "__main__":
    main()

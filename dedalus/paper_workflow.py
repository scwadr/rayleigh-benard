"""Write synchronized paper-driver trajectories for the a posteriori comparison."""

import json

import dedalus.public as d3
import h5py
from mpi4py import MPI
import numpy as np


def run_comparison_trajectory(solver, args, write, u, b, p, w, flux_z, coords, kappa,
                              nx, nz, ra, pr, dealias):
    comm = solver.dist.comm
    out = args.output
    start = float(solver.sim_time)
    if min(args.steps, args.save_every, args.diagnostics_every) < 1 or not np.isfinite(args.dt) or args.dt <= 0:
        raise ValueError("Expected positive step counts, cadences and timestep")
    with h5py.File(args.checkpoint, "r") as source:
        if (source["tasks/b"].shape[1:] != (nx, nz)
                or any(f.name not in source["tasks"] for f in solver.state)):
            raise ValueError("Expected the complete same-grid paper restart")
    if comm.rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        initial = dict(kind="same-grid checkpoint", path=str(args.checkpoint.resolve()),
                       index=args.index, write_number=int(write))
        settings = dict(driver="paper-test/rayleigh_benard.py", model=args.model, nx=nx, nz=nz,
                        delta=args.delta, dt=args.dt, steps=args.steps, save_every=args.save_every,
                        diagnostics_every=args.diagnostics_every, initialization=initial,
                        start_time=start, Ra=ra, Pr=pr, domain=[4, 1], dealias=dealias,
                        timestepper="RK443", stress_model=args.model, scalar_model=args.model,
                        mpi_size=comm.size)
        (out / "settings.json").write_text(json.dumps(settings, indent=2))
    comm.Barrier()
    snapshots = solver.evaluator.add_file_handler(out / "snapshots", max_writes=args.steps + 1)
    snapshots.add_task(b, name="buoyancy")
    snapshots.add_task(-d3.div(d3.skew(u)), name="vorticity")
    snapshots.add_task(u, name="velocity")
    snapshots.add_task(p, name="pressure")
    diagnostics = solver.evaluator.add_file_handler(out / "diagnostics", max_writes=args.steps + 1)
    diagnostics.add_task(d3.Integrate(u @ u) / 8, name="mean_kinetic_energy")
    heat_flux = w*b + flux_z - kappa*d3.Differentiate(b, coords["z"])
    diagnostics.add_task(d3.Integrate(heat_flux) / (4*kappa), name="volume_Nu")
    restart = solver.evaluator.add_file_handler(out / "checkpoint", max_writes=1)
    restart.add_tasks(solver.state, layout="g")
    for step in range(args.steps + 1):
        if step:
            solver.step(args.dt)
        finite = all(np.isfinite(f.data).all() for f in solver.state)
        if not comm.allreduce(finite, op=MPI.LAND):
            raise FloatingPointError(f"Nonfinite paper state at step {step}, time {solver.sim_time}")
        final = step == args.steps
        handlers = []
        if final or step % args.save_every == 0:
            handlers.append(snapshots)
        if final or step % args.diagnostics_every == 0:
            handlers.append(diagnostics)
        if final:
            handlers.append(restart)
        if handlers:
            solver.evaluate_handlers_now(dt=args.dt, handlers=handlers)
    comm.Barrier()
    if comm.rank == 0:
        (out / "COMPLETE").write_text(json.dumps(dict(model=args.model, steps=args.steps,
                                                      final_time=float(solver.sim_time))))

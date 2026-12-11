"""Measure the stage-one residual and optionally apply one correction."""

import json

from mpi4py import MPI
import numpy as np


def inspect_stage1(solver, dt, slip_eq, mode, out):
    rk = solver.timestepper
    h = dt * rk.H[1, 1]
    markers = [f.copy() for f in solver.F]
    for i, field in enumerate(markers):
        field["c"].fill(int(i == slip_eq))
    maxima = np.zeros(4)
    rows = 0
    for sp in solver.subproblems:
        if not sp.M_min.shape[0]:
            continue
        rhs = rk.RHS.get_subdata(sp)
        marker = np.empty_like(rhs)
        sp.gather_outputs(markers, out=marker)
        wall = marker != 0
        rows += np.count_nonzero(wall)
        x = sp.gather_inputs(solver.state).copy()
        lhs = sp.LHS if solver.store_expanded_matrices else sp.M_min + h * sp.L_min
        wide = np.result_type(lhs.dtype, x.dtype, np.longdouble)
        matrix = lhs.astype(wide)
        residual = rhs - matrix @ x.astype(wide)
        before = residual
        if mode == "refined":
            correction = sp.LHS_solvers[1].solve(residual.astype(x.dtype))
            x += correction.reshape(x.shape)
            sp.scatter_inputs(x, solver.state)
            # RK443 has already stored L.X1 before requesting F(X1).
            rk.LX[1].get_subdata(sp)[:] = sp.L_min @ x
            residual = rhs - matrix @ x.astype(wide)
        values = [np.max(np.abs(v), initial=0) for v in
                  (before, residual, before[wall] / h, residual[wall] / h)]
        maxima = np.maximum(maxima, values).astype(float)
    comm = solver.dist.comm
    total = np.empty_like(maxima)
    comm.Allreduce(maxima, total, op=MPI.MAX)
    if not comm.allreduce(rows) or not np.isfinite(total).all():
        raise ValueError("Missing slip rows or nonfinite stage-one residual")
    if comm.rank == 0:
        report = dict(zip(("residual_before", "residual_after",
                           "slip_units_before", "slip_units_after"), total.tolist()))
        print(f"stage1 {mode} {report}", flush=True)
        (out / "refinement.json").write_text(json.dumps(report, indent=2))

"""Measure live RK443 system residuals and optionally apply one correction."""

import json

from mpi4py import MPI
import numpy as np


def inspect_stage(solver, dt, stage, bottom_eq, top_eq, mode, out, legacy=False):
    rk = solver.timestepper
    h = dt * rk.H[stage, stage]
    solver.evaluator.require_coeff_space(solver.state)
    markers = [f.copy() for f in solver.F]
    for i, field in enumerate(markers):
        field["c"].fill(int(i == top_eq) - int(i == bottom_eq))
    maxima = np.zeros(8)
    rows = np.zeros(2, dtype=int)
    for sp in solver.subproblems:
        if not sp.M_min.shape[0]:
            continue
        rhs = rk.RHS.get_subdata(sp)
        marker = np.empty_like(rhs)
        sp.gather_outputs(markers, out=marker)
        top = marker == 1
        bottom = marker == -1
        rows += [np.count_nonzero(top), np.count_nonzero(bottom)]
        x = sp.gather_inputs(solver.state).copy()
        lhs = sp.LHS if solver.store_expanded_matrices else sp.M_min + h * sp.L_min
        wide = np.result_type(lhs.dtype, x.dtype, np.longdouble)
        matrix = lhs.astype(wide)
        residual = rhs - matrix @ x.astype(wide)
        before = residual
        if mode == "refined":
            correction = sp.LHS_solvers[stage].solve(residual.astype(x.dtype))
            x += correction.reshape(x.shape)
            sp.scatter_inputs(x, solver.state)
            # The next F evaluation follows storage of L.X for intermediate stages.
            if stage < rk.stages:
                rk.LX[stage].get_subdata(sp)[:] = sp.L_min @ x
            residual = rhs - matrix @ x.astype(wide)
        values = [np.max(np.abs(v), initial=0) for v in
                  (before, residual, before[top] / h, residual[top] / h,
                   before[bottom] / h, residual[bottom] / h, rhs[top] / h, rhs[bottom] / h)]
        maxima = np.maximum(maxima, values).astype(float)
    comm = solver.dist.comm
    total = np.empty_like(maxima)
    comm.Allreduce(maxima, total, op=MPI.MAX)
    if not np.all(comm.allreduce(rows)) or not np.isfinite(total).all():
        raise ValueError(f"Missing slip rows or nonfinite residual at stage {stage}")
    if comm.rank == 0:
        keys = ("residual_before", "residual_after", "top_slip_units_before",
                "top_slip_units_after", "bottom_slip_units_before", "bottom_slip_units_after",
                "top_rhs_slip_units", "bottom_rhs_slip_units")
        if legacy:
            keys = ("residual_before", "residual_after", "slip_units_before", "slip_units_after")
        report = dict(zip(keys, total.tolist()))
        print(f"stage{stage} {mode} {report}", flush=True)
        path = out / ("refinement.json" if legacy else f"stage{stage}_refinement.json")
        path.write_text(json.dumps(report, indent=2))

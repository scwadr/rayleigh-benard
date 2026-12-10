"""Inspect the live RK443 stage-one system and compare paired explicit loads."""

import argparse
import json
from pathlib import Path

import dedalus.public as d3
from dedalus.core.operators import convert
from mpi4py import MPI
import numpy as np

from decompose_ngm_force import peak


def maxabs(a):
    value = float(np.max(np.abs(a), initial=0))
    return value if np.isfinite(value) else np.inf


def capture(solver, u, ex, coords, slip_eq, momentum_eq, dt, out, model):
    """Called after all stage-1 solves, before evaluation of F(X1)."""
    comm = solver.dist.comm
    rk = solver.timestepper
    h = float(dt * rk.H[1, 1])
    weight = float(dt * rk.A[1, 0])
    # Copy fields so neither transforms nor row identification touch solver state.
    du = d3.Differentiate(u.copy() @ ex, coords["z"])
    slip = du(z=1).evaluate()
    equation_fields = [field.copy() for field in solver.F]
    for field in equation_fields:
        field["c"].fill(0)
    # Gather both quantities through the actual equation-row permutation.
    # A constant marker in coefficient storage labels every retained BC row.
    slip_coeff = slip["c"].copy()
    if equation_fields[slip_eq]["c"].shape != slip_coeff.shape:
        raise ValueError("Upper-wall equation and differentiated slip layouts differ")
    local = np.zeros(6)
    count = 0
    for sp in solver.subproblems:
        if not sp.M_min.shape[0]:
            continue
        used = rk.F[0].get_subdata(sp)
        packed = np.empty_like(used)
        equation_fields[slip_eq]["c"].fill(1)
        sp.gather_outputs(equation_fields, out=packed)
        mask = packed != 0
        equation_fields[slip_eq]["c"] = slip_coeff
        sp.gather_outputs(equation_fields, out=packed)
        direct = packed[mask]
        count += direct.size
        state = sp.gather_inputs(solver.state)
        lhs = sp.LHS if solver.store_expanded_matrices else sp.M_min + h * sp.L_min
        lhs_bc = (lhs @ state)[mask]
        rhs_bc = rk.RHS.get_subdata(sp)[mask]
        residual = lhs_bc - rhs_bc
        # solver.F still holds F(X0). Confirm it agrees with the actual RK buffer
        # in every retained equation before using its momentum field below.
        sp.gather_outputs(solver.F, out=packed)
        local = np.maximum(local, [maxabs(residual), maxabs(residual / h),
                                   maxabs(rhs_bc / h), maxabs(direct),
                                   maxabs(lhs_bc / h - direct), maxabs(used-packed)])
    result = np.empty_like(local)
    comm.Allreduce(local, result, op=MPI.MAX)
    if not comm.allreduce(count, op=MPI.SUM) or not np.isfinite(result).all() or result[-1] != 0:
        raise RuntimeError(f"Failed to identify finite BC rows or verify stage-zero forcing: {result}")
    slip.change_scales(2)
    direct_grid = comm.allreduce(maxabs(slip["g"]), op=MPI.MAX)
    momentum = solver.F[momentum_eq].copy()
    momentum.change_scales(1.5)
    total_load = momentum["g"]
    force_max = comm.allreduce(maxabs(total_load), op=MPI.MAX)
    if not np.isfinite([force_max, direct_grid]).all():
        raise ValueError("Nonfinite stage-one momentum load or slip")
    np.save(out / f"momentum_F0_rank{comm.rank}.npy", total_load, allow_pickle=False)
    # The momentum RHS contains exactly advection + SGS; buoyancy is implicit.
    # Recover the SGS part by removing advection on this run's own stage-0 state.
    u0 = u.copy()
    u0["c"] = np.load(out / f"stage0_rank{comm.rank}.npy", mmap_mode="r")
    adv = convert(-(u0 @ d3.grad(u0)), momentum.domain.bases).evaluate()
    adv.change_scales(1.5)
    sgs = total_load - adv["g"]
    x, z = solver.dist.local_grids(*momentum.domain.bases, scales=1.5)
    sgs_peaks = {}
    for i, name in enumerate(("x", "z")):
        row, _ = peak(sgs[i:i+1], comm, x, z)
        row["component"] = name
        sgs_peaks[name] = row
    sgs_max = [row["max_abs"] for row in sgs_peaks.values()]
    if comm.rank == 0:
        keys = ("matrix_residual", "matrix_residual_slip_units", "rhs_slip_units",
                "direct_slip_coeff", "matrix_lhs_minus_direct_slip", "F0_packing_error")
        report = dict(zip(keys, map(float, result)))
        report.update(stage1_time=float(solver.sim_time), direct_slip_grid=direct_grid,
                      momentum_F0_max=force_max, dt_H11=h, dt_A10=weight)
        print(f"stage1 model={model} " + " ".join(f"{k}={v:.9g}" for k,v in report.items()), flush=True)
        report.update(momentum_F0_minus_advection_max_xz=sgs_max, sgs_peaks=sgs_peaks,
                      stage1_weighted_sgs_max_xz=[abs(weight)*v for v in sgs_max])
        (out / "stage1_rows.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def compare(workflow):
    root = workflow / "diagnose-stage1/standard"
    dns, ngm = root / "none", root / "ngm4"
    settings = [json.loads((p / "settings.json").read_text()) for p in (dns, ngm)]
    for key in ("initialization", "start_time", "dt", "nx", "nz", "dealias", "mpi_size", "delta"):
        if settings[0][key] != settings[1][key]:
            raise ValueError(f"Incompatible captures: {key}")
    report = [json.loads((p / "stage1_rows.json").read_text()) for p in (dns, ngm)]
    if report[0]["stage1_time"] != report[1]["stage1_time"]:
        raise ValueError("Stage times differ")
    initial_error = 0.
    sgs = np.zeros(2)
    for rank in range(settings[0]["mpi_size"]):
        def pair(pattern):
            return [np.load(p / pattern.format(rank), mmap_mode="r") for p in (dns, ngm)]
        u0, u1 = pair("stage0_rank{}.npy")
        initial_error = max(initial_error, maxabs(u1-u0))
        f0, f1 = pair("momentum_F0_rank{}.npy")
        sgs = np.maximum(sgs, [maxabs(f1[i]-f0[i]) for i in range(2)])
    if not np.isfinite([initial_error, *sgs]).all():
        raise ValueError("Nonfinite captured data")
    summary = dict(initial_velocity_max_coeff_difference=initial_error,
                   momentum_F0_difference_max_xz=sgs.tolist(),
                   stage1_weighted_difference_max_xz=(abs(report[1]["dt_A10"])*sgs).tolist(),
                   dns=report[0], ngm4=report[1])
    with (workflow / "stage1_comparison.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=Path)
    compare(parser.parse_args().workflow)

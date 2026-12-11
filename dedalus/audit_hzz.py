"""Compare the stored RK momentum load with same-stage SGS reconstructions."""

import json

import dedalus.public as d3
from dedalus.core.operators import convert
import numpy as np

from decompose_ngm_force import fourth_order_terms, peak, values
from ngm_closures import build_ngm, hzz_dx_force


def compare_force(solver, momentum_eq, stage, u, b, coords, ex, ez, delta, branch, out,
                  audit_retained=False):
    comm = solver.dist.comm
    # The most recent F evaluation is still in solver.F. Verify it is the
    # specific load retained by RK before interpreting its momentum field.
    for sp in solver.subproblems:
        if sp.M_min.shape[0]:
            stored = solver.timestepper.F[stage].get_subdata(sp)
            packed = np.empty_like(stored)
            sp.gather_outputs(solver.F, out=packed)
            if not np.array_equal(stored, packed):
                raise RuntimeError(f"Stage {stage} packed explicit load differs from RK storage")
    velocity = u.copy()
    velocity["c"] = np.load(out / f"stage{stage}_rank{comm.rank}.npy", mmap_mode="r")
    momentum = solver.F[momentum_eq].copy()
    bases = momentum.domain.bases
    momentum.change_scales(2)
    live = momentum["g"] - values(convert(-(velocity @ d3.grad(velocity)), bases))
    full = build_ngm(d3, coords, velocity, b.copy(), ex, ez, delta=delta,
                     stress_model="ngm4", scalar_model="none")["sgs_force"]
    applied = full
    if branch == "omit_hzz_dx":
        applied = full - hzz_dx_force(d3, coords, velocity, ex, ez, delta)
    x, z = solver.dist.local_grids(*bases, scales=2)
    expected = values(convert(applied, bases))
    report = {}
    report["live"], (owner, index) = peak(live, comm, x, z)
    for key, data in (("expected", expected), ("difference", live - expected)):
        report[key], _ = peak(data, comm, x, z)
    if audit_retained:
        def projected(expr):
            return values(convert(expr, bases))

        def sample(data):
            return comm.bcast(float(data[index]) if comm.rank == owner else None, root=owner)

        ngm2 = build_ngm(d3, coords, velocity, b.copy(), ex, ez, delta=delta,
                         stress_model="ngm2", scalar_model="none")
        summed = projected(ngm2["sgs_force"])
        terms = {"NGM2": sample(summed)}
        for axis in ("x", "z"):
            for name, term in fourth_order_terms(coords, velocity @ ex, velocity @ ez, delta,
                                                 axis, omit_hzz_dx=True, evaluate=projected):
                terms[name] = sample(term)
                summed += term
        errors = {"live_vs_expected": report["difference"]["max_abs"]}
        for name, reference in (("sum_vs_expected", expected), ("sum_vs_live", live)):
            residual, _ = peak(summed - reference, comm, x, z)
            errors[name] = residual["max_abs"]
        tol = 1e-9 + 1e-8 * report["expected"]["max_abs"]
        report["retained"] = dict(terms_at_live_peak=terms, errors=errors, tolerance=tol,
                                  passed=all(v <= tol for v in errors.values()))
    # The earlier offline decomposition evaluated the full force in its native basis.
    x, z = solver.dist.local_grids(*full.domain.bases, scales=2)
    report["full_native"], _ = peak(values(full), comm, x, z)
    if comm.rank == 0:
        with (out / f"stage{stage}_live_force.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(f"live_force branch={branch} stage={stage} "
              f"live={report['live']['signed_peak']:+.8e} "
              f"expected={report['expected']['signed_peak']:+.8e} "
              f"max_abs_difference={report['difference']['max_abs']:.8e} "
              f"full_native={report['full_native']['signed_peak']:+.8e}", flush=True)
        if audit_retained:
            for name, value in errors.items():
                print(f"stage={stage} check={name} error={value:.8e} tolerance={tol:.8e} "
                      f"passed={value <= tol}", flush=True)
            for name, value in sorted(terms.items(), key=lambda item: -abs(item[1])):
                print(f"stage={stage} term={name} at_live_peak={value:+.8e}", flush=True)
    if audit_retained and not report["retained"]["passed"]:
        raise RuntimeError(f"Stage {stage} in-process retained-force audit failed")

"""Resolve retained SGS terms at the archived live applied-force peak."""

import json
from pathlib import Path
import sys

import dedalus.public as d3
import numpy as np

from decompose_ngm_force import fourth_order_terms, peak, values
from ngm_closures import build_ngm, hzz_dx_force


def main(workflow, output):
    path = workflow / "diagnose-hzz-refinement/omit_hzz_dx/ngm4"
    settings = json.loads((path / "settings.json").read_text())
    if (not (path / "COMPLETE").is_file() or settings["hzz_test"] != "omit_hzz_dx"
            or settings["all_stage_refinement"] != "refined"):
        raise ValueError(f"Expected the completed omission trajectory in {path}")
    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    comm = dist.comm
    if comm.size != settings["mpi_size"]:
        raise ValueError("Use the rank count of the saved coefficient shards")
    padding = settings["dealias"]
    xb = d3.RealFourier(coords["x"], size=settings["nx"], bounds=(0, 4), dealias=padding)
    zb = d3.ChebyshevT(coords["z"], size=settings["nz"], bounds=(0, 1), dealias=padding)
    x, z = dist.local_grids(xb, zb, scales=2)
    ex, ez = coords.unit_vector_fields(dist)
    delta = settings["delta"]
    for stage in (2, 3):
        u = dist.VectorField(coords, bases=(xb, zb))
        b = dist.Field(bases=(xb, zb))
        coeff = np.load(path / f"stage{stage}_rank{comm.rank}.npy", mmap_mode="r")
        if coeff.shape != u["c"].shape:
            raise ValueError("Saved velocity coefficient layout differs")
        u["c"] = coeff
        audit = json.loads((path / f"stage{stage}_live_force.json").read_text())
        live = audit["live"]
        ix = np.flatnonzero(np.isclose(x.ravel(), live["x"], rtol=0, atol=1e-13))
        iz = np.flatnonzero(np.isclose(z.ravel(), live["z"], rtol=0, atol=1e-13))
        owns = ix.size == iz.size == 1
        if comm.allreduce(int(owns)) != 1:
            raise ValueError("Could not uniquely locate the archived live peak")
        component = ("x", "z").index(live["component"])

        def sample(field):
            return comm.allreduce(float(field[component, ix[0], iz[0]]) if owns else 0.)

        def force(model):
            return build_ngm(d3, coords, u, b, ex, ez, delta=delta,
                             stress_model=model, scalar_model="none")["sgs_force"]

        applied = values(force("ngm4") - hzz_dx_force(d3, coords, u, ex, ez, delta))
        applied_peak, _ = peak(applied, comm, x, z)
        summed = values(force("ngm2"))
        terms = {"NGM2": sample(summed)}
        for axis in ("x", "z"):
            for name, term in fourth_order_terms(coords, u @ ex, u @ ez, delta, axis,
                                                 omit_hzz_dx=True):
                terms[name] = sample(term)
                summed += term
        error, _ = peak(summed - applied, comm, x, z)
        at_live = sample(applied)
        tol = 1e-9 + 1e-8 * applied_peak["max_abs"]
        audit_tol = tol + audit["difference"]["max_abs"]
        passed = (error["max_abs"] <= tol and abs(at_live - live["signed_peak"]) <= audit_tol
                  and abs(applied_peak["max_abs"] - live["max_abs"]) <= audit_tol)
        report = dict(stage=stage, trajectory=str(path), live_peak=live, applied_peak=applied_peak,
                      applied_at_live_peak=at_live, terms_at_live_peak=terms,
                      max_abs_reconstruction_error=error["max_abs"], tolerance=tol,
                      live_peak_tolerance=audit_tol, passed=passed)
        if comm.rank == 0:
            with (output / f"stage{stage}.json").open("x") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
            print(f"stage={stage} passed={passed} live={live['signed_peak']:+.8e} "
                  f"component={live['component']} x={live['x']:.10g} z={live['z']:.12g} "
                  f"sum={sum(terms.values()):+.8e} error={error['max_abs']:.3e}", flush=True)
            for name in sorted(terms, key=lambda key: abs(terms[key]), reverse=True):
                print(f"stage={stage} term={name} at_live_peak={terms[name]:+.8e}", flush=True)
        if not passed:
            raise RuntimeError(f"Stage {stage} reconstruction or archived peak comparison failed")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

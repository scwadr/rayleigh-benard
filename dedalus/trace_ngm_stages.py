"""Measure wall curvature and the Chebyshev tail on captured RK443 velocities."""

import argparse
import json
from pathlib import Path

import dedalus.public as d3
from mpi4py import MPI
import numpy as np

from decompose_ngm_force import peak, values


def maximum(data, comm):
    local = float(np.max(np.abs(data), initial=0))
    if not comm.allreduce(bool(np.isfinite(local)), op=MPI.LAND):
        raise ValueError("Nonfinite stage diagnostic")
    return comm.allreduce(local, op=MPI.MAX)


def tail(field, nz, comm):
    # For RealFourier x, global values are maxima over real Fourier coefficients.
    field.change_scales(1)
    coeff = field["c"]
    zs = field.dist.coeff_layout.slices(domain=field.domain, scales=1)[-1]
    modes = np.arange(nz)[zs]
    return {str(k): maximum(coeff[..., modes == k], comm) for k in range(nz - 8, nz)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    path = parser.parse_args().run
    s = json.loads((path / "settings.json").read_text())
    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    comm = dist.comm
    if comm.size != s["mpi_size"]:
        raise ValueError("Use the same number of ranks as the stage capture")
    xb = d3.RealFourier(coords["x"], size=s["nx"], bounds=(0, 4), dealias=2)
    zb = d3.ChebyshevT(coords["z"], size=s["nz"], bounds=(0, 1), dealias=2)
    u = dist.VectorField(coords, bases=(xb, zb))
    x, z = dist.local_grids(xb, zb, scales=2)
    ex, _ = coords.unit_vector_fields(dist)
    dz = lambda f: d3.Differentiate(f, coords["z"])
    records = []
    for stage in range(5):
        coeff = np.load(path / f"stage{stage}_rank{comm.rank}.npy", mmap_mode="r")
        if coeff.shape != u["c"].shape:
            raise ValueError("Stage velocity coefficient layout mismatch")
        u["c"] = coeff
        ux = u @ ex
        slip = dz(ux)
        curvature = dz(slip)
        extreme, _ = peak(values(curvature)[None, ...], comm, x, z)
        t = json.loads((path / f"stage{stage}_time.json").read_text())
        row = dict(stage=stage, time=t, curvature_peak=extreme,
                   top_slip=maximum(values(slip(z=1)), comm),
                   ux_high_modes=tail(ux.evaluate(), s["nz"], comm), fixed_x={})
        wall_summary = ""
        if s.get("all_stage_refinement"):
            for key, expr in (("bottom_slip", slip(z=0)), ("bottom_curvature", curvature(z=0)),
                              ("top_curvature", curvature(z=1))):
                row[key] = maximum(values(expr), comm)
                wall_summary += f" {key}={row[key]:.8e}"
        # These physical positions are the historical fully coupled and
        # momentum-only upper-wall force peak positions.
        for px in (0.17529296875, 0.20703125):
            row["fixed_x"][str(px)] = dict(
                curvature_max_abs=maximum(values(curvature(x=px)), comm),
                top_curvature_abs=maximum(values(curvature(x=px, z=1)), comm),
                top_slip_abs=maximum(values(slip(x=px, z=1)), comm),
                ux_high_modes=tail(ux(x=px).evaluate(), s["nz"], comm))
        if comm.rank == 0:
            print(f"model={s['model']} stage={stage} time={t:.12g} "
                  f"curvature={extreme['signed_peak']:+.8e} x={extreme['x']:.9g} z={extreme['z']:.12g} "
                  f"top_slip={row['top_slip']:.8e} tail_max={max(row['ux_high_modes'].values()):.8e}"
                  f"{wall_summary}", flush=True)
        records.append(row)
    if comm.rank == 0:
        with (path / "stages.json").open("x") as stream:
            json.dump(records, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

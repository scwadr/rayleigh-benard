"""Measure signed momentum-force contributions on two saved one-step states."""

import argparse
import json
from pathlib import Path

import dedalus.public as d3
import h5py
from mpi4py import MPI
import numpy as np

from ngm_closures import build_ngm


def values(expression):
    field = expression.evaluate()
    field.change_scales(2)
    return field["g"].copy()


def peak(data, comm, x, z):
    if not comm.allreduce(bool(np.isfinite(data).all()), op=MPI.LAND):
        raise ValueError("Nonfinite reconstructed force")
    local = (-1., comm.rank, None, None, None, None)
    if data.size:
        idx = tuple(map(int, np.unravel_index(np.abs(data).argmax(), data.shape)))
        component, ix, iz = idx
        val = float(data[idx])
        local = (abs(val), comm.rank, idx, val, float(x.ravel()[ix]), float(z.ravel()[iz]))
    _, owner, idx, val, px, pz = max(comm.allgather(local), key=lambda p: p[0])
    return dict(component=("x", "z")[idx[0]], signed_peak=val, max_abs=abs(val),
                x=px, z=pz), (owner, idx)


def analyze(path, settings, branch, coords, dist, xb, zb):
    comm = dist.comm
    u = dist.VectorField(coords, name="u", bases=(xb, zb))
    b = dist.Field(name="b", bases=(xb, zb))
    filename = path / "checkpoint/checkpoint_s1.h5"
    done = json.loads((path / "COMPLETE").read_text())
    with h5py.File(filename, "r") as checkpoint:
        time = float(checkpoint["scales/sim_time"][-1])
        expected = settings["start_time"] + settings["dt"]
        if (done["steps"] != 1 or done["final_time"] != time
                or not np.isclose(expected, time, rtol=0, atol=1e-12)):
            raise ValueError(f"Expected a completed step-1 checkpoint in {path}")
        velocity = checkpoint["tasks/u"]
        if velocity.shape != (1, 2, settings["nx"], settings["nz"]):
            raise ValueError(f"Unexpected checkpoint velocity shape {velocity.shape}")
        slices = dist.grid_layout.slices(domain=u.domain, scales=1)
        u["g"] = velocity[(0, slice(None), *slices)]
    result = measure_velocity(u, b, coords, dist, xb, zb, settings["delta"], branch)
    return dict(checkpoint=str(filename), sim_time=time, **result)


def fourth_order_terms(coords, ux, w, delta, axis, *, omit_hzz_dx=False, evaluate=values):
    for axes, multiplicity in (("xx", 1), ("xz", 2), ("zz", 1)):
        if omit_hzz_dx and (axes, axis) == ("zz", "x"):
            continue
        hx, hz = (d3.Differentiate(d3.Differentiate(v, coords[axes[1]]), coords[axes[0]])
                  for v in (ux, w))
        contracted = hx if axis == "x" else hz
        coefficient = delta**4 * multiplicity / 288
        term = np.stack([-evaluate(d3.Differentiate(coefficient * (h * contracted), coords[axis]))
                         for h in (hx, hz)])
        yield f"H{axes}_d{axis}", term


def measure_velocity(u, b, coords, dist, xb, zb, delta, branch):
    comm = dist.comm
    ex, ez = coords.unit_vector_fields(dist)
    x, z = dist.local_grids(xb, zb, scales=2)
    operators = {model: build_ngm(d3, coords, u, b, ex, ez, delta=delta,
                                  stress_model=model, scalar_model="none")
                 for model in ("ngm2", "ngm4")}
    total = values(operators["ngm4"]["sgs_force"])
    second = values(operators["ngm2"]["sgs_force"])
    total_peak, (owner, idx) = peak(total, comm, x, z)
    rows = {}

    def record(name, data):
        row, _ = peak(data, comm, x, z)
        row["at_ngm4_peak"] = comm.bcast(float(data[idx]) if comm.rank == owner else None, root=owner)
        rows[name] = row
        if comm.rank == 0:
            print(f"{branch:9s} {name:20s} peak={row['signed_peak']:+.8e} "
                  f"component={row['component']} x={row['x']:.12g} z={row['z']:.12g} "
                  f"at_ngm4_peak={row['at_ngm4_peak']:+.8e}", flush=True)

    record("NGM4", total)
    record("NGM2", second)
    record("NGM4_minus_NGM2", total-second)
    sum_second = np.zeros_like(total)
    sum_increment = np.zeros_like(total)
    ux, w = u @ ex, u @ ez
    dz_ux = d3.Differentiate(ux, coords["z"])
    walls = {}
    for wall in (0, 1):
        for name, field in (("w", w), ("dz_ux", dz_ux)):
            # Interpolate to the physical wall; the Gauss grid excludes endpoints.
            wall_values = values(field(z=wall))
            if not comm.allreduce(bool(np.isfinite(wall_values).all()), op=MPI.LAND):
                raise ValueError(f"Nonfinite {name} on wall {wall}")
            magnitude = comm.allreduce(float(np.max(np.abs(wall_values), initial=0)), op=MPI.MAX)
            walls[f"{name}_wall_{wall}"] = magnitude
            if comm.rank == 0:
                print(f"{branch} wall z={wall} max_abs_{name}={magnitude:.8e}", flush=True)

    checks = {}

    def check(name, residual, scale):
        local_error = float(np.max(np.abs(residual), initial=0))
        error = comm.allreduce(local_error if np.isfinite(local_error) else np.inf, op=MPI.MAX)
        tolerance = 1e-9 + 1e-8*scale
        checks[name] = dict(max_abs_error=error, tolerance=tolerance, passed=error <= tolerance)
        if comm.rank == 0:
            print(f"{branch} reconstruction {name} max_abs_error={error:.8e} tolerance={tolerance:.8e}", flush=True)

    for axis, stresses in (("x", ("sgs_tau_xx", "sgs_tau_xz")),
                           ("z", ("sgs_tau_xz", "sgs_tau_zz"))):
        # Components are ordered (horizontal force, vertical force).
        directional = {}
        for model, ops in operators.items():
            directional[model] = np.stack([
                -values(d3.Differentiate(ops[name], coords[axis])) for name in stresses
            ])
        part = directional["ngm2"]
        increment = directional["ngm4"] - part
        record("NGM2_d" + axis, part)
        record("fourth_increment_d" + axis, increment)
        sum_second += part
        sum_increment += increment
        reconstructed = np.zeros_like(total)
        for name, term in fourth_order_terms(coords, ux, w, delta, axis):
            record(name, term)
            reconstructed += term
        name = "fourth_increment_d" + axis
        check(name, reconstructed-increment, rows[name]["max_abs"])

    check("NGM2", sum_second-second, rows["NGM2"]["max_abs"])
    check("NGM4", sum_second+sum_increment-total, total_peak["max_abs"])
    directional_names = ("NGM2_dx", "NGM2_dz", "fourth_increment_dx", "fourth_increment_dz")
    largest = max(directional_names, key=lambda key: abs(rows[key]["at_ngm4_peak"]))
    if comm.rank == 0:
        print(f"{branch}: largest contribution at reconstructed NGM4 peak = {largest} "
              f"({rows[largest]['at_ngm4_peak']:+.8e} of {total_peak['signed_peak']:+.8e})",
              flush=True)
    return dict(peaks=rows, reconstruction=checks,
                largest_term_at_ngm4_peak=largest, wall_residuals=walls)


def measure_padding_phase(path, label, output):
    settings = json.loads((path / "settings.json").read_text())
    time = json.loads((path / f"{label}_time.json").read_text())
    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    comm = dist.comm
    if comm.size != settings["mpi_size"]:
        raise ValueError("Use the MPI rank count that wrote the coefficient shards")
    xb = d3.RealFourier(coords["x"], size=settings["nx"], bounds=(0, 4), dealias=2)
    zb = d3.ChebyshevT(coords["z"], size=settings["nz"], bounds=(0, 1), dealias=2)
    u = dist.VectorField(coords, bases=(xb, zb))
    b = dist.Field(bases=(xb, zb))
    coeff = np.load(path / f"{label}_rank{comm.rank}.npy", allow_pickle=False, mmap_mode="r")
    if coeff.shape != u["c"].shape:
        raise ValueError("Coefficient layout differs from captured velocity")
    u["c"] = coeff
    del coeff
    result = measure_velocity(u, b, coords, dist, xb, zb, settings["delta"], label)
    if comm.rank == 0:
        padding = settings["dealias"]
        result.update(phase=label, sim_time=time, evolution_padding=padding, diagnostic_padding=2)
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        walls, peaks = result["wall_residuals"], result["peaks"]
        print(f"padding={padding} phase={label} time={time:.12g} "
              f"dz_ux_bottom={walls['dz_ux_wall_0']:.8e} dz_ux_top={walls['dz_ux_wall_1']:.8e} "
              f"force={peaks['NGM4']['signed_peak']:+.8e} "
              f"Hzz_dx={peaks['Hzz_dx']['at_ngm4_peak']:+.8e} "
              f"Hzz_dz={peaks['Hzz_dz']['at_ngm4_peak']:+.8e}", flush=True)
    if not all(check["passed"] for check in result["reconstruction"].values()):
        raise RuntimeError(f"Force reconstruction failed during {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--padding-phase", choices=("initial", "in_memory", "reloaded"))
    args = parser.parse_args()
    if args.padding_phase:
        measure_padding_phase(args.workflow, args.padding_phase, args.output)
        return
    branches = ("momentum", "buoyancy")
    paths = {branch: args.workflow / "diagnose-feedback" / branch / "ngm4" for branch in branches}
    settings = {branch: json.loads((path / "settings.json").read_text()) for branch, path in paths.items()}
    common = settings["momentum"]
    for branch, s in settings.items():
        for key in ("nx", "nz", "domain", "delta", "dt", "dealias", "initialization", "start_time", "steps"):
            if s[key] != common[key]:
                raise ValueError(f"Feedback runs disagree on {key}")
        active = ("ngm4", "none") if branch == "momentum" else ("none", "ngm4")
        if (s["model"] != "ngm4" or (s["stress_model"], s["scalar_model"]) != active
                or s["steps"] != 1 or s["dealias"] != 2 or s["domain"] != [4, 1]):
            raise ValueError(f"Unexpected settings in {paths[branch]}")
    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    xb = d3.RealFourier(coords["x"], size=common["nx"], bounds=(0, 4), dealias=2)
    zb = d3.ChebyshevT(coords["z"], size=common["nz"], bounds=(0, 1), dealias=2)
    report = {branch: analyze(paths[branch], settings[branch], branch, coords, dist, xb, zb)
              for branch in branches}
    if dist.comm.rank == 0:
        with args.output.open("x") as stream:
            json.dump(dict(delta=common["delta"], results=report), stream, indent=2, allow_nan=False)
    if not all(check["passed"] for result in report.values() for check in result["reconstruction"].values()):
        raise RuntimeError(f"Force reconstruction exceeded tolerance. Inspect {args.output}")
    if dist.comm.rank == 0:
        print(f"Force decomposition complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()

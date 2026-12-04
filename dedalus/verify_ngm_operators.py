"""PACE-only analytic operator check; does not evolve a DNS/LES or import PySPIDER.

Run with the dedalus3 environment: see slurm/verify_ngm_operators.sbatch.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4

from ngm_closures import build_ngm


def analytic_fields(x, z, amplitude, delta, stress_order, scalar_order):
    """Closed-form derivatives of psi=sin(k*x)*(z-2z^3+z^4), b=1-z+eps*cos(k*x)*z*(1-z).

    u=(psi_z,-psi_x) is solenoidal, impermeable and stress-free at z=0,1.
    Derivatives through third order supply independent analytic forcing values.
    """
    import numpy as np
    k, eps = 2*np.pi/4, .2
    f = (z-2*z**3+z**4, 1-6*z**2+4*z**3, -12*z+12*z**2, -12+24*z, 24+0*z)
    g = (z-z*z, 1-2*z, -2+0*z, 0*z)

    def derivative(name, a, c):
        # d_x^a sin(kx) = k^a sin(kx+a*pi/2), likewise cos.
        if name == "u":
            return amplitude*k**a*np.sin(k*x+a*np.pi/2)*f[c+1]
        if name == "w":
            return -amplitude*k**(a+1)*np.cos(k*x+a*np.pi/2)*f[c]
        background = ((1-z) if c == 0 else (-1+0*z) if c == 1 else 0*z) if a == 0 else 0*z
        return background + eps*k**a*np.cos(k*x+a*np.pi/2)*g[c]

    def covariance(a, b, order, direction=None):
        answer = np.zeros(np.broadcast_shapes(x.shape, z.shape))
        if order == 0:
            return answer
        terms = [(1, 0, delta**2/12), (0, 1, delta**2/12)]
        if order == 4:
            terms += [(2, 0, delta**4/288), (1, 1, delta**4/144), (0, 2, delta**4/288)]
        for nx, nz, coefficient in terms:
            da, db = derivative(a, nx, nz), derivative(b, nx, nz)
            if direction is None:
                answer += coefficient*da*db
            else:
                ax, az = direction
                answer += coefficient*(derivative(a, nx+ax, nz+az)*db + da*derivative(b, nx+ax, nz+az))
        return answer

    xx, xz, zz = [covariance(a, b, stress_order) for a, b in (("u", "u"), ("u", "w"), ("w", "w"))]
    phix, phiz = [covariance(a, "b", scalar_order) for a in ("u", "w")]
    fx = -covariance("u", "u", stress_order, (1, 0)) - covariance("u", "w", stress_order, (0, 1))
    fz = -covariance("u", "w", stress_order, (1, 0)) - covariance("w", "w", stress_order, (0, 1))
    fb = -covariance("u", "b", scalar_order, (1, 0)) - covariance("w", "b", scalar_order, (0, 1))
    pi = -(xx*derivative("u", 1, 0) + xz*(derivative("u", 0, 1)+derivative("w", 1, 0)) + zz*derivative("w", 0, 1))
    pi_b = -(phix*derivative("b", 1, 0) + phiz*derivative("b", 0, 1))
    initial = dict(u=np.stack([derivative("u", 0, 0), derivative("w", 0, 0)]), b=derivative("b", 0, 0))
    expected = dict(sgs_tau_xx=xx, sgs_tau_xz=xz, sgs_tau_zz=zz, sgs_phi_x=phix, sgs_phi_z=phiz,
                    sgs_force=np.stack([fx, fz]), sgs_scalar_force=fb, sgs_Pi_u=pi, sgs_Pi_b=pi_b)
    return initial, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import dedalus
    import dedalus.public as d3
    from mpi4py import MPI

    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    comm = dist.comm
    output = None
    if comm.rank == 0:
        output = str(args.output_root.resolve() / ("ngm_operator_check_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]))
    output = Path(comm.bcast(output, root=0))
    if comm.rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    comm.Barrier()
    xb = d3.RealFourier(coords["x"], size=32, bounds=(0, 4), dealias=2)
    zb = d3.ChebyshevT(coords["z"], size=32, bounds=(0, 1), dealias=2)
    u = dist.VectorField(coords, name="u", bases=(xb, zb))
    b = dist.Field(name="b", bases=(xb, zb))
    ex, ez = coords.unit_vector_fields(dist)
    x, z = dist.local_grids(xb, zb, scales=2)
    rows = []
    # Exercise independent choices, including the mixed ablations and no SGS.
    models = {"none": 0, "ngm2": 2, "ngm4": 4}
    for stress_model, scalar_model in (("none", "none"), ("ngm2", "ngm2"), ("ngm4", "ngm4"),
                                        ("ngm2", "none"), ("none", "ngm4")):
        operators = build_ngm(d3, coords, u, b, ex, ez, delta=.1,
                              stress_model=stress_model, scalar_model=scalar_model)
        for amplitude in (1., 1.3):
            # Same expression objects must track changed field data.
            initial, expected = analytic_fields(x, z, amplitude, .1, models[stress_model], models[scalar_model])
            u.change_scales(2)
            b.change_scales(2)
            u["g"], b["g"] = initial["u"], initial["b"]
            for name, operator in operators.items():
                if hasattr(operator, "evaluate"):
                    value = operator.evaluate()
                    value.change_scales(2)
                    actual = np.array(value["g"])
                else:
                    actual = np.full_like(expected[name], operator)
                reference = expected[name]
                error = comm.allreduce(float(np.max(np.abs(actual-reference), initial=0)), op=MPI.MAX)
                norm = comm.allreduce(float(np.max(np.abs(reference), initial=0)), op=MPI.MAX)
                passed = bool(np.isfinite(error) and error <= 1e-10 + 1e-8*norm)
                rows.append(dict(stress=stress_model, scalar=scalar_model, amplitude=amplitude,
                                 quantity=name, max_abs_error=error if np.isfinite(error) else None,
                                 reference_max_abs=norm if np.isfinite(norm) else None, passed=passed))
                # For any 2D incompressible state, NGM2's momentum transfer vanishes.
                if name == "sgs_Pi_u" and stress_model == "ngm2" and norm > 1e-12:
                    raise ValueError("Analytic NGM2 Pi identity failed")
    passed = all(row["passed"] for row in rows)
    if comm.rank == 0:
        sources = {}
        for name in ("ngm_closures.py", "verify_ngm_operators.py"):
            src = Path(__file__).with_name(name)
            shutil.copyfile(src, output / name)
            sources[name] = hashlib.sha256(src.read_bytes()).hexdigest()
        report = dict(passed=passed, dedalus_version=dedalus.__version__, mpi_size=comm.size,
                      grid=[32, 32], dealias=2, delta=.1, sources=sources, checks=rows,
                      scope="Analytic field operators and live-field updates only; no IVP, timestep, wall-filter or LES validation")
        (output / "checks.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (output / ("COMPLETE" if passed else "FAILED")).write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
        print("NGM operator checks:", output, "PASS" if passed else "FAIL", flush=True)
    if not passed:
        raise RuntimeError("NGM operator checks failed; inspect checks.json")


if __name__ == "__main__":
    main()

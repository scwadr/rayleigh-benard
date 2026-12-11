"""Experimental Dedalus-v3 NGM2/NGM4 expressions for Cartesian (x,z) flow.

These are algebraic SGS models, unrelated to Dedalus boundary tau fields.
No grid filtering, initialization, wall regularization, or time integration is
performed here. Expressions depend on live fields, including RK-stage updates.
"""

import math


def hzz_dx_force(d3, coords, u, ex, ez, delta):
    """Horizontal stress divergence from the zz Hessian pair, in both components."""
    ux_zz, w_zz = (d3.Differentiate(d3.Differentiate(u @ e, coords["z"]), coords["z"])
                   for e in (ex, ez))
    coefficient = delta**4 / 288
    return (-d3.Differentiate(coefficient * (ux_zz * ux_zz), coords["x"]) * ex
            - d3.Differentiate(coefficient * (w_zz * ux_zz), coords["x"]) * ez)


def build_ngm(d3, coords, u, b, ex, ez, *, delta, stress_model="ngm2", scalar_model="ngm2",
              sixth_fit=None):
    """Return full stress, scalar flux, their negative divergences and transfers.

    delta is an isotropic physical width, not a grid-point count. Choose stress
    and scalar closures independently from none/ngm2/ngm4 for ablation studies.
    Use physical u and b, never the solver's tau-lifted grad_u or grad_b.
    """
    orders = {"none": 0, "ngm2": 2, "ngm4": 4, "gauss-ngm4": 4, "ngm6": 6}
    if stress_model not in orders or scalar_model not in orders:
        raise ValueError(f"Expected models from {tuple(orders)}")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite positive physical length")
    dx = lambda value: d3.Differentiate(value, coords["x"])
    dz = lambda value: d3.Differentiate(value, coords["z"])
    ux, uz = u @ ex, u @ ez
    first = {"u": (dx(ux), dz(ux)), "w": (dx(uz), dz(uz)), "b": (dx(b), dz(b))}
    second = {}
    order = max(orders[stress_model], orders[scalar_model])
    if order >= 4:
        for name, field in (("u", ux), ("w", uz), ("b", b)):
            second[name] = (dx(dx(field)), dx(dz(field)), dz(dz(field)))
    if order == 6:
        if sixth_fit is None or not math.isclose(sixth_fit["delta"], delta, rel_tol=1e-10):
            raise ValueError("NGM6 requires a discovery fit at the simulation filter width")
        third = {name: (dx(xx), dx(xz), dx(zz), dz(zz)) for name, (xx, xz, zz) in second.items()}

    # Reference-width transfer from the Gauss discovery notebook.
    scale = (delta / 0.048828125)**4
    if stress_model == "gauss-ngm4":
        hess = (second["u"], second["w"])
        trace = sum(m*h*h for component in hess for m, h in zip((1, 2, 1), component))
        xx, xz, zz = (sum(h[i]*(h[0]+h[2]) for h in hess) for i in range(3))
        isotropic = 2.71206098189e-8 * trace / 2
        signed = -2.71226636926e-8
        diagonal = signed * (xx - zz) / 2
        calibrated = {("u", "u"): isotropic + diagonal, ("w", "w"): isotropic - diagonal,
                      ("u", "w"): signed * xz}

    def covariance(a, c, model):
        if model == "none":
            return 0 * b
        value = delta**2 / 12 * sum(v*w for v, w in zip(first[a], first[c]))
        if model == "gauss-ngm4":
            if c != "b":
                return value + scale * calibrated[a, c]
            flux = sum(m*v*w for m, v, w in zip((1, 2, 1), second[a], second[c]))
            return value + scale * 4.55352007129e-8 * flux
        if model in ("ngm4", "ngm6"):
            value += delta**4 / 288 * sum(m*v*w for m, v, w in zip((1, 2, 1), second[a], second[c]))
        if model == "ngm6":
            fit = sixth_fit["selected"]["phi" if c == "b" else "tau"]
            left, right = third[a], third[c]
            if fit["shape"] == "third_derivative_contraction":
                term = sum(m*v*w for m, v, w in zip((1, 3, 3, 1), left, right))
            elif fit["shape"] == "gradient_of_laplacian":
                term = sum((left[i]+left[i+2])*(right[i]+right[i+2]) for i in range(2))
            else:
                raise ValueError(f"Unknown NGM6 shape {fit['shape']}")
            if not math.isfinite(fit["multiplier"]):
                raise ValueError("Expected a finite NGM6 multiplier")
            value += fit["multiplier"] * delta**6 / 10368 * term
        return value

    xx = covariance("u", "u", stress_model)
    xz = covariance("u", "w", stress_model)
    zz = covariance("w", "w", stress_model)
    phix = covariance("u", "b", scalar_model)
    phiz = covariance("w", "b", scalar_model)
    # Keep components explicit: no ambiguity about Dedalus tensor axis order.
    force = -(dx(xx) + dz(xz))*ex - (dx(xz) + dz(zz))*ez if stress_model != "none" else 0*u
    scalar_force = -dx(phix) - dz(phiz) if scalar_model != "none" else 0*b
    pi = -(xx*first["u"][0] + xz*(first["u"][1]+first["w"][0]) + zz*first["w"][1])
    pi_b = -(phix*first["b"][0] + phiz*first["b"][1])
    return dict(sgs_tau_xx=xx, sgs_tau_xz=xz, sgs_tau_zz=zz,
                sgs_phi_x=phix, sgs_phi_z=phiz, sgs_force=force,
                sgs_scalar_force=scalar_force, sgs_Pi_u=pi, sgs_Pi_b=pi_b)

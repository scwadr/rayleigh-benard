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


def build_ngm(d3, coords, u, b, ex, ez, *, delta, stress_model="ngm2", scalar_model="ngm2"):
    """Return full stress, scalar flux, their negative divergences and transfers.

    delta is an isotropic physical width, not a grid-point count. Choose stress
    and scalar closures independently from none/ngm2/ngm4 for ablation studies.
    Use physical u and b, never the solver's tau-lifted grad_u or grad_b.
    verify_ngm_operators.py checks these expressions against analytic fields.
    """
    orders = {"none": 0, "ngm2": 2, "ngm4": 4}
    if stress_model not in orders or scalar_model not in orders:
        raise ValueError("Models must be none, ngm2, or ngm4")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite positive physical length")
    dx = lambda value: d3.Differentiate(value, coords["x"])
    dz = lambda value: d3.Differentiate(value, coords["z"])
    ux, uz = u @ ex, u @ ez
    first = {"u": (dx(ux), dz(ux)), "w": (dx(uz), dz(uz)), "b": (dx(b), dz(b))}
    second = {}
    if max(orders[stress_model], orders[scalar_model]) == 4:
        for name, field in (("u", ux), ("w", uz), ("b", b)):
            second[name] = (dx(dx(field)), dx(dz(field)), dz(dz(field)))

    def covariance(a, c, model):
        if model == "none":
            return 0 * b
        value = delta**2 / 12 * sum(v*w for v, w in zip(first[a], first[c]))
        if model == "ngm4":
            value += delta**4 / 288 * sum(m*v*w for m, v, w in zip((1, 2, 1), second[a], second[c]))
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

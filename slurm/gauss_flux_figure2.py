"""Pointwise Figure 2 checks for a live Copy2-Gauss kernel on PACE.

    from slurm.gauss_flux_figure2 import plot_flux
    output = plot_flux(globals())  # submit the matched-width PACE sweep
"""

import csv
import json
import math
import os
import shutil
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix


MODELS = ("NGM2", "NGM4", "Interpolated fit", "Gauss fit")
TARGETS = ("tau", "phi")
METRICS = ("closure_accuracy_A", "flux_accuracy_A", "mean_flux_ratio")
UNIFORM_RUN = Path(os.environ.get("GAUSS_INTERPOLATED_RUN",
    "/storage/scratch1/2/ashelestov3/rayleigh-benard/thesis_runs/20261009T163805.093533Z_1c0c01d7"))
UNIFORM_FLUX = UNIFORM_RUN / "flux_20261009T183149.373380Z_0765d210"
UNIFORM_FIGURE = Path("/storage/scratch1/2/ashelestov3/rayleigh-benard/flux_analysis/"
                      "figure2_count_20261009T184836.997927Z_935aa43a")
# Signed coefficients printed by cell 26 of the saved interpolated Copy2 run.
# The STF entry multiplies Hessian(u_k)_ij * Laplacian(u_k).
UNIFORM_DELTA = 0.048828125
UNIFORM_COEFF = (2.35236327364e-8, -2.30789996292e-8, 2.62200397754e-8)
TERMS = (
    ("tau", "Rank 0", "∂α ∂β u_γ · ∂α ∂β u_γ"),
    ("tau", "Symmetric trace-free rank 2", "∂α ∂β u_γ · ∂δ² u_γ"),
    ("phi", "Rank 1", "∂β ∂γ b · ∂β ∂γ u_α"),
)


def _coefficients(report, delta):
    coeff = []
    for target, irrep, term in TERMS:
        row, = [r for r in report["models"] if r["target"] == target and r["irrep"] == irrep
                and r["baseline_mode"] == "theoretical" and r["correction_terms"] == 1]
        predictor, = row["correction_coefficients"]
        if predictor["term"] != term or not np.isclose(row["first_order_coefficient"],
                                                       delta**2 / 12, atol=0):
            raise ValueError(f"The selected {irrep} fit differs from the expected NGM4 form.")
        coeff.append(float(predictor["coefficient"]))
    return coeff


def _stencil(z, order):
    """Seven physical-coordinate nodes, centered at each retained z point."""
    points = np.arange(len(z) - 6)[:, None] + np.arange(7)
    offsets = z[points] - z[3:-3, None]
    scale = np.max(abs(offsets), axis=1)
    powers = (offsets[:, None, :] / scale[:, None, None]) ** np.arange(7)[None, :, None]
    rhs = np.zeros((len(points), 7, 1))
    rhs[:, order, 0] = math.factorial(order)
    coeff = np.linalg.solve(powers, rhs)[:, :, 0] / scale[:, None]**order
    return csr_matrix((coeff.ravel(), points.ravel(), np.arange(0, points.size + 1, 7)),
                      shape=(len(points), len(z)))


def _uniform_scores(directory, delta, times):
    if directory is None:
        choices = [(UNIFORM_FLUX, ""), (UNIFORM_FIGURE, "source_")]
    else:
        choices = [(Path(directory), prefix) for prefix in ("", "source_")]
    for folder, prefix in choices:
        path = folder / (prefix + "flux.json")
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        with np.load(folder / (prefix + "flux_moments.npz"), allow_pickle=False) as data:
            np.testing.assert_allclose(data["t"], times, rtol=1e-12, atol=1e-14)
            bounds = [[float(data[key][0]), float(data[key][-1])] for key in ("x", "y")]
        np.testing.assert_allclose(report["prescribed_coefficients"]["gradient"],
                                   delta**2 / 12, atol=0, rtol=1e-10)
        rows = []
        for target in TARGETS:
            for model, label in zip(MODELS, ("Prescribed gradient", "Prescribed gradient + Hessian",
                    "Theoretical residual-corrected " + ("[1,1]" if target == "tau" else "[1]"))):
                row, = [r for r in report["results"] if r["target"] == target and r["label"] == label]
                rows.append(dict(grid="Interpolated", model=model, target=target,
                                 **{k: row[k] for k in (*METRICS, "time_mean_flux_reference",
                                                        "time_mean_flux_model")}))
        return rows, dict(path=str(path), bounds=bounds)
    searched = ", ".join(str(folder) for folder, _ in choices)
    raise FileNotFoundError("Pass interpolated_dir= pointing to the matching flux.json and "
                            f"flux_moments.npz, or their source_ copies. Checked {searched}.")


def _derivatives(field, dx, z, operators):
    """Input is a strip with three x halo points on each side."""
    def dz(values, operator):
        nx, nz, nc = values.shape
        flat = values.transpose(1, 0, 2).reshape(nz, nx * nc)
        return (operator @ flat).reshape(-1, nx, nc).transpose(1, 0, 2)

    def centered(coeff):
        width = field.shape[0] - 6
        return sum(c * field[k:k + width] for k, c in enumerate(coeff) if c)

    core = field[3:-3]
    gx = (field[4:-2, 3:-3] - field[2:-4, 3:-3]) / (2 * dx)
    gz = np.gradient(core, z, axis=1, edge_order=2)[:, 3:-3]
    hxx = centered(np.array([2, -27, 270, -490, 270, -27, 2]) / (180 * dx**2))[:, 3:-3]
    hxz = dz(centered(np.array([-1, 9, -45, 0, 45, -9, 1]) / (60 * dx)), operators[0])
    hzz = dz(core, operators[1])
    return gx, gz, hxx, hxz, hzz


def _moments(ref, model, pi, pred, weights):
    def inner(a, b):
        return np.einsum("xzc,xzc,z->", a.reshape(*pi.shape, -1),
                         b.reshape(*pi.shape, -1), weights, optimize=False)
    return np.array([inner(ref, ref), inner(model, model), inner(ref, model),
                     inner(pi, pi), inner(pred, pred), inner(pi, pred),
                     np.einsum("xz,z->", pi, weights), np.einsum("xz,z->", pred, weights)])


def _tile(ns, it, start, stop, operators, weights, coeffs, snapshot):
    z, dx = ns["y"], ns["dx"]
    ix = np.arange(start - 3, stop + 3) % len(ns["x"])
    fields = np.concatenate((ns["u_bar"][ix, :, it], ns["b_filt"][ix, :, it, None]), axis=-1)
    gx, gz, xx, xz, zz = _derivatives(fields, dx, z, operators)
    gradient = np.stack((gx, gz), axis=-2)
    du, db = gradient[..., :2], gradient[..., 2]
    strain = (du + du.swapaxes(-1, -2)) / 2
    gram = np.einsum("...ki,...kj->...ij", du, gradient)
    hess = sum(m * v[..., :2, None] * v[..., None, :] for m, v in ((1, xx), (2, xz), (1, zz)))
    lap = xx[..., :2] + zz[..., :2]
    # Evaluate the actual discovered STF term, including discrete divergence effects.
    contracted = [np.sum(v[..., :2] * lap, axis=-1) for v in (xx, xz, zz)]
    stf = np.empty_like(hess[..., :2])
    stf[..., 0, 0] = (contracted[0] - contracted[2]) / 2
    stf[..., 1, 1] = -stf[..., 0, 0]
    stf[..., 0, 1] = stf[..., 1, 0] = contracted[1]
    trace_part = np.trace(hess[..., :2], axis1=-2, axis2=-1)[..., None, None] * np.eye(2) / 2
    g = ns["delta"]**2 / 12 * gram
    h = ns["delta"]**4 / 288 * hess
    out = np.empty((len(MODELS), 2, 8))
    for j, target in enumerate(TARGETS):
        ref = ns[target][start:stop, 3:-3, it]
        def transfer(value):
            if target == "tau":
                return -np.einsum("...ij,...ij->...", strain, value)
            return -np.einsum("...i,...i->...", db, value)
        pi = transfer(ref)
        if snapshot is not None:
            snapshot[0, j] = pi
        base = g[..., :2] if j == 0 else g[..., 2]
        prescribed = h[..., :2] if j == 0 else h[..., 2]
        corrections = [0., prescribed]
        for trace, deviator, flux in coeffs:
            corrections.append(trace * trace_part + deviator * stf if j == 0 else flux * hess[..., 2])
        for k, correction in enumerate(corrections):
            model = base + correction
            pred = transfer(model)
            out[k, j] = _moments(ref, model, pi, pred, weights)
            if snapshot is not None:
                snapshot[k + 1, j] = pred
    return out


def plot_flux(ns):
    """Submit the Figure 2 scale sweep independently of this kernel."""
    from .gauss_flux_sweep import submit
    return submit(Path(ns["run_dir"]), ns["archive_path"])


def plot_single_width_flux(ns, interpolated_dir=None):
    """Optional single-width diagnostic for the completed Gauss discovery run."""
    x, z, times = (np.asarray(ns[key]) for key in ("x", "y", "t"))
    delta = float(ns["delta"])
    if not np.isclose(delta, UNIFORM_DELTA, atol=0, rtol=1e-10):
        raise ValueError("The archived interpolated fit is specific to Delta=0.048828125.")
    if len(times) < 2 or not np.all(np.diff(times) > 0) or not np.all(np.diff(z) > 0):
        raise ValueError("Expected increasing Gauss coordinates and at least two snapshot times.")
    gauss = _coefficients(ns["second_order_report"], delta)
    rows, uniform = _uniform_scores(interpolated_dir, delta, times)
    output = Path(ns["run_dir"]) / ("figure2_flux_" + uuid4().hex)
    output.mkdir()
    print("Flux archive:", output, flush=True)
    shutil.copyfile(__file__, output / Path(__file__).name)
    operators = [_stencil(z, order) for order in (1, 2)]
    weights = np.asarray(ns["qz"])[3:-3]
    weights = weights / (len(x) * weights.sum())
    dt = np.diff(times)
    tw = np.r_[dt[0], dt[:-1] + dt[1:], dt[-1]] / (2 * dt.sum())
    np.savez(output / "quadrature.npz", x=x, z=z[3:-3], qz=ns["qz"][3:-3],
             dx=float(ns["dx"]), times=times, time_weights=tw)
    moments = np.empty((len(times), len(MODELS), 2, 8))
    frame = len(times) // 2
    for it in range(len(times)):
        snapshot = np.empty((5, 2, len(x), len(z)-6)) if it == frame else None
        total = np.zeros(moments.shape[1:])
        for start in range(0, len(x), 96):
            stop = min(start + 96, len(x))
            total += _tile(ns, it, start, stop, operators, weights, (UNIFORM_COEFF, gauss),
                           snapshot[:, :, start:stop] if snapshot is not None else None)
        if not np.isfinite(total).all():
            raise ValueError(f"Nonfinite moments at frame {it}")
        moments[it] = total
        if snapshot is not None:
            np.savez(output / "flux_snapshot.npz", x=x, z=z[3:-3], time=times[it],
                     models=("Filtered DNS", *MODELS), targets=TARGETS, transfer=snapshot)
        if (it+1) % 10 == 0 or it+1 == len(times):
            np.savez(output / f"moments_through_{it+1:04d}.npz", moments=moments[:it+1],
                     times=times[:it+1], time_weights=tw[:it+1], models=MODELS, targets=TARGETS,
                     columns=("ref2", "model2", "cross", "flux_ref2", "flux_model2",
                              "flux_cross", "mean_flux_ref", "mean_flux_model"))
            print(f"Saved moments for {it+1}/{len(times)} frames", flush=True)
    integrated = np.tensordot(tw, moments, axes=1)
    for k, model in enumerate(MODELS):
        for j, target in enumerate(TARGETS):
            a,b,c,d,e,f,r,m = map(float, integrated[k,j])
            rows.append(dict(grid="Gauss", model=model, target=target,
                             closure_accuracy_A=c/max(a,b) if max(a,b)>0 else None,
                             flux_accuracy_A=f/max(d,e) if max(d,e)>0 else None,
                             mean_flux_ratio=m/r if abs(r)>1e-10*math.sqrt(d) else None,
                             time_mean_flux_reference=r, time_mean_flux_model=m))
    with (output / "metrics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(delta=delta, gauss_run=str(ns["run_dir"]), input=ns.get("input_identity"),
                    gauss_report=str(ns.get("report_path")), interpolated_reference=uniform,
                    interpolated_coefficients=UNIFORM_COEFF, gauss_coefficients=gauss,
                    coefficient_order=["stress trace", "signed stress STF", "buoyancy flux"],
                    interpolated_fit_source="Copy2 cell 26, 20261009T163805.093533Z_1c0c01d7",
                    gauss_bounds=[[float(x[0]),float(x[-1])],[float(z[3]),float(z[-4])]],
                    spatial_average="periodic x, physical Gauss weights on retained z nodes",
                    derivatives="centered first gradients; seven-node Hessians on native coordinates",
                    evaluation="native-domain a priori scores on discovery snapshots")
    (output / "settings.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True, constrained_layout=True)
    for j, title in enumerate(("Stress / kinetic-energy transfer", "Buoyancy flux / variance transfer")):
        axes[0,j].set_title(title)
        for i, (key, label) in enumerate(zip(METRICS, ("Closure accuracy", "Local transfer accuracy",
                                                       "Mean transfer / DNS mean"))):
            ax = axes[i,j]
            for grid, marker, offset in (("Gauss", "o", -.08), ("Interpolated", "s", .08)):
                records = [row for row in rows if row["grid"] == grid and row["target"] == TARGETS[j]]
                if records:
                    ax.scatter([MODELS.index(r["model"])+offset for r in records],
                               [np.nan if r[key] is None else r[key] for r in records],
                               marker=marker, label=grid)
            ax.axhline(1, color=".65", linewidth=.8)
            ax.set_ylabel(label)
            ax.set_xticks(range(len(MODELS)), MODELS, rotation=15)
    axes[0,0].legend()
    fig.suptitle(f"Native-domain a priori comparison, Δ = {delta:g}")
    for suffix in ("png", "pdf"):
        fig.savefig(output / ("figure2." + suffix), dpi=180)
    (output / "COMPLETE").touch(exist_ok=False)
    _display_saved(fig, output / "figure2.png")
    return output


def _display_saved(fig, path):
    from IPython.display import Image, display
    plt.close(fig)
    display(Image(filename=str(path)))


def compare_flux_snapshot(ns, gauss_output):
    """Optional: run from interpolated Copy2 with its Figure 2 fields in memory.

    Map the saved Gauss transfer onto common uniform points, after computing
    each transfer on its native grid. Report errors for this snapshot only.
    """
    from scipy.interpolate import RegularGridInterpolator

    folder = Path(gauss_output)
    settings = json.loads((folder / "settings.json").read_text())
    np.testing.assert_allclose(ns["delta"], settings["delta"], rtol=1e-10, atol=0)
    with np.load(folder / "flux_snapshot.npz", allow_pickle=False) as saved:
        gx, gz, time = saved["x"], saved["z"], float(saved["time"])
        interpolator = RegularGridInterpolator((gx, gz), saved["transfer"].transpose(2, 3, 0, 1))
    it, = np.flatnonzero(np.isclose(ns["t"], time, rtol=1e-12, atol=1e-14))
    x, z = np.asarray(ns["fx"]), np.asarray(ns["fy"])
    resolved, measured = ns["flux_resolved"], ns["flux_measured"]
    fields = dict(x=x, y=z, dx=ns["dx"], delta=ns["delta"], u_bar=resolved["u"],
                  b_filt=resolved["b"], tau=measured["tau"], phi=measured["phi"])
    margin = int(ns["flux_margin"])
    xi = np.flatnonzero((x >= gx[0]) & (x <= gx[-1]) &
                        (np.arange(len(x)) >= margin) & (np.arange(len(x)) < len(x)-margin))
    zi = np.flatnonzero((z >= gz[0]) & (z <= gz[-1]) &
                        (np.arange(len(z)) >= margin) & (np.arange(len(z)) < len(z)-margin))
    if min(len(xi),len(zi)) < 2:
        raise ValueError("The snapshot grids have insufficient common interior.")
    ops = [_stencil(z, order) for order in (1, 2)]
    weights = np.ones(len(z)-6) / (len(x)*(len(z)-6))
    sums = np.zeros((5, 2, 4))
    # Keep a display-resolution sample; the numerical comparison uses every common point.
    xs, zs = xi[::max(1,len(xi)//450)], zi[::max(1,len(zi)//220)]
    maps = np.empty((2, 5, 2, len(xs), len(zs)))
    for start in range(xi[0], xi[-1]+1, 96):
        stop = min(start + 96, xi[-1]+1)
        native = np.empty((5, 2, stop-start, len(z)-6))
        _tile(fields, it, start, stop, ops, weights, (UNIFORM_COEFF, settings["gauss_coefficients"]),
              native)
        native = native[..., zi-3]
        xx, zz = np.meshgrid(x[start:stop], z[zi], indexing="ij")
        remapped = interpolator((xx, zz)).transpose(2, 3, 0, 1)
        diff = remapped - native
        for k, values in enumerate((diff**2, native**2, remapped, native)):
            sums[..., k] += values.sum(axis=(-2,-1))
        mask = (xs >= start) & (xs < stop)
        for k, values in enumerate((native, remapped)):
            maps[k][:,:,mask,:] = values[:,:,xs[mask]-start,:][..., zs-zi[0]]
    comparison = folder / ("matched_snapshot_" + uuid4().hex)
    comparison.mkdir()
    count = len(xi)*len(zi)
    rows = []
    for k, name in enumerate(("Filtered DNS", *MODELS)):
        for j, target in enumerate(TARGETS):
            error, reference, gauss_sum, uniform_sum = sums[k,j]
            rows.append(dict(model=name, target=target, time=time, points=count,
                             relative_L2_vs_interpolated=math.sqrt(error/reference) if reference else None,
                             mean_gauss=gauss_sum/count, mean_interpolated=uniform_sum/count))
    with (comparison / "snapshot.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(comparison / "display_maps.npz", x=x[xs], z=z[zs], time=time, transfer=maps,
             grids=("Interpolated", "Gauss"), targets=TARGETS, models=("Filtered DNS", *MODELS))
    fig, axes = plt.subplots(4, 3, figsize=(13, 9), constrained_layout=True, sharex=True, sharey=True)
    for row, (model, target) in enumerate(((0,0),(2,0),(0,1),(2,1))):
        u, g = maps[:, model, target]
        common = max(abs(u).max(), abs(g).max(), np.finfo(float).tiny)
        for ax, values, limit in zip(axes[row], (u, g, g-u),
                                     (common, common, max(abs(g-u).max(), np.finfo(float).tiny))):
            im = ax.pcolormesh(x[xs], z[zs], values.T, shading="auto", cmap="RdBu_r",
                               vmin=-limit, vmax=limit, rasterized=True)
            fig.colorbar(im, ax=ax)
        axes[row,0].set_ylabel(("DNS" if model == 0 else "NGM4") + " / " + TARGETS[target] + "\nz")
    for ax, title in zip(axes[0], ("Interpolated", "Gauss", "Gauss − interpolated")):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("x")
    fig.suptitle(f"Local transfer on common physical points, t = {time:.8g}")
    fig.savefig(comparison / "local_transfer.png", dpi=180)
    print("Matched snapshot:", comparison)
    _display_saved(fig, comparison / "local_transfer.png")
    return comparison

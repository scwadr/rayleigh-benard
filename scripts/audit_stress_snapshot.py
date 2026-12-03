"""PACE-only field diagnostic of archived NGM4/P2/P3 stress and energy flux.

Consumes a completed Figure-2 comparison, not a prescribed-only sweep. No fits
are performed. P2/P3 mean candidate=3/4, separately for trace and STF.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
from uuid import uuid4
import zipfile

from plot_filtered_snapshot import notebook_filter


IRREPS = {0: "Rank 0", 2: "Symmetric trace-free rank 2"}
SUPPORTED = {
    0: {"∂α b · ∂α b", "∂α u_β · ∂α u_β", "u_α · ∂β² u_α"},
    2: {"∂α b · ∂β b", "∂γ u_α · ∂γ u_β", "u_α · ∂γ² u_β",
        "u_γ · ∂α ∂β u_γ"},
}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def selected_models(report):
    """Verify homogeneous equation -> RHS sign and exact candidate identity."""
    import numpy as np
    result = {}
    for budget in (2, 3):
        for rank, irrep in IRREPS.items():
            model_id = f"tau|{irrep}|general|candidate={budget+1}"
            matches = [m for m in report["discovery_bundle"]["closure_models"]
                       if m["model_id"] == model_id]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {model_id}")
            model = matches[0]
            if model["requested_terms"] != budget + 1 or model["irrep"] != irrep:
                raise ValueError("Candidate budget/irrep mismatch")
            rhs = {c["term"]: float(c["coefficient"]) for c in model["rhs_coefficients"]}
            equation = {c["term"]: float(c["coefficient"]) for c in model["coefficients"]}
            if len(rhs) != len(model["rhs_coefficients"]) or len(equation) != len(model["coefficients"]):
                raise ValueError("Duplicate coefficient terms")
            target = "T_αα" if rank == 0 else "T_αβ"
            target_coefficient = equation.pop(target)
            if target_coefficient == 0 or not np.isfinite([target_coefficient, *rhs.values(), *equation.values()]).all():
                raise ValueError("Invalid equation coefficients")
            for term in rhs.keys() | equation.keys():
                if not np.isclose(rhs.get(term, 0), -equation.get(term, 0) / target_coefficient,
                                  rtol=1e-12, atol=0):
                    raise ValueError(f"Equation/RHS sign or normalization mismatch: {model_id}, {term}")
            active = {term: c for term, c in rhs.items() if c != 0}
            if not active:
                raise ValueError(f"Empty selected model: {model_id}")
            if not active.keys() <= SUPPORTED[rank]:
                raise ValueError(f"Independent diagnostic needs explicit contractions for: {active.keys() - SUPPORTED[rank]}")
            result[budget, rank] = dict(model_id=model_id, active=active,
                requested_predictors=budget, actual_predictors=len(active),
                target_relative_weak_residual=model["target_relative_residual"])
    return result


def load_reports(comparison):
    """Use the exact source reports copied into the comparison; verify hashes."""
    import numpy as np
    if not (comparison / "COMPLETE").is_file() or (comparison / "FAILED").exists():
        raise ValueError("Comparison must be completed")
    analysis = read_json(comparison / "analysis.json")
    plan = read_json(comparison / "scale_plan.json")
    if plan["schema_version"] != 1:
        raise ValueError("Expected schema-1 scale plan")
    measurement = read_json(comparison / "measurement.json")
    if digest((comparison / "scale_plan.json").read_bytes()) != measurement["scale_plan_sha256"]:
        raise ValueError("Scale plan checksum mismatch")
    sources = {source["sha256"]["flux.json"]: source for source in analysis["sources"]}
    reports = []
    for path in sorted((comparison / "sources").glob("width_*/source_flux.json")):
        content = path.read_bytes()
        if digest(content) not in sources:
            raise ValueError(f"Unrecognized or changed comparison source: {path}")
        report = json.loads(content)
        if report["schema_version"] != 4:
            raise ValueError("Expected schema-4 flux report")
        if report["definitions"]["Pi_tau"] != "-sum_ij S_ij tau_ij":
            raise ValueError("Unknown archived energy-flux convention")
        if (report["settings"]["gradients"] != "numpy.gradient edge_order=2, matching fitted baseline construction"
                or report["settings"]["hessians_and_library_derivatives"] != "findiff acc=6; spatial-only on common crop, interior margin 8"):
            raise ValueError("Unsupported archived derivative convention")
        physics = report["discovery_bundle"]["scientific_settings"]
        for name in ("dx", "dy", "alpha"):
            if not np.isclose(physics[name], plan[name], rtol=1e-12, atol=0):
                raise ValueError(f"Plan/report {name} mismatch")
        if not np.isclose(physics["delta"], physics["delta_dx"] * plan["dx"], rtol=1e-12, atol=0):
            raise ValueError("Physical filter width mismatch")
        identity = report["discovery_bundle"]["data"]["npz"]
        if any(identity[k] != plan["data"][k] for k in ("path", "size_bytes", "mtime_ns")):
            raise ValueError("Comparison sources have different input identities")
        models = selected_models(report)
        reports.append((physics["delta_dx"], path, report, models))
    reports.sort(key=lambda row: row[0])
    if len(reports) != len(plan["delta_dx"]) or not np.allclose(
            [row[0] for row in reports], sorted(plan["delta_dx"]), rtol=1e-12, atol=0):
        raise ValueError("Comparison does not contain exactly all planned widths")
    return plan, reports


def frame_from_npz(path, key, index, shape, scratch, expected_hash=None):
    """One member on scratch at a time; only one timestep copied into RAM."""
    import numpy as np
    target = scratch / (key + ".npy")
    checksum = hashlib.sha256()
    with zipfile.ZipFile(path) as archive, archive.open(key + ".npy") as src, target.open("wb") as dst:
        while block := src.read(8 * 1024**2):
            checksum.update(block)
            dst.write(block)
    if expected_hash is not None and checksum.hexdigest() != expected_hash:
        raise ValueError(f"Measured velocity member checksum changed: {key}")
    array = np.load(target, mmap_mode="r", allow_pickle=False)
    if array.shape != shape:
        raise ValueError(f"Unexpected {key} shape: {array.shape}")
    frame = np.array(array[..., index], dtype=float)
    del array
    target.unlink()
    if not np.isfinite(frame).all():
        raise ValueError(f"Nonfinite {key} frame")
    return frame, checksum.hexdigest()


def stf(tensor):
    import numpy as np
    symmetric = (tensor + tensor.swapaxes(-1, -2)) / 2
    return symmetric - np.trace(symmetric, axis1=-2, axis2=-1)[..., None, None] * np.eye(2) / 2


def score(reference, model):
    """Instantaneous uniform spatial mean and full component contraction."""
    import numpy as np
    if reference.shape != model.shape or not np.isfinite([reference, model]).all():
        raise ValueError("Nonfinite or misaligned fields")
    spatial_count = reference.shape[0] * reference.shape[1]
    aa, bb, ab = [float(np.sum(value) / spatial_count) for value in
                  (reference * reference, model * model, reference * model)]
    error2 = float(np.sum((model - reference)**2) / spatial_count)
    return dict(A=ab / max(aa, bb) if max(aa, bb) else None,
                cosine=ab / float(np.sqrt(aa*bb)) if aa and bb else None,
                model_to_reference_norm=float(np.sqrt(bb/aa)) if aa else None,
                relative_L2=float(np.sqrt(error2 / aa)) if aa else None,
                reference_norm2=aa, model_norm2=bb, cross=ab)


def evaluate(fields, reference, dx, dy, delta, margin, models):
    """Explicit independent contractions for the seven active archived terms.

    D[..., k, i] = d_k u_i; H[..., k, m, i] = d_k d_m u_i.
    Unknown terms fail closed instead of guessing a tensor convention.
    """
    import numpy as np
    from findiff import FinDiff
    u, b = fields["u"], fields["b"]
    cut = (slice(margin, -margin),) * 2
    D2 = np.stack(np.gradient(u, dx, dy, axis=(0, 1), edge_order=2), axis=-2)[cut]
    D6 = np.stack([FinDiff(axis, h, 1, acc=6)(u) for axis, h in enumerate((dx, dy))], axis=-2)[cut]
    gb = np.stack([FinDiff(axis, h, 1, acc=6)(b) for axis, h in enumerate((dx, dy))], axis=-1)[cut]
    H = np.empty((*u[cut].shape[:2], 2, 2, 2))
    H[..., 0, 0, :] = FinDiff(0, dx, 2, acc=6)(u)[cut]
    H[..., 1, 1, :] = FinDiff(1, dy, 2, acc=6)(u)[cut]
    H[..., 0, 1, :] = FinDiff((0, dx, 1), (1, dy, 1), acc=6)(u)[cut]
    H[..., 1, 0, :] = H[..., 0, 1, :]
    lap_u = H[..., 0, 0, :] + H[..., 1, 1, :]
    G6 = np.einsum("...ki,...kj->...ij", D6, D6)
    terms = {
        "∂α b · ∂α b": np.sum(gb * gb, axis=-1),
        "∂α b · ∂β b": gb[..., :, None] * gb[..., None, :],
        "∂α u_β · ∂α u_β": np.sum(D6 * D6, axis=(-2, -1)),
        "∂γ u_α · ∂γ u_β": G6,
        "u_α · ∂β² u_α": np.sum(u[cut] * lap_u, axis=-1),
        "u_α · ∂γ² u_β": u[cut][..., :, None] * lap_u[..., None, :],
        "u_γ · ∂α ∂β u_γ": np.einsum("...i,...kmi->...km", u[cut], H),
    }
    tau = {"definition": reference[cut]}
    for budget in (2, 3):
        pieces = {}
        for rank in (0, 2):
            pieces[rank] = sum(coefficient * terms[term]
                               for term, coefficient in models[budget, rank]["active"].items())
        tau[f"P{budget}"] = stf(pieces[2]) + pieces[0][..., None, None] * np.eye(2) / 2
    hessian_product = np.einsum("...kmi,...kmj->...ij", H, H)
    outputs = {}
    for convention, D in (("archived", D2), ("consistent6", D6)):
        tensors = dict(tau)
        tensors["NGM4"] = delta**2 / 12 * np.einsum("...ki,...kj->...ij", D, D) + delta**4 / 288 * hessian_product
        strain = (D + D.swapaxes(-1, -2)) / 2
        fluxes = {name: -np.einsum("...ij,...ij->...", strain, value) for name, value in tensors.items()}
        # Independent component contraction catches a missing xy factor of two.
        checks = {}
        for name, value in tensors.items():
            explicit = -(strain[..., 0, 0] * value[..., 0, 0]
                         + 2 * strain[..., 0, 1] * value[..., 0, 1]
                         + strain[..., 1, 1] * value[..., 1, 1])
            if not np.allclose(explicit, fluxes[name], rtol=1e-11, atol=1e-20):
                raise ValueError("Flux component contraction mismatch")
            tr = np.trace(value, axis1=-2, axis2=-1)
            dev = stf(value)
            norm = np.sum(value**2)
            split_norm = np.sum(dev**2) + np.sum(tr**2) / 2
            if not np.isclose(norm, split_norm, rtol=1e-12, atol=1e-25):
                raise ValueError("Trace/STF normalization mismatch")
            checks[name] = dict(trace_flux_rms=float(np.sqrt(np.mean((np.trace(strain, axis1=-2, axis2=-1)*tr/2)**2))),
                                flux_component_max_difference=float(np.max(np.abs(explicit-fluxes[name]))))
        outputs[convention] = dict(tau=tensors, pi=fluxes, checks=checks,
            divergence_rms=float(np.sqrt(np.mean(np.trace(D, axis1=-2, axis2=-1)**2))))
    return outputs


def plot_panels(output, convention, result, x, y, title, dpi):
    import numpy as np
    import matplotlib.pyplot as plt
    names = ("definition", "NGM4", "P2", "P3")
    values = [[result["tau"][name][..., i, j] for name in names] for i, j in ((0, 0), (0, 1), (1, 1))]
    values.append([result["pi"][name] for name in names])
    labels = (r"$\tau_{xx}$", r"$\tau_{xy}$", r"$\tau_{yy}$", r"$\Pi_u$")
    # Shared symmetric color range per row across every model; no percentile clipping.
    for errors in (False, True):
        fig, axes = plt.subplots(4, 4 if not errors else 3, figsize=(18, 12), layout="constrained")
        for row, (group, label) in enumerate(zip(values, labels)):
            fields = [v-group[0] for v in group[1:]] if errors else group
            limit = max(float(np.max(np.abs(v))) for v in fields) or 1.
            for col, (value, name) in enumerate(zip(fields, names[1:] if errors else names)):
                ax = axes[row, col]
                mesh = ax.pcolormesh(x, y, value.T, shading="nearest", cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True)
                ax.set(title=name + (" − definition" if errors else ""), xlabel="x", ylabel=label + "\ny", aspect="equal")
            fig.colorbar(mesh, ax=axes[row, :].tolist(), shrink=.8)
        fig.suptitle(title + " | " + convention + (" | signed errors" if errors else ""))
        fig.savefig(output / f"{convention}_{'errors' if errors else 'fields'}.png", dpi=dpi)
        plt.close(fig)


def run(args, output):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import matplotlib
    matplotlib.use("Agg")
    jax.config.update("jax_enable_x64", True)
    comparison = args.comparison.expanduser().resolve()
    plan, reports = load_reports(comparison)
    path = Path(plan["data"]["path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (plan["data"]["size_bytes"], plan["data"]["mtime_ns"]):
        raise ValueError("Input path/stat differs from measurement")
    with np.load(path, allow_pickle=False) as data:
        x, y, times = [np.asarray(data[key], dtype=float) for key in ("x", "y", "t")]
    stop = len(times) if plan["time_stop"] is None else plan["time_stop"]
    if not 0 <= plan["time_start"] <= args.time_index < stop <= len(times):
        raise ValueError("Time index outside archived analysis window")
    for coord, h in ((x, plan["dx"]), (y, plan["dy"])):
        if coord.ndim != 1 or not np.isfinite(coord).all() or not np.allclose(np.diff(coord), h, rtol=1e-12, atol=1e-14):
            raise ValueError("Invalid or incompatible grid")
    if len(y) != 1536 or not np.allclose(y, np.linspace(0, 1, 1536), rtol=1e-12, atol=1e-14):
        raise ValueError("Expected Copy2 interpolated y coordinates")
    raw, member_hashes = {}, {}
    with tempfile.TemporaryDirectory(dir=output, prefix="members_") as scratch:
        for name, key in (("u", "V"), ("v", "U"), ("b", "B")):
            raw[name], member_hashes[key] = frame_from_npz(path, key, args.time_index,
                (len(x), len(y), len(times)), Path(scratch), plan.get("velocity_member_sha256", {}).get(key + ".npy"))
    shutil.copyfile(__file__, output / Path(__file__).name)
    shutil.copyfile(Path(__file__).with_name("plot_filtered_snapshot.py"), output / "plot_filtered_snapshot.py")
    for name in ("analysis.json", "scale_plan.json", "measurement.json"):
        shutil.copyfile(comparison / name, output / ("source_" + name))
    rows, audits = [], []
    for index, (width, report_path, report, models) in enumerate(reports):
        print(f"Snapshot {index+1}/{len(reports)}: Delta/dx={width:g}", flush=True)
        directory = output / f"width_{index:03d}"
        directory.mkdir()
        shutil.copyfile(report_path, directory / "source_flux.json")
        bundle = report["discovery_bundle"]
        discovery = Path(report["discovery_archive"])
        if not (discovery / "COMPLETE").is_file() or (discovery / "FAILED").exists():
            raise ValueError("Original discovery archive is incomplete")
        if read_json(discovery / "run.json") != bundle:
            raise ValueError("Original discovery manifest differs from comparison copy")
        info = bundle["sources"]["COnvection-FILTER-Copy2.ipynb"]
        notebook_path = discovery / info["archive_file"]
        if digest(notebook_path.read_bytes()) != info["sha256"]:
            raise ValueError("Archived filter notebook checksum mismatch")
        filter_field, notebook_bytes, filter_source = notebook_filter(notebook_path)
        (directory / "source_notebook.ipynb").write_bytes(notebook_bytes)
        (directory / "filter_cell.py").write_text(filter_source, encoding="utf-8")
        delta, alpha = bundle["scientific_settings"]["delta"], plan["alpha"]
        controls = bundle["run_controls"]
        if controls.get("time_start", 0) != plan["time_start"] or controls.get("time_stop") != plan["time_stop"]:
            raise ValueError("Archived discovery time window differs from plan")
        margin = report["settings"]["spatial_margin"]
        pads = report["settings"]["fit_crop_points"]
        if margin != 8 or pads != [int(np.ceil(alpha*delta/h)) for h in (plan["dx"], plan["dy"])]:
            raise ValueError("Unexpected flux crop or derivative margin")
        filtered = {}
        for name, value in raw.items():
            value, xp, yp = filter_field(jnp.asarray(value[..., None]), jnp.asarray(x), jnp.asarray(y), delta, alpha)
            filtered[name] = np.asarray(value)[..., 0]
        xp, yp = np.asarray(xp), np.asarray(yp)
        # Direct definition: filter raw products, then subtract resolved products.
        tau = np.empty((*filtered["u"].shape, 2, 2))
        for i, j, a, b in ((0, 0, "u", "u"), (0, 1, "u", "v"), (1, 1, "v", "v")):
            product, _, _ = filter_field(jnp.asarray((raw[a]*raw[b])[..., None]), jnp.asarray(x), jnp.asarray(y), delta, alpha)
            tau[..., i, j] = np.asarray(product)[..., 0] - filtered[a]*filtered[b]
        tau[..., 1, 0] = tau[..., 0, 1]
        # Replay the fixed notebook crop and the archived benchmark support crop.
        crop = tuple(slice(50+p, -50-p) for p in pads)
        fields = dict(u=np.stack([filtered["u"][crop], filtered["v"][crop]], axis=-1), b=filtered["b"][crop])
        del filtered
        fx, fy = xp[crop[0]], yp[crop[1]]
        if min(len(fx), len(fy)) <= 2*margin:
            raise ValueError("Empty comparison interior")
        with np.load(Path(report["discovery_archive"]) / "coordinates.npz", allow_pickle=False) as coords:
            if not np.array_equal(coords["x"], xp[50:-50]) or not np.array_equal(coords["y"], yp[50:-50]):
                raise ValueError("Recomputed filter coordinates differ from archived discovery")
            if not np.array_equal(coords["t"], times[plan["time_start"]:stop]):
                raise ValueError("Archived time coordinates differ from input")
        results = evaluate(fields, tau[crop], plan["dx"], plan["dy"], delta, margin, models)
        del fields, tau
        px, py = fx[margin:-margin], fy[margin:-margin]
        arrays = dict(x=px, y=py, time=np.array(times[args.time_index]))
        for convention, result in results.items():
            plot_panels(directory, convention, result, px, py,
                f"t index={args.time_index}, t={times[args.time_index]:.8g}, Delta/li={delta/plan['li']:.6g}", args.dpi)
            for name in ("definition", "NGM4", "P2", "P3"):
                tensor, pi = result["tau"][name], result["pi"][name]
                arrays[f"{convention}_tau_{name}"] = tensor
                arrays[f"{convention}_Pi_{name}"] = pi
                ref = result["tau"]["definition"]
                for quantity, reference, model in (
                    ("tau", ref, tensor), ("tau_STF", stf(ref), stf(tensor)),
                    ("tau_trace", np.trace(ref, axis1=-2, axis2=-1), np.trace(tensor, axis1=-2, axis2=-1)),
                    ("tau_xx", ref[..., 0, 0], tensor[..., 0, 0]),
                    ("tau_xy", ref[..., 0, 1], tensor[..., 0, 1]),
                    ("tau_yy", ref[..., 1, 1], tensor[..., 1, 1]),
                    ("Pi", result["pi"]["definition"], pi)):
                    rows.append(dict(delta_dx=width, delta_over_li=delta/plan["li"], convention=convention,
                                     model=name, quantity=quantity, **score(reference, model)))
            # Changes in all fluxes include the change in strain; P2/P3 stresses are fixed.
        np.savez_compressed(directory / "fields.npz", **arrays)
        archived_scores = [row for row in report["results"] if row["target"] == "tau" and (
            (row["family"] == "prescribed" and row["model_order"] == 2) or
            (row["family"] == "general" and set(row["model_ids"]) in [
                {models[budget, rank]["model_id"] for rank in (0, 2)} for budget in (2, 3)]))]
        audit = dict(delta_dx=width, delta_over_li=delta/plan["li"],
            selected_models=[dict(budget=k[0], rank=k[1], **v) for k, v in models.items()],
            crop_points_from_filter_output=[50+p+margin for p in pads], shape=[len(px), len(py)],
            checks={key: dict(divergence_rms=value["divergence_rms"], models=value["checks"],
                spatial_mean_Pi={name: float(np.mean(pi)) for name, pi in value["pi"].items()})
                for key, value in results.items()},
            archived_time_averaged_scores=archived_scores,
            archive_package=bundle.get("pyspider", "Legacy archive: no pinned PySPIDER identity"),
            scientific_settings=bundle["scientific_settings"],
            note="Instantaneous independent contraction diagnostic, not a replay of the time average or a refit")
        write_json(directory / "audit.json", audit)
        audits.append(dict(delta_dx=width, directory=directory.name))
        del results, arrays
        jax.clear_caches()
    if (path.stat().st_size, path.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError("Input changed during diagnostic")
    with (output / "instantaneous_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for col, convention in enumerate(("archived", "consistent6")):
        for row, quantity in enumerate(("tau", "Pi")):
            ax = axes[row, col]
            for name in ("NGM4", "P2", "P3"):
                selected = [r for r in rows if (r["convention"], r["quantity"], r["model"]) == (convention, quantity, name)]
                ax.plot([r["delta_over_li"] for r in selected],
                        [np.nan if r["A"] is None else r["A"] for r in selected], "o-", label=name)
            ax.set(title=convention, xlabel=r"$\Delta/\ell_i$", ylabel=f"Instantaneous A({quantity})")
            ax.axhline(1, color="grey", linestyle=":")
            ax.legend()
    fig.suptitle(f"Timestep {args.time_index}; fixed archived coefficients; no time averaging")
    fig.savefig(output / "instantaneous_accuracy.png", dpi=args.dpi)
    plt.close(fig)
    write_json(output / "audit.json", dict(comparison=str(comparison), time_index=args.time_index,
        time=float(times[args.time_index]), data=plan["data"], member_sha256=member_hashes, widths=audits,
        runtime=dict(python=sys.version, packages={name: version(name) for name in
            ("numpy", "scipy", "findiff", "jax", "jaxlib", "matplotlib")}),
        definitions=dict(tau="filter(u_i*u_j)-filter(u_i)*filter(u_j)", Pi="-S_ij*tau_ij (full symmetric tensor)",
            S="(d_i u_j + d_j u_i)/2", NGM4="Delta^2/12 d_k u_i d_k u_j + Delta^4/288 d_k d_m u_i d_k d_m u_j",
            assembly="STF(raw rank-2 RHS) + trace RHS * identity/2", A="<reference:model>/max(<reference:reference>,<model:model>) at this timestep"),
        limitations=["Not an independent-time validation; coefficients remain training fits.",
            "Archived time-averaged scores cannot be reproduced by one timestep.",
            "archived uses second-order first gradients for NGM4/strain and sixth-order discovered derivatives.",
            "consistent6 changes first gradients and strain only; it does not refit coefficients.",
            "Filters retain archived edge-padding and trimming/fallback. No spectral projection.",
            "Independent explicit term contractions cover the selected seven archived terms only.",
            "This does not execute the archived symbolic evaluator; agreement with its original time average is not established.",
            "PySPIDER is not imported or modified; legacy coefficients are not relabeled as pinned-package fits."]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=Path(__file__).resolve().parents[1] / "rundata",
                        help="Completed figure2_delta directory (default: repository rundata)")
    parser.add_argument("--time-index", type=int, default=50, help="Absolute input NPZ index")
    parser.add_argument("--output-root", type=Path, required=True, help="PACE scratch output parent")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    if args.time_index < 0 or args.dpi <= 0:
        parser.error("Require nonnegative time index and positive DPI")
    output = args.output_root.expanduser().resolve() / ("stress_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    print("Output:", output, flush=True)
    try:
        run(args, output)
        (output / "COMPLETE").write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    except BaseException:
        (output / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()

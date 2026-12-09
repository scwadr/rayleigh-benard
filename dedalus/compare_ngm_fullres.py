"""Compare synchronized 4096 x 1536 Dedalus trajectories on PACE."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct


MODELS = ("none", "ngm2", "ngm4")


def checked_times(file, expected):
    times = file["scales/sim_time"][:]
    if times.shape != expected.shape or not np.allclose(times, expected, rtol=0, atol=1e-9):
        raise ValueError(f"Unexpected output times in {file.filename}")
    if not np.all(np.diff(times) > 0):
        raise ValueError(f"Repeated or reversed output times in {file.filename}")
    return times


def load_run(stack, path, model, base, half):
    settings = json.loads((path / "settings.json").read_text())
    done = json.loads((path / "COMPLETE").read_text())
    if settings["model"] != model or done["model"] != model or done["steps"] != settings["steps"]:
        raise ValueError(f"Inconsistent completion record in {path}")
    for key in ("initialization", "start_time", "Ra", "Pr", "domain", "nx", "nz",
                "dealias", "delta", "timestepper"):
        if settings[key] != base[key]:
            raise ValueError(f"{path}: mismatched {key}")
    factor = 2 if half else 1
    if settings["dt"] * factor != base["dt"] or settings["steps"] != factor * base["steps"]:
        raise ValueError(f"{path}: mismatched timestep or duration")
    end = base["start_time"] + base["steps"] * base["dt"]
    if not np.isclose(done["final_time"], end, rtol=0, atol=1e-9):
        raise ValueError(f"{path}: final time mismatch")
    files = {}
    for name, cadence in (("snapshots", "save_every"), ("diagnostics", "diagnostics_every")):
        file = stack.enter_context(h5py.File(path / name / f"{name}_s1.h5", "r"))
        steps = np.r_[np.arange(0, base["steps"], base[cadence]), base["steps"]]
        checked_times(file, base["start_time"] + base["dt"] * steps)
        files[name] = file
    for key in ("mean_kinetic_energy", "volume_Nu"):
        if not np.isfinite(files["diagnostics"][f"tasks/{key}"][:]).all():
            raise ValueError(f"{path}: nonfinite {key}")
    return files


def grid(snapshot):
    b = snapshot["tasks/b"]
    x, z = (b.dims[axis][0][:] for axis in (1, 2))
    n = len(z)
    if (len(x), n) != (4096, 1536):
        raise ValueError("Expected the full paper DNS grid")
    theta = np.pi * (np.arange(n) + 0.5) / n
    if not np.allclose(z, (1 - np.cos(theta)) / 2, rtol=0, atol=1e-12):
        raise ValueError("Expected increasing Chebyshev-Gauss nodes on [0,1]")
    # Fejer's first rule: integrate the cosine interpolant on the physical z interval.
    moments = np.zeros(n)
    k = np.arange(0, n, 2)
    moments[k] = 1 / (1 - k*k)
    weights = dct(moments, type=3) / n
    return x, z, weights


def discrepancies(reference, candidate, index, z, weights, reference_index=None):
    for name in ("u", "b"):
        a = reference[f"tasks/{name}"][index if reference_index is None else reference_index]
        b = candidate[f"tasks/{name}"][index]
        diff = b - a
        if name == "b":
            a -= 1 - z
        # Horizontal weights are constant and cancel in the relative norm.
        error = np.sum(np.square(diff) * weights)
        norm = np.sum(np.square(a) * weights)
        maximum = float(np.max(np.abs(diff)))
        relative = np.sqrt(error / norm) if norm > 0 else (0.0 if error == 0 else np.inf)
        if not np.isfinite(relative) or not np.isfinite(maximum):
            raise ValueError(f"Undefined field comparison for {name} in {candidate.filename}")
        yield ("theta" if name == "b" else "u"), float(relative), maximum


def write_csv(path, header, rows):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def production_plots(out, runs, x, z):
    fig, axes = plt.subplots(2, 1, sharex=True, constrained_layout=True)
    fields, panels = plt.subplots(2, 3, figsize=(13, 5), sharex=True, sharey=True,
                                  constrained_layout=True)
    profile, wind = plt.subplots(constrained_layout=True)
    series, stats, profiles = [], [], []
    images = [[], []]
    for model in MODELS:
        diagnostics = runs["standard", model]["diagnostics"]
        times = diagnostics["scales/sim_time"][:]
        for ax, key in zip(axes, ("volume_Nu", "mean_kinetic_energy")):
            values = diagnostics[f"tasks/{key}"][:].reshape(len(times))
            ax.plot(times, values, label=model)
            ax.set_ylabel(key)
            series.extend(zip([model]*len(times), [key]*len(times), times, values))
            # Four equal-duration blocks over the second half, with interpolated edges.
            edges = np.linspace((times[0] + times[-1])/2, times[-1], 5)
            means = []
            for left, right in zip(edges[:-1], edges[1:]):
                t = np.r_[left, times[(times > left) & (times < right)], right]
                v = np.interp(t, times, values)
                means.append(np.sum(np.diff(t)*(v[:-1]+v[1:])/2) / (right-left))
            stats.append([model, key, edges[0], edges[-1], np.mean(means), *means])
        snap = runs["standard", model]["snapshots"]
        ux = snap["tasks/u"][-1, 0].mean(axis=0)
        wind.plot(ux, z, label=model)
        profiles.extend(zip([model]*len(z), z, ux))
        for row, key in enumerate(("vorticity", "b")):
            field = snap[f"tasks/{key}"][-1]
            if not np.isfinite(field).all():
                raise ValueError(f"{model}: nonfinite final {key}")
            if key == "b":
                field -= 1-z
            images[row].append(field[::8, ::4].copy())
    for row, label in enumerate(("vorticity", "buoyancy fluctuation")):
        limit = max(np.abs(arr).max() for arr in images[row]) or 1
        for col, model in enumerate(MODELS):
            ax = panels[row, col]
            mesh = ax.pcolormesh(x[::8], z[::4], images[row][col].T, cmap="RdBu_r",
                                 vmin=-limit, vmax=limit, shading="auto", rasterized=True)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            if row == 0:
                ax.set_title("DNS" if model == "none" else model.upper())
        panels[row, 0].set_ylabel("z")
        fields.colorbar(mesh, ax=panels[row].tolist(), label=label, shrink=0.8)
    axes[0].legend()
    axes[-1].set_xlabel("Simulation time")
    wind.set(xlabel="Horizontal mean velocity", ylabel="z")
    wind.legend()
    fig.savefig(out / "transport.png", dpi=160)
    fields.savefig(out / "final_fields.png", dpi=160)
    profile.savefig(out / "mean_wind.png", dpi=160)
    plt.close("all")
    write_csv(out / "transport.csv", ("model", "quantity", "time", "value"), series)
    write_csv(out / "late_window.csv", ("model", "quantity", "start", "end", "mean",
              "block1", "block2", "block3", "block4"), stats)
    write_csv(out / "mean_wind.csv", ("model", "z", "mean_ux"), profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", choices=("test", "production"))
    parser.add_argument("--rtol", type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.rtol) or args.rtol <= 0:
        parser.error("rtol must be finite and positive")
    root = args.run / args.stage
    out = root / "comparison"
    out.mkdir(exist_ok=False)
    test = args.stage == "test"
    variants = ("standard", "half_dt") if test else ("standard",)
    base = json.loads((root / "standard/none/settings.json").read_text())
    rows, failures = [], []
    with ExitStack() as stack:
        runs = {(v, m): load_run(stack, root / v / m, m, base, v == "half_dt")
                for v in variants for m in MODELS}
        dns = runs["standard", "none"]["snapshots"]
        x, z, weights = grid(dns)
        times = dns["scales/sim_time"][:]
        initial = base["initialization"]
        with h5py.File(initial["path"], "r") as source:
            index = initial["index"]
            if (int(source["scales/write_number"][index]) != initial["write_number"]
                    or source["scales/sim_time"][index] != base["start_time"]):
                raise ValueError("Input checkpoint identity or restart time changed")
            for field, rel, maximum in discrepancies(source, dns, 0, z, weights, index):
                if rel > 1e-12:
                    failures.append(f"DNS restart differs from input {field} ({rel:g})")
        for (variant, model), run in runs.items():
            for field, rel, maximum in discrepancies(dns, run["snapshots"], 0, z, weights):
                if rel > 1e-12:
                    failures.append(f"{variant}/{model}: initial {field} differs from DNS ({rel:g})")
        for model in MODELS if test else MODELS[1:]:
            reference = runs["half_dt", model]["snapshots"] if test else dns
            candidate = runs["standard", model]["snapshots"]
            for i, t in enumerate(times):
                for field, rel, maximum in discrepancies(reference, candidate, i, z, weights):
                    rows.append((model, t, field, rel, maximum))
                    if test and rel > args.rtol:
                        failures.append(f"{model}: relative {field} error {rel:g} exceeds {args.rtol:g}")
        if not test:
            production_plots(out, runs, x, z)
    write_csv(out / "field_errors.csv", ("model", "time", "field", "relative_L2", "max_abs"), rows)
    result = dict(stage=args.stage, reference="half_dt" if test else "DNS",
                  timestep_threshold=args.rtol if test else None, failures=failures)
    (out / "report.json").write_text(json.dumps(result, indent=2))
    if failures:
        raise SystemExit("\n".join(failures))
    (out / "COMPLETE").write_text("Comparison completed\n")
    print(f"Comparison complete: {out}", flush=True)


if __name__ == "__main__":
    main()

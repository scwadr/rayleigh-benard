"""PACE Figure 2 sweep. Submit with python gauss_flux_sweep.py submit."""

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np

from gauss_flux_figure2 import METRICS, TARGETS, UNIFORM_COEFF, UNIFORM_DELTA, _moments


ROOT = Path(__file__).resolve().parent
NOTEBOOK = "COnvection-FILTER-Copy2-Chebyshev-Gauss.ipynb"
MODELS = ("Discovered P1", "Discovered P2", "Discovered P3", "NGM2 (Clark)", "NGM4")
COLORS = ("#1479b8", "#ff871c", "#299c32", "#565656", "#c75600")
CALIBRATIONS = ("Interpolated calibration", "Gauss calibration")
# Signed trace/STF/flux coefficients from the theoretical-baseline, one-predictor
# Gauss run d0972d4. The transfer experiment freezes C4/Delta^4 at this width.
GAUSS_COEFF = (2.71206098189e-8, -2.71226636926e-8, 4.55352007129e-8)
MARGIN = 8


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _uniform(plan, path):
    rows = []
    for r in _rows(path):
        if r["family"] == "general" and r["predictor_budget"] in ("1", "2", "3"):
            model = MODELS[int(r["predictor_budget"]) - 1]
        elif r["family"] == "prescribed" and r["model_order"] in ("1", "2"):
            model = MODELS[2 + int(r["model_order"])]
        else:
            continue
        rows.append(dict(grid="Interpolated", target=r["target"], model=model,
                         delta=float(r["delta"]), **{m: float(r[m]) if r[m] else None for m in METRICS}))
    _validate(rows, plan)
    return rows


def _validate(rows, plan):
    expected = set(product(plan["delta"], TARGETS, MODELS))
    actual = {(float(r["delta"]), r["target"], r["model"]) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Missing, duplicate, or mismatched model/target/width scores")


def render(folder, plan, rows, name, models=MODELS):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    grids = list(dict.fromkeys(r["grid"] for r in rows))
    fig = Figure(figsize=(11.5, 8.5))
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2, sharex=True)
    for j, target in enumerate(TARGETS):
        axes[0,j].set_title(("SGS stress tensor", "SGS buoyancy flux")[j])
        for i, metric in enumerate(METRICS):
            ax = axes[i,j]
            for grid in grids:
                for k, model in enumerate(models):
                    group = sorted((r for r in rows if (r["grid"], r["target"], r["model"]) ==
                                    (grid, target, model)), key=lambda r: float(r["delta"]))
                    style = ("-" if grid == "Gauss" else "--") if len(grids)>1 else (
                        {"NGM2 (Clark)": "--", "NGM4": "-."}.get(model, "-"))
                    ax.plot([float(r["delta"])/plan["li"] for r in group],
                            [float(r[metric]) if r[metric] not in ("", None) else np.nan for r in group],
                            color=COLORS[k], ls=style, marker="o" if grid == grids[0] else "s",
                            markersize=4, label=model)
            ax.axhline(1, color=".65", lw=.8, ls=":")
            ax.grid(alpha=.2)
            symbol = (r"\tau", r"\phi")[j]
            ax.set_ylabel((rf"$\mathcal{{A}}({symbol})$", rf"$\mathcal{{A}}(\Pi_{{{symbol}}})$",
                           rf"$\langle\Pi_{{{symbol}}}^{{M}}\rangle/\langle\Pi_{{{symbol}}}^{{DNS}}\rangle$")[i])
        axes[2,j].set_xticks(plan["delta_over_li"])
        axes[2,j].set_xlabel(r"$\delta=\Delta/\ell_i$")
    handles = axes[0,0].get_legend_handles_labels()[0][:len(models)]
    if len(grids)>1:
        handles += [Line2D([], [], color="black", ls=style, marker=marker, label=grid)
                    for grid, style, marker in (("Gauss","-","o"), ("Interpolated","--","s"))]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0,0,1,.91))
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=200)
    fig.clear()


def submit(parent=None, data=None):
    """Schedule each width separately, followed by an automatic comparison."""
    plan = _json(ROOT / "rundata/scale_plan.json")
    uniform = _uniform(plan, ROOT / "rundata/metrics.csv")
    parent = Path(parent or os.environ.get("SPIDER_ARCHIVES",
                  "/storage/scratch1/2/ashelestov3/rayleigh-benard/gauss-discovery"))
    folder = (parent / ("flux_scale_sweep_" + uuid4().hex)).resolve()
    folder.mkdir(parents=True)
    shutil.copyfile(ROOT / "rundata/scale_plan.json", folder / "scale_plan.json")
    for source in (Path(__file__), ROOT / "gauss_flux_figure2.py", ROOT / NOTEBOOK):
        shutil.copyfile(source, folder / source.name)
    _csv(folder / "interpolated.csv", uniform)
    (folder / "calibrations.json").write_text(json.dumps(dict(
        reference_delta=UNIFORM_DELTA, coefficient_order=["stress trace", "signed stress STF", "phi"],
        interpolated=UNIFORM_COEFF, gauss=GAUSS_COEFF, gauss_fit_commit="d0972d4",
        prescription="Gauss-grid transfer experiment: C2=Delta^2/12; C4=C4_ref*(Delta/Delta_ref)^4",
        interpolated_fit_source="Copy2 cell 26, 20261009T163805.093533Z_1c0c01d7"), indent=2))
    render(folder, plan, uniform, "interpolated_vs_delta")
    if data is not None:
        (folder / "data_path.txt").write_text(str(Path(data).resolve()))
    def schedule(action, options):
        command = shlex.join([sys.executable, str(folder / Path(__file__).name), action, str(folder)])
        return subprocess.check_output(["sbatch", "--parsable", "--chdir", str(ROOT),
            "--job-name=gauss_flux_" + action, "--output", str(folder / "%x-%A_%a.out"),
            "--account=gts-rg119", "--qos=embers", "--constraint=amd", "--nodes=1",
            "--ntasks=1", *options, "--wrap", command], text=True).strip().split(";")[0]
    print("Sweep archive:", folder, flush=True)
    job = schedule("width", [f"--array=0-{len(plan['delta'])-1}", "--cpus-per-task=4",
                             "--mem=512G", "--time=12:00:00"])
    (folder / "array_job.txt").write_text(job)
    merge = schedule("collect", ["--dependency=afterok:"+job, "--kill-on-invalid-dep=yes",
                                 "--mem=4G", "--time=00:20:00"])
    print(f"Width array {job}; figure job {merge}. Results: {folder}", flush=True)
    return folder


def width(folder):
    import nbformat
    from nbclient import NotebookClient
    plan = _json(folder / "scale_plan.json")
    idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
    dest = folder / f"width_{idx:03d}"
    dest.mkdir(exist_ok=True)
    attempt = dest / uuid4().hex
    attempt.mkdir()
    os.environ.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", TMPDIR=str(attempt))
    # Pin the helper sources used by all six kernels to this submission.
    nb = nbformat.read(folder / NOTEBOOK, as_version=4)
    chosen = [*range(1,10),13,14,15]
    cells = [nb.cells[i] for i in chosen]
    if "pace:closures-13" not in cells[-3].source or "pace:archive-15" not in cells[-1].source:
        raise ValueError("Unexpected discovery notebook layout")
    config = dict(filter_delta_dx=plan["delta_dx"][idx], homogeneous=False, inhomogeneous=False,
                  baseline_residuals=False, output_root=str(attempt))
    if (folder / "data_path.txt").exists():
        config["data_path"] = (folder / "data_path.txt").read_text()
    # Assemble only columns consumed by closure_sublibrary. Preserve their
    # original order and the notebook's regression/scaling and pruning rules.
    cells.insert(chosen.index(9), nbformat.v4.new_code_cell(
        "srd.irreps = tuple(i for i in srd.irreps if str(i) in "
        "('Rank 0', 'Rank 1', 'Symmetric trace-free rank 2'))\n"
        "srd.libs = {i: srd.libs[i] for i in srd.irreps}\n"
        "for i, lib in srd.libs.items():\n"
        "    target = fobs.string if str(i) == 'Rank 1' else Tobs.string\n"
        "    lib.terms = [term for term in lib.terms if\n"
        "        (len(term.primes) == 1 and term.primes[0].derivand.string == target "
        "and term.primes[0].nderivs == 0) or\n"
        "        all(p.derivand.string in {'u','p','b'} and p.derivative.torder == 0 "
        "for p in term.primes)]"))
    nb.cells = [nbformat.v4.new_code_cell(f"RUN_CONFIG = {config!r}")] + cells
    nb.cells.append(nbformat.v4.new_code_cell(
        f"import sys\nsys.path.insert(0, {str(folder)!r})\nfrom gauss_flux_sweep import score\n"
        f"with discovery_stage('flux-width'):\n    score(globals(), {str(attempt)!r}, {idx})"))
    for cell in nb.cells:
        cell.outputs = []
        cell.execution_count = None
    try:
        NotebookClient(nb, timeout=None, kernel_name=os.environ.get("SPIDER_KERNEL","spider-gauss"),
                       resources={"metadata":{"path":str(Path.cwd())}}).execute()
    finally:
        nbformat.write(nb, attempt / "executed.ipynb")
    (attempt / "COMPLETE").touch(exist_ok=False)


def _compile(term):
    from PySPIDER.commons.z3base import LiteralIndex, highest_index
    assignments = []
    count = highest_index(term.all_indices()) + 1 if term.all_indices() else 0
    for indices in product(range(2), repeat=count):
        indexed = term.map_all_indices(lambda i: LiteralIndex(indices[i.value])) if count else term
        factors = []
        for p in indexed.primes:
            if p.derivative.torder:
                raise ValueError("Temporal derivative in a spatial closure")
            orders = p.derivative.get_spatial_orders()
            factors.append((p.derivand.string, tuple(i.value for i in p.derivand.indices),
                            tuple(orders[LiteralIndex(k)] for k in range(2))))
        assignments.append((indices[:term.rank], factors))
    return term.rank, assignments


def score(ns, destination, idx):
    from functools import lru_cache
    from findiff import FinDiff
    dest = Path(destination)
    folder = dest.parent.parent
    plan = _json(folder / "scale_plan.json")
    dx, z, times = ns["dx"], ns["y"], ns["t"]
    np.testing.assert_allclose(ns["delta"], plan["delta"][idx], rtol=1e-10, atol=0)
    # Compare identical saved DNS times across the two native grids.
    with np.load(Path.cwd() / f"rundata/sources/width_{idx:03d}/source_flux_moments.npz") as ref:
        np.testing.assert_allclose(times, ref["t"], rtol=1e-12, atol=1e-14)
        dt = np.diff(times)
        time_weights = np.r_[dt[0], dt[:-1]+dt[1:], dt[-1]] / (2*dt.sum())
        np.testing.assert_allclose(time_weights, ref["time_weights"])
    candidates, plans = {}, {}
    for count in range(1,4):
        for target, irrep in (("tau","Rank 0"), ("tau","Symmetric trace-free rank 2"), ("phi","Rank 1")):
            entry = ns[target+"_regression_results"][irrep,count+1]
            active = [(t,c) for t,c in zip(entry["predictor_terms"],entry["predictor_coefficients"],
                                            strict=True) if c != 0]
            candidates[count,irrep] = active
            for term,_ in active:
                if term not in plans:
                    plans[term] = _compile(term)
    nx = len(ns["x"])
    cut = slice(MARGIN,-MARGIN)
    wz = ns["qz"][cut]
    wz = wz / (nx*wz.sum())
    measured_models = (*MODELS, *CALIBRATIONS)
    moments = np.zeros((len(times),len(measured_models),2,8))
    @lru_cache(None)
    def operator(orders):
        return FinDiff(*[(axis, coord, n) for axis,(coord,n) in enumerate(zip((dx,z),orders)) if n], acc=6)
    for it in range(len(times)):
        for start in range(0,nx,96):
            end = min(nx,start+96)
            ix = np.arange(start-MARGIN,end+MARGIN) % nx
            fields = {name: ns[key][ix,:,it] for name,key in
                      (("u","u_bar"),("p","p_filt"),("b","b_filt"))}
            @lru_cache(None)
            def prime(name, components, orders):
                field = fields[name][(slice(None),slice(None))+components]
                return (operator(orders)(field) if any(orders) else field)[cut,cut]
            @lru_cache(None)
            def value(term):
                rank, contractions = plans[term]
                v = np.zeros((end-start,len(wz))+(2,)*rank)
                for components, factors in contractions:
                    prod = 1.
                    for key in factors:
                        prod = prod * prime(*key)
                    v[(slice(None),slice(None))+components] += prod
                return v
            gradient = np.stack(np.gradient(fields["u"],dx,z,axis=(0,1),edge_order=2), axis=-2)[cut,cut]
            db = np.stack(np.gradient(fields["b"],dx,z,axis=(0,1),edge_order=2),axis=-1)[cut,cut]
            strain = (gradient+gradient.swapaxes(-2,-1))/2
            g = ns["delta"]**2/12
            tau2 = g*np.einsum("...ki,...kj->...ij",gradient,gradient)
            phi2 = g*np.einsum("...ki,...k->...i",gradient,db)
            tau4, phi4 = tau2.copy(), phi2.copy()
            hess_u = []
            for orders,mult in (((2,0),1),((1,1),2),((0,2),1)):
                hu = np.stack([prime("u",(i,),orders) for i in range(2)],axis=-1)
                hess_u.append(hu)
                h = mult*ns["delta"]**4/288
                tau4 += h*hu[..., :,None]*hu[...,None,:]
                phi4 += h*hu*prime("b",(),orders)[...,None]
            tensors, vectors = [], []
            for count in range(1,4):
                def piece(irrep):
                    return sum(c*value(t) for t,c in candidates[count,irrep])
                trace = piece("Rank 0")
                stf = piece("Symmetric trace-free rank 2")
                sym = (stf+stf.swapaxes(-2,-1))/2
                tensors.append(sym+(trace-np.trace(sym,axis1=-2,axis2=-1))[...,None,None]*np.eye(2)/2)
                vectors.append(piece("Rank 1"))
            tensors.extend((tau2, tau4))
            vectors.extend((phi2, phi4))
            lap = hess_u[0] + hess_u[2]
            xx,xz,zz = [np.sum(h*lap,axis=-1) for h in hess_u]
            stf = np.empty_like(tau2)
            stf[...,0,0] = (xx-zz)/2
            stf[...,1,1] = -stf[...,0,0]
            stf[...,0,1] = stf[...,1,0] = xz
            trace_h = sum(mult*np.sum(h*h,axis=-1) for mult,h in zip((1,2,1),hess_u))
            flux_h = sum(mult*h*prime("b",(),orders)[...,None] for mult,h,orders
                         in zip((1,2,1),hess_u,((2,0),(1,1),(0,2))))
            for ctrace,cstf,cphi in (UNIFORM_COEFF, GAUSS_COEFF):
                scale = (ns["delta"]/UNIFORM_DELTA)**4
                tensors.append(tau2 + scale*(ctrace*trace_h[...,None,None]*np.eye(2)/2 + cstf*stf))
                vectors.append(phi2 + scale*cphi*flux_h)
            for j,models in enumerate((tensors,vectors)):
                ref = ns[TARGETS[j]][start:end,cut,it]
                factor = -strain if j==0 else -db
                axes = (-2,-1) if j==0 else -1
                pi = np.sum(factor*ref,axis=axes)
                for k,model in enumerate(models):
                    moments[it,k,j] += _moments(ref,model,pi,np.sum(factor*model,axis=axes),wz)
            prime.cache_clear()
            value.cache_clear()
        if not np.isfinite(moments[it]).all():
            raise ValueError(f"Nonfinite flux moments at snapshot {it}")
        if (it+1)%10 == 0 or it+1 == len(times):
            np.savez(dest/f"moments_{it+1:04d}.npz", moments=moments[:it+1], t=times[:it+1],
                     time_weights=time_weights[:it+1], models=measured_models, targets=TARGETS,
                     columns=("ref2","model2","cross","flux_ref2","flux_model2","flux_cross","mean_ref","mean_model"))
    rows = []
    for k,model in enumerate(measured_models):
        for j,target in enumerate(TARGETS):
            a,b,c,d,e,f,r,m = time_weights @ moments[:,k,j]
            rows.append(dict(grid="Gauss",target=target,model=model,delta=plan["delta"][idx],
                             closure_accuracy_A=c/max(a,b) if max(a,b)>0 else None,
                             flux_accuracy_A=f/max(d,e) if max(d,e)>0 else None,
                             mean_flux_ratio=m/r if abs(r)>1e-10*np.sqrt(d) else None))
    _csv(dest/"gauss.csv",rows)


def collect(folder):
    plan = _json(folder / "scale_plan.json")
    gauss = []
    for i in range(len(plan["delta"])):
        marker, = (folder/f"width_{i:03d}").glob("*/COMPLETE")
        gauss.extend(_rows(marker.parent/"gauss.csv"))
    reference = [r for r in gauss if r["model"] in MODELS]
    _validate(reference,plan)
    uniform = _rows(folder/"interpolated.csv")
    output = folder/("figures_"+uuid4().hex)
    output.mkdir()
    _csv(output/"metrics.csv",uniform+gauss)
    render(output,plan,reference,"gauss_vs_delta")
    render(output,plan,uniform+reference,"gauss_and_interpolated_vs_delta")
    render(output,plan,gauss,"calibration_transfer_vs_delta", (*MODELS[-2:], *CALIBRATIONS))
    (output/"COMPLETE").touch(exist_ok=False)
    print(output,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("submit","width","collect"))
    parser.add_argument("folder",type=Path,nargs="?")
    args = parser.parse_args()
    if args.action == "submit":
        submit(args.folder)
    elif args.action == "width":
        width(args.folder)
    else:
        collect(args.folder)

"""Native-grid derivative contractions and sufficient statistics for NGM6."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import local

import numpy as np

from gauss_matrix_assembly import matrix_workers


SHAPES = ("third_derivative_contraction", "gradient_of_laplacian")


def sixth_order_terms(prime, delta):
    """Return (stress, buoyancy flux) predictors in Gaussian Taylor units."""
    derivatives = []
    for orders in ((3, 0), (2, 1), (1, 2), (0, 3)):
        u = np.stack([prime("u", (i,), orders) for i in range(2)], axis=-1)
        derivatives.append((u, prime("b", (), orders)))
    lap = [(derivatives[i][0] + derivatives[i+2][0],
            derivatives[i][1] + derivatives[i+2][1]) for i in range(2)]
    scale = delta**6 / 10368
    return [(sum(scale*m*u[..., :, None]*u[..., None, :] for m,(u,b) in zip(weights, pairs)),
             sum(scale*m*u*b[..., None] for m,(u,b) in zip(weights, pairs)))
            for pairs,weights in ((derivatives, (1,3,3,1)), (lap, (1,1)))]


def residual_statistics(ns, margin):
    """Reduce contiguous time splits to weighted products of residual and predictors."""
    from findiff import FinDiff
    dx, z, delta, times = (ns[k] for k in ("dx", "y", "delta", "t"))
    if len(times) < 4 or np.any(np.diff(times) <= 0):
        raise ValueError("NGM6 needs four or more ordered snapshots for two time splits")
    split = min(len(times)-2, max(2, 2*len(times)//3))
    nx = len(ns["x"])
    workers = matrix_workers(ns["run_controls"].get("workers"))
    block = min(96, max(1, (nx+workers-1)//workers))
    cut = slice(margin, -margin)
    wz = ns["qz"][cut]
    wz = wz / (nx*wz.sum())
    state = local()
    def tile(start, it):
        stop = min(nx, start+block)
        ix = np.arange(start-margin, stop+margin) % nx
        fields = {k: ns[v][ix,:,it] for k,v in (("u","u_bar"), ("b","b_filt"))}
        @lru_cache(None)
        def prime(name, components, orders):
            if not hasattr(state, "ops"):
                state.ops = {}
            if orders not in state.ops:
                state.ops[orders] = FinDiff(*[(i,c,n) for i,(c,n) in
                    enumerate(zip((dx,z),orders)) if n], acc=6)
            return state.ops[orders](fields[name][(slice(None),slice(None))+components])[cut,cut]
        du = np.stack(np.gradient(fields["u"],dx,z,axis=(0,1),edge_order=2),axis=-2)[cut,cut]
        db = np.stack(np.gradient(fields["b"],dx,z,axis=(0,1),edge_order=2),axis=-1)[cut,cut]
        tau = delta**2/12*np.einsum("...ki,...kj->...ij",du,du)
        phi = delta**2/12*np.einsum("...ki,...k->...i",du,db)
        for orders,m in (((2,0),1),((1,1),2),((0,2),1)):
            h = np.stack([prime("u",(i,),orders) for i in range(2)],axis=-1)
            tau += m*delta**4/288*h[..., :,None]*h[...,None,:]
            phi += m*delta**4/288*h*prime("b",(),orders)[...,None]
        shapes = sixth_order_terms(prime, delta)
        products = np.empty((2,3,3))
        for j,(name,base) in enumerate((("tau",tau),("phi",phi))):
            residual = ns[name][start:stop,cut,it]-base
            cols = np.stack([a.reshape(stop-start,len(wz),-1) for a in
                             (residual, shapes[0][j], shapes[1][j])])
            products[j] = np.einsum("ixzc,jxzc,z->ij",cols,cols,wz,optimize=False)
        prime.cache_clear()
        return products
    stats = np.zeros((2,2,3,3))
    starts = range(0,nx,block)
    with ThreadPoolExecutor(max_workers=min(workers,len(starts))) as pool:
        for group, subset in enumerate((range(split), range(split,len(times)))):
            dt = np.diff(times[list(subset)])
            weights = np.r_[dt[0], dt[:-1]+dt[1:], dt[-1]]/(2*dt.sum())
            for it,w in zip(subset,weights):
                for contribution in pool.map(tile, starts, [it]*len(starts)):
                    stats[group] += w*contribution
                if (it+1)%10 == 0 or it == subset[-1]:
                    np.savez(ns["stage_dir"]/f"products_through_{it+1:05d}.npz",
                             products=stats, split=split, last_time=times[it])
    if not np.isfinite(stats).all():
        raise ValueError("Nonfinite sixth-order products")
    return stats, split

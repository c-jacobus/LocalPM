"""Extract a random subsample of real Abacus halo positions restricted to the single dx-thick
slab that `plot_abacus_bias_convergence.py`'s Figure 2 slices at (`sl = res // 2` on mesh axis 0,
the SAME axis/index `delta_matter_true[sl]`/`matter_pred[sl]` fix) -- for overlaying the actual
bias-sample tracer positions as markers on the true/fitted field panels, per direct user request.

Reuses `abacus_bias_layer.py`'s own file list, mass cut, and unit-box-to-physical-Mpc/h position
conversion (`x_L2com` is `[-0.5,0.5]`-normalized, NOT already physical -- see that file's own
comment for the bug this caught). Does NOT touch `abacus_bias_layer.py`'s own validated
density-field code -- new, standalone extraction, since this is for VISUALIZATION only (a random
sparse subsample for legible markers, not the full catalog the bias field itself uses).

Axis convention (matches `scatter(mesh, pos, ...)`'s own column ordering, `pos[:,i]` -> mesh axis
`i`): slicing axis 0 fixes `pos[:,0]`; the 2D image's plotted VERTICAL axis is mesh axis 1
(`pos[:,1]`), HORIZONTAL axis is mesh axis 2 (`pos[:,2]`) -- `imshow(field[sl], origin="lower")`
puts array axis 1 on rows (y, vertical) and axis 2 on columns (x, horizontal).
"""
import glob
import time
from pathlib import Path

import numpy as onp
import asdf

from abacus_bias_layer import BOX_DIR, Z_LABEL, BOXSIZE, RES, MASS_MIN_HMSUN

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")


def build_slab_sample(res=RES, boxsize=BOXSIZE, z_label=Z_LABEL, mass_min_hmsun=MASS_MIN_HMSUN,
                      slab_index=None, n_sample=3000, seed=0, force=False):
    slab_index = res // 2 if slab_index is None else slab_index
    dx = boxsize / res
    lo, hi = slab_index * dx, (slab_index + 1) * dx
    out_path = CACHE_DIR / f"halo_slab_sample_res{res}_{z_label}_idx{slab_index}_n{n_sample}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["y"], d["x"], int(d["n_in_slab"])

    t0 = time.time()
    files = sorted(glob.glob(f"{BOX_DIR}/halos/{z_label}/halo_info/halo_info_*.asdf"))
    ys, xs = [], []
    n_in_slab = 0
    for fn in files:
        with asdf.open(fn, lazy_load=True) as af:
            data = af.tree["data"]
            header = af.tree["header"]
            particle_mass = float(header["ParticleMassHMsun"])
            N = onp.asarray(data["N"])
            mass = N.astype(onp.float64) * particle_mass
            pos = (onp.asarray(data["x_L2com"], dtype=onp.float64) + 0.5) * boxsize
        keep = (mass >= mass_min_hmsun) & (pos[:, 0] >= lo) & (pos[:, 0] < hi)
        n_in_slab += int(keep.sum())
        ys.append(pos[keep, 1])
        xs.append(pos[keep, 2])
    y_all = onp.concatenate(ys) if ys else onp.zeros(0)
    x_all = onp.concatenate(xs) if xs else onp.zeros(0)
    print(f"slab [{lo:.2f},{hi:.2f}) Mpc/h on axis 0: n_in_slab={n_in_slab}, "
         f"{time.time()-t0:.1f}s", flush=True)

    rng = onp.random.default_rng(seed)
    n_pick = min(n_sample, y_all.shape[0])
    idx = rng.choice(y_all.shape[0], size=n_pick, replace=False)
    y_sample, x_sample = y_all[idx], x_all[idx]

    onp.savez(out_path, y=y_sample.astype(onp.float32), x=x_sample.astype(onp.float32),
             n_in_slab=n_in_slab)
    return y_sample, x_sample, n_in_slab


if __name__ == "__main__":
    y, x, n = build_slab_sample()
    print(f"sampled {y.shape[0]} of {n} halos in the slab for overlay plotting")

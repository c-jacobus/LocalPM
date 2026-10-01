"""Generic P(k)/r(k)/T(k) comparison for any halo-collapse arm's saved final positions vs Quijote
truth. Per this project's own standing rule, the analysis/comparison mesh is ALWAYS
RES_ANALYSIS=RES_PARTICLE=512 (matching the particle count), regardless of which force-mesh
`res_pm` the arm's own DYNAMICS used -- reuses `quijote_meshres_sweep_run.py`'s own established
convention exactly (its own cached `delta_meshres*.npy` files are all (512,512,512), confirmed
directly before writing this script).
"""
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, deconvolve_full, power_and_cross
from quijote_realphase_wholebox_compare import build_quijote_true_field, BOXSIZE_SUPER, RES_PM as RES_ANALYSIS

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")


def compare(pos_path, label):
    pos = onp.load(CACHE_DIR / pos_path).astype(onp.float64)
    n_part = pos.shape[0]
    delta_model = onp.asarray(scatter_batched(jnp.asarray(pos), n_part, RES_ANALYSIS, BOXSIZE_SUPER,
                                              64, 2, batch_size=n_part // 4))
    delta_model = deconvolve_full(delta_model, BOXSIZE_SUPER, worder=2)
    delta_true = build_quijote_true_field()

    k, P_model, P_true, r, nm = power_and_cross(delta_model, delta_true, BOXSIZE_SUPER,
                                                n_bins=RES_ANALYSIS // 2)
    valid = nm > 0
    ratio = onp.where(P_true[valid] > 0, P_model[valid] / P_true[valid], onp.nan)
    T = onp.where(P_model[valid] > 0, onp.sqrt(P_true[valid] / P_model[valid]), onp.nan)
    k_v, r_v = k[valid], r[valid]

    print(f"\n=== {label} ===")
    for kmax in (0.1, 0.3, 0.5, 1.0):
        band = k_v <= kmax
        if not onp.any(band):
            continue
        dev = onp.abs(ratio[band] - 1)
        iw = onp.nanargmax(dev)
        print(f"  k<={kmax}: max|P_ratio-1|={dev[iw]:.4f} at k={k_v[band][iw]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r_v[band]):.3e}, "
             f"max|T-1|={onp.nanmax(onp.abs(T[band]-1)):.4f}")
    onp.savez(CACHE_DIR / f"{label}_pk_result.npz", k=k_v, ratio=ratio, r=r_v, T=T)
    return k_v, ratio, r_v, T


if __name__ == "__main__":
    pos_path = sys.argv[1]
    label = sys.argv[2]
    compare(pos_path, label)
    print("DONE")

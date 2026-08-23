"""Follow-up control for `lowk_deficit_production_config.py`: that script's headline "tiled vs
COMPLETE reference" comparison showed a real-looking ~6.5% P_ratio deviation at k<0.1 -- but the
figure it produced (`lowk_deficit_production_config_pk_rk.png`) shows this deviation growing
SMOOTHLY AND MONOTONICALLY with k all the way to the coarse mesh's own Nyquist (reaching 3.4x by
k~0.8), and concentrated at the TOP of the k<0.1 band rather than at k_F -- the classic signature
of a CIC/resolution-sampling mismatch (the complete reference has only 256 particles/dim vs the
tiled assembly's 512 particles/dim on the SAME analysis mesh), not the already-characterized
"missing tidal field concentrates at k_F" mechanism. The same-resolution "tiled vs OLD isolated-
crop reference" comparison (both dx=1.953125) instead gave 0.66% -- matching the ALREADY-DOCUMENTED
production number almost exactly, and showing near-perfect P_ratio=1 across the WHOLE k range in
the figure, not just at low k.

This script settles which effect (resolution mismatch vs genuine reference-completeness) actually
dominates the 6.5% number, by building ONE more control: an isolated-crop reference at the SAME
COARSE resolution as the complete reference (RES=256, matching `_crop_core()`'s convention exactly
but sourced from the ghost-decimated kernels instead of the fine ones). Comparing this against the
already-built complete reference (same resolution on both sides) isolates the PURE completeness
effect, with the resolution confound removed.

Reuses `lowk_deficit_production_config`'s already-cached complete-reference core
(`complete_reference_core_pos.npy`) and `run_no_split_lowmem` -- no new whole-box dynamics needed
here, just one cheap 256^3-particle isolated periodic evolution.
"""
import gc
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from hyppm import hyperbolic

from fast_diagnostics import power_spectrum_fast, cross_correlation_coefficient_fast
from lightcone_512_periodic_ablation import run_no_split_lowmem
from lightcone_512_tiled_extract import (
    build_and_cache_ghost_super_box_ic, RES_SUPER_GHOST, DX_GHOST, A_INI, COSMO_KWARGS,
)
from lowk_deficit_production_config import (
    LO_GHOST, HI_GHOST, RES_CORE_GHOST, NEW_CACHE_DIR, BOXSIZE_CORE,
)

CS = 1.0
N_P = 16
K_F_CORE = 2 * onp.pi / BOXSIZE_CORE          # matches `_crop_core()`'s own TAU convention exactly
TAU_CORE = float(hyperbolic.critical_damping(CS, K_F_CORE))

RES_CORE_ANALYSIS_MATCHED = RES_CORE_GHOST     # 256 -- matches both sides' own particle spacing
K_NYQ_MATCHED = onp.pi * RES_CORE_ANALYSIS_MATCHED / BOXSIZE_CORE
K_HALF_NYQ_MATCHED = K_NYQ_MATCHED / 2

ISOLATED_COARSE_PATH = NEW_CACHE_DIR / "isolated_crop_coarse_core.npz"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"


def scatter_to_mesh(pos, boxsize, res):
    from discodj.core.scatter_and_gather import scatter
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None))


def build_isolated_crop_coarse(force=False):
    if ISOLATED_COARSE_PATH.exists() and not force:
        print(f"already cached at {ISOLATED_COARSE_PATH}", flush=True)
        with onp.load(ISOLATED_COARSE_PATH) as d:
            return d["pos"]

    t0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_ghost_super_box_ic()
    lo, hi = LO_GHOST, HI_GHOST
    q_core = onp.asarray(q_grid[lo:hi, lo:hi, lo:hi, :]).copy()
    q_core[..., 0] -= lo * DX_GHOST
    q_core[..., 1] -= lo * DX_GHOST
    q_core[..., 2] -= lo * DX_GHOST
    q_core = q_core.reshape(-1, 3)
    gp_core = onp.asarray(gp_grid[lo:hi, lo:hi, lo:hi, :]).reshape(-1, 3)
    gm_core = onp.asarray(gm_grid[lo:hi, lo:hi, lo:hi, :]).reshape(-1, 3)
    del q_grid, gp_grid, gm_grid
    gc.collect()
    n_part = q_core.shape[0]
    print(f"... isolated-coarse core kernels ready, n_part={n_part}, {time.time()-t0:.1f}s",
         flush=True)
    assert n_part == RES_CORE_GHOST ** 3

    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CORE, cosmo=COSMO_KWARGS,
                    precision="double").with_timetables().cosmo

    q_j = jnp.asarray(q_core, dtype=jnp.float32)
    gp_j = jnp.asarray(gp_core, dtype=jnp.float32)
    gm_j = jnp.asarray(gm_core, dtype=jnp.float32)
    del q_core, gp_core, gm_core
    gc.collect()

    t1 = time.time()
    out = run_no_split_lowmem(cosmo, q_j, gp_j, gm_j, BOXSIZE_CORE, RES_CORE_GHOST, A_INI, 1.0,
                              N_P, cs=CS, tau=TAU_CORE, dtype_num=32, chunk_size=None,
                              check_momentum=False)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... isolated-coarse dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.savez(ISOLATED_COARSE_PATH, pos=pos.astype(onp.float32), a_final=out["a"],
             boxsize=BOXSIZE_CORE, res_pm=RES_CORE_GHOST, n_p=N_P, cs=CS, tau=TAU_CORE,
             a_ini=A_INI, t_dyn=t_dyn)
    print(f"... saved to {ISOLATED_COARSE_PATH}", flush=True)
    return pos


def main(force=False):
    t0 = time.time()
    print(f"CS={CS}, N_P={N_P}, TAU_CORE={TAU_CORE:.6e}, RES_CORE_GHOST={RES_CORE_GHOST}",
         flush=True)

    pos_isolated_coarse = build_isolated_crop_coarse(force=force)
    delta_isolated_coarse = scatter_to_mesh(pos_isolated_coarse, BOXSIZE_CORE,
                                            RES_CORE_ANALYSIS_MATCHED)
    del pos_isolated_coarse
    gc.collect()

    pos_complete = onp.load(NEW_CACHE_DIR / "complete_reference_core_pos.npy")
    delta_complete = scatter_to_mesh(pos_complete, BOXSIZE_CORE, RES_CORE_ANALYSIS_MATCHED)
    del pos_complete
    gc.collect()

    k, r, n = cross_correlation_coefficient_fast(delta_isolated_coarse, delta_complete, BOXSIZE_CORE)
    _, p_iso, _ = power_spectrum_fast(delta_isolated_coarse, BOXSIZE_CORE)
    _, p_comp, _ = power_spectrum_fast(delta_complete, BOXSIZE_CORE)
    ratio = onp.where(p_iso > 0, p_comp / p_iso, onp.nan)
    valid = (n > 0) & (k <= K_HALF_NYQ_MATCHED)
    band = valid & (k < 0.1)

    result = {
        "note": "same-resolution (RES=256, matched particle count both sides) isolated-crop vs "
               "complete-whole-box reference -- isolates the PURE completeness effect, resolution "
               "confound removed",
        "res_core_analysis": RES_CORE_ANALYSIS_MATCHED,
        "k_half_nyq": K_HALF_NYQ_MATCHED,
        "k_half_nyq_max_1mr": float(onp.nanmax(1 - r[valid])),
        "k_half_nyq_max_Pratio_dev": float(onp.nanmax(onp.abs(ratio[valid] - 1))),
        "k_band_max_1mr": float(onp.nanmax(1 - r[band])),
        "k_band_max_Pratio_dev": float(onp.nanmax(onp.abs(ratio[band] - 1))),
        "wall_time_s": time.time() - t0,
    }
    print("\nSAME-RESOLUTION isolated-crop (coarse) vs COMPLETE reference (coarse) -- "
         "pure completeness effect, resolution confound removed:", flush=True)
    print(f"  k<=k_Nyq/2={K_HALF_NYQ_MATCHED:.3f}: max(1-r)={result['k_half_nyq_max_1mr']:.4e}, "
         f"max|P_ratio-1|={result['k_half_nyq_max_Pratio_dev']:.4e}", flush=True)
    print(f"  k<0.1 (science band):        max(1-r)={result['k_band_max_1mr']:.4e}, "
         f"max|P_ratio-1|={result['k_band_max_Pratio_dev']:.4e}", flush=True)

    with open(RESULTS_DIR / "lowk_deficit_production_config_resolution_control.json", "w") as f:
        json.dump(result, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    ax = axes[0]
    v = (n > 0) & (k <= K_HALF_NYQ_MATCHED)
    ax.semilogx(k[v], 1 - r[v], "o-", ms=3)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1 - r(k)")
    ax.set_title("Phase accuracy: isolated-crop vs complete ref\n(SAME resolution, RES=256)")

    ax = axes[1]
    ax.semilogx(k[v], ratio[v], "o-", ms=3, color="tab:orange")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio(k)")
    ax.set_title("Amplitude ratio: isolated-crop vs complete ref\n(SAME resolution, RES=256)")

    outpath = RESULTS_DIR / "lowk_deficit_production_config_resolution_control.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    import sys
    main(force="--force" in sys.argv)

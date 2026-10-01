"""Fast P(k)/r(k) comparison of each root-cause ablation variant (E/D/B/C) against the periodic-
ablation reference (SAME core kernels, no chunking/buffer at all) -- uses `fast_diagnostics.py`
(vectorized `onp.bincount` binning, verified to match `hyppm.diagnostics` to machine precision)
instead of the ~7-minute-per-comparison original, since this needs to run once per ablation
variant.
"""
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from fast_diagnostics import power_spectrum_fast, cross_correlation_coefficient_fast

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "lightcone_cache_res512"
BOXSIZE = 1000.0
RES = 512
K_NYQ = onp.pi * RES / BOXSIZE
K_HALF_NYQ = K_NYQ / 2


def scatter_to_mesh(pos, boxsize=BOXSIZE, res=RES):
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None))


def load_chunk_core(npz_name, periodic=False, use_raw_final=False):
    with onp.load(CACHE_DIR / npz_name) as d:
        # pos_raw_final (added this session): the PURE a=1 snapshot, every particle at the SAME
        # final time -- fair to compare against periodic-ablation/spectral-reference (no lightcone
        # selection at all). pos_full (the original, default key) is lightcone-SELECTED: each
        # particle frozen at ITS OWN shell-crossing epoch, which for a corner-observer/whole-box
        # core chunk spans a wide range of a<1 for particles far from the observer -- comparing
        # THAT against a pure a=1 reference is apples-to-oranges, not a fair architecture test.
        if use_raw_final and "pos_raw_final" in d:
            pos_full = d["pos_raw_final"]
            crossed_full = onp.ones(pos_full.shape[0], dtype=bool)
        else:
            pos_full = d["pos_full"]
            crossed_full = d["crossed_full"]
        buf_cells = int(d["buf_cells"]) if "buf_cells" in d else None
    if periodic:
        # buf_cells=0 (res_local == the core exactly) -- positions are RAW, unwrapped periodic
        # coordinates (may exceed [0,1000) or go negative; scatter()'s own internal mod handles
        # this correctly, matching periodic_ablation's own convention). Masking to [0,1000) here
        # would be WRONG -- it would wrongly discard particles that wrapped around the periodic
        # box instead of genuinely leaving an open domain.
        assert buf_cells == 0, f"expected buf_cells=0 for a periodic variant, got {buf_cells}"
        pos_core = pos_full[crossed_full]
        print(f"  {npz_name}: {pos_full.shape[0]} total, {pos_core.shape[0]} crossed "
             f"({100*pos_core.shape[0]/pos_full.shape[0]:.2f}%) [periodic -- no spatial mask]",
             flush=True)
        return pos_core
    in_core = (
        crossed_full
        & onp.all(pos_full >= 0.0, axis=-1)
        & onp.all(pos_full < BOXSIZE, axis=-1)
    )
    n_total, n_core = pos_full.shape[0], int(in_core.sum())
    print(f"  {npz_name}: {n_total} total, {n_core} in core ({100*n_core/n_total:.2f}%)", flush=True)
    return pos_full[in_core]


def load_pos(npz_name, key="pos"):
    with onp.load(CACHE_DIR / npz_name) as d:
        return d[key]


def report(label, delta_a, delta_b, name_a, name_b):
    k, r, n = cross_correlation_coefficient_fast(delta_a, delta_b, BOXSIZE)
    _, p_a, _ = power_spectrum_fast(delta_a, BOXSIZE)
    _, p_b, _ = power_spectrum_fast(delta_b, BOXSIZE)
    ratio = onp.where(p_a > 0, p_b / p_a, onp.nan)
    valid = (n > 0) & (k <= K_HALF_NYQ)
    band = valid & (k < 0.1)
    print(f"\n{label} ({name_a} vs {name_b}):")
    print(f"  k<=k_Nyq/2={K_HALF_NYQ:.3f}: max(1-r)={onp.nanmax(1-r[valid]):.4e}, "
         f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[valid]-1)):.4e}")
    print(f"  k<0.1 (science band):        max(1-r)={onp.nanmax(1-r[band]):.4e}, "
         f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[band]-1)):.4e}")
    return k, r, ratio


def main():
    t0 = time.time()
    print("=== loading periodic-ablation reference ===", flush=True)
    pos_periodic = load_pos("periodic_ablation_res512_b100match.npz")
    delta_periodic = scatter_to_mesh(pos_periodic)
    del pos_periodic
    print(f"... {time.time()-t0:.1f}s", flush=True)

    variants = [
        ("chunk_0_0_lightcone_res512_ablation_E_periodic.npz", "E (periodic, no buffer/ghost)", True),
        ("chunk_0_0_lightcone_res512_ablation_D_nowarmstart.npz", "D (buffer, no warmstart)", False),
        ("chunk_0_0_lightcone_res512_ablation_B_fineghost.npz", "B (buffer, fine ghost)", False),
        ("chunk_0_0_lightcone_res512_ablation_C_noinflow.npz", "C (buffer, no inflow BC)", False),
        ("chunk_0_0_lightcone_res512_decoupled_b100_diag.npz", "A (production: full chunk)", False),
    ]

    for npz_name, label, is_periodic in variants:
        path = CACHE_DIR / npz_name
        if not path.exists():
            print(f"\n{label}: {npz_name} not found yet, skipping", flush=True)
            continue
        print(f"\n=== {label} (pure a=1 snapshot, use_raw_final=True) ===", flush=True)
        pos_variant = load_chunk_core(npz_name, periodic=is_periodic, use_raw_final=True)
        delta_variant = scatter_to_mesh(pos_variant)
        del pos_variant
        report(label, delta_periodic, delta_variant, "periodic-ablation", label)
        print(f"... {time.time()-t0:.1f}s total", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()

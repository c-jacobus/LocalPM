"""A1 -- |J|^(1/3) adaptive deposit, OUTPUT ONLY (dynamics untouched), plus HC3 -- the estimator-
symmetry check (CIC vs adaptive, applied identically to BOTH model and Quijote-truth particles,
per section 0.3's standing rule: for a matter-field target the estimator is part of the
MEASUREMENT and must be applied identically on both sides).

Uses the already-cached z=0 positions: `halo_model_positions_run.py`'s model positions and
Quijote's own real `disp_z0.0.npy` -- no new dynamics needed for this arm.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from deformation import wrap_pm, deformation_tensor, invariants_from_F, softened_cbrt_absJ
from adaptive_deposit import compute_sigma_p, adaptive_deposit, EJ_DEFAULT
from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, deconvolve_full, power_and_cross
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
DX_PART = BOXSIZE_SUPER / RES_PARTICLE
SIGMA_MIN = DX_PART  # "one analysis cell" -- analysis mesh matches native particle resolution


def build_q_flat():
    idx = onp.arange(RES_PARTICLE) * DX_PART
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    return onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3).astype(onp.float32)


def compute_sigma_p_field(x_flat, q_flat, S):
    """Returns (sigma_p (N,), frac_hitting_cap)."""
    res = RES_PARTICLE
    x_grid = jnp.asarray(x_flat.reshape(res, res, res, 3))
    q_grid = jnp.asarray(q_flat.reshape(res, res, res, 3))
    psi = wrap_pm(x_grid - q_grid, BOXSIZE_SUPER)
    F = deformation_tensor(psi, DX_PART, BOXSIZE_SUPER)
    _, _, _, J = invariants_from_F(F)
    sigma_p = compute_sigma_p(J, DX_PART, S=S, sigma_min=SIGMA_MIN)
    hi = (S / 4.0) * DX_PART
    frac_cap = float(jnp.mean(sigma_p >= hi - 1e-9))
    frac_floor = float(jnp.mean(sigma_p <= SIGMA_MIN + 1e-9))
    return onp.asarray(sigma_p).reshape(-1), frac_cap, frac_floor


def adaptive_density(x_flat, sigma_p_flat, res, boxsize, S, chunk=2_000_000):
    """Chunked adaptive deposit over all particles (avoids a single (N,3)x S^3 combined intent --
    processes in batches, accumulating onto a persistent mesh, matching this project's own
    established `scatter_batched` chunking convention)."""
    n = x_flat.shape[0]
    mesh = jnp.zeros((res, res, res), dtype=jnp.float64)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        xb = jnp.asarray(x_flat[lo:hi], dtype=jnp.float64)
        sb = jnp.asarray(sigma_p_flat[lo:hi], dtype=jnp.float64)
        mesh = mesh + adaptive_deposit(xb, sb, 1.0, res, boxsize, S=S)
    rho_bar = n / (res ** 3)
    return onp.asarray(mesh / rho_bar - 1.0)


def main():
    t0 = time.time()
    q_flat = build_q_flat()

    print("=== loading z=0 positions (model, truth) ===", flush=True)
    x_model = onp.load(CACHE_DIR / "model_pos_respm1024.npy")
    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_true = ((q_flat.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3) + disp_true)
             % BOXSIZE_SUPER).reshape(-1, 3).astype(onp.float32)
    del disp_true

    for S in (4, 6):
        print(f"\n=== S={S} ===", flush=True)
        sigma_p_model, frac_cap_m, frac_floor_m = compute_sigma_p_field(x_model, q_flat, S)
        sigma_p_true, frac_cap_t, frac_floor_t = compute_sigma_p_field(x_true, q_flat, S)
        print(f"  model:  frac hitting S/4 cap = {frac_cap_m:.4f}, frac at sigma_min floor = "
             f"{frac_floor_m:.4f}, mean(sigma_p)/dx_part = {onp.mean(sigma_p_model)/DX_PART:.4f}",
             flush=True)
        print(f"  truth:  frac hitting S/4 cap = {frac_cap_t:.4f}, frac at sigma_min floor = "
             f"{frac_floor_t:.4f}, mean(sigma_p)/dx_part = {onp.mean(sigma_p_true)/DX_PART:.4f}",
             flush=True)

        t1 = time.time()
        delta_model_adaptive = adaptive_density(x_model, sigma_p_model, RES_PARTICLE,
                                                BOXSIZE_SUPER, S)
        delta_true_adaptive = adaptive_density(x_true, sigma_p_true, RES_PARTICLE, BOXSIZE_SUPER, S)
        print(f"  adaptive deposit both sides: {time.time()-t1:.1f}s", flush=True)

        # HC3: (a) CIC on both sides [already the established baseline elsewhere]; (b) adaptive on
        # both sides [computed here] -- compare P_ratio/r(k) under each, SAME estimator both sides.
        k, Pa, Pb, r, nm = power_and_cross(delta_model_adaptive.astype(onp.float64),
                                          delta_true_adaptive.astype(onp.float64),
                                          BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        valid = nm > 0
        for kmax in (0.1, 0.5, 1.0):
            band = valid & (k <= kmax)
            dev = onp.abs(ratio[band] - 1)
            iw = onp.nanargmax(dev)
            print(f"  [S={S}, adaptive-both-sides] k<={kmax}: max|P_ratio-1|={dev[iw]:.4f} at "
                 f"k={k[band][iw]:.4f}, max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)

        onp.savez(CACHE_DIR / f"a1_hc3_S{S}.npz", k=k[valid], ratio=ratio[valid], r=r[valid],
                 delta_model=delta_model_adaptive.astype(onp.float32),
                 delta_true=delta_true_adaptive.astype(onp.float32))

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

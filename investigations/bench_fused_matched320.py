"""Companion to `bench_fused_vs_production.py`: that script's own RES_PM=512 attempt OOMs (the
fused driver needs MORE peak memory than the driver it's meant to speed up -- see its own module
docstring's finding). Before writing that off as simply "doesn't work at scale," check whether the
fusion delivers ANY speedup at a smaller scale where BOTH drivers comfortably fit -- RES=RES_PM=320
matched (already confirmed to work for `run_no_split_production` in the max-box-size survey,
11.94s warm).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import forcesplit, hyperbolic

from run_no_split_production import run_no_split_production
from run_no_split_fused import run_no_split_fused

RES = RES_PM = 320
BOXSIZE = 1000.0
Z_INIT, N_P, SEED = 49.0, 6, 0
A_INI, A_END = 1.0 / (1.0 + Z_INIT), 1.0
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    gpm, gim = forcesplit.extract_kernels(dj._lpt.psi)
    gpm_np = onp.asarray(gpm, dtype=onp.float64).reshape(-1, 3)
    gim_np = onp.asarray(gim, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    q, gp, gm = jnp.asarray(q_np), jnp.asarray(gpm_np), jnp.asarray(gim_np)
    chunk_size = n_part_tot // 64
    print(f"n_part_tot={n_part_tot}, chunk_size={chunk_size}")

    t0 = time.time()
    o1 = run_no_split_production(cosmo, q, gp, gm, BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                                 apply_correction=True, check_momentum=True, chunk_size=chunk_size)
    jax.block_until_ready(o1["pos"]); t_cold_p = time.time() - t0
    t0 = time.time()
    o1w = run_no_split_production(cosmo, q, gp, gm, BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                                  apply_correction=True, check_momentum=False, chunk_size=chunk_size)
    jax.block_until_ready(o1w["pos"]); t_warm_p = time.time() - t0
    print(f"production: cold={t_cold_p:.2f}s warm={t_warm_p:.2f}s")

    t0 = time.time()
    o2 = run_no_split_fused(cosmo, q, gp, gm, BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                            apply_correction=True, check_momentum=True, chunk_size=chunk_size)
    jax.block_until_ready(o2["pos"]); t_cold_f = time.time() - t0
    t0 = time.time()
    o2w = run_no_split_fused(cosmo, q, gp, gm, BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                             apply_correction=True, check_momentum=False, chunk_size=chunk_size)
    jax.block_until_ready(o2w["pos"]); t_warm_f = time.time() - t0
    print(f"fused:      cold={t_cold_f:.2f}s warm={t_warm_f:.2f}s")

    rel = float(jnp.linalg.norm(o2w["pos"] - o1w["pos"]) / jnp.linalg.norm(o1w["pos"]))
    print(f"rel diff (should be ~0): {rel:.3e}")
    assert rel < 1e-11
    print(f"warm speedup: {t_warm_p / t_warm_f:.3f}x")


if __name__ == "__main__":
    main()

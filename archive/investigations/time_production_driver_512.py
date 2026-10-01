"""How long does the combined production driver (jit + refit composite correction, CFL mult=1)
actually take for the 512^3 Gpc-volume config used in `run_gpc_volume_v4.py`
(RES=256 particles/RES_PM=512 mesh/BOXSIZE=1000/N_p=6), separating one-time jax.jit COMPILE cost
from the pure post-compile EXECUTION time -- per the user's own explicit question. Calls the
SAME config twice: the first call compiles+executes (cold); the second hits `_build_jitted_loop`'s
own `functools.lru_cache` (same res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, c0, c1, c2, chunk_size -- all
identical), so the second call's `jitted_loop(x0, pi0)` runs the ALREADY-COMPILED XLA program --
its wall time is pure execution, with zero compilation in it.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import forcesplit, hyperbolic

from run_no_split_production import run_no_split_production

RES = 256
BOXSIZE = 1000.0
RES_PM = 512
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def main():
    print(f"=== Building IC (RES={RES}, matches run_gpc_volume_v4.py's own config) ===")
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini_np = onp.asarray(grad_phi_ini_mesh, dtype=onp.float64).reshape(-1, 3)
    grad_inv_mu2_np = onp.asarray(grad_inv_mu2_mesh, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    print(f"    ... {time.time()-t0:.2f}s, n_part_tot={n_part_tot}")

    q = jnp.asarray(q_np, dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(grad_phi_ini_np, dtype=jnp.float64)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_np, dtype=jnp.float64)
    chunk_size = n_part_tot // 64

    print("\n=== Call 1: COLD (compile + execute) ===")
    t0 = time.time()
    out1 = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                   A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                   check_momentum=True, chunk_size=chunk_size)
    jax.block_until_ready(out1["pos"])
    t_cold = time.time() - t0
    print(f"    compile + execute: {t_cold:.2f}s")

    print("\n=== Call 2: WARM (same static config -> lru_cache hit -> pure execution, "
         "NO compilation) ===")
    t0 = time.time()
    out2 = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                   A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                   check_momentum=False, chunk_size=chunk_size)
    jax.block_until_ready(out2["pos"])
    t_warm = time.time() - t0
    print(f"    execute only (excludes compile): {t_warm:.2f}s")

    rel = float(jnp.linalg.norm(out2["pos"] - out1["pos"]) / jnp.linalg.norm(out1["pos"]))
    print(f"\n    rel diff between the two calls (should be ~0, same config/ICs): {rel:.3e}")
    print(f"\n=== Summary ===")
    print(f"  Cold (compile+execute): {t_cold:.2f}s")
    print(f"  Warm (execute only, i.e. NOT including compile time): {t_warm:.2f}s")
    print(f"  Implied one-time compile cost: {t_cold - t_warm:.2f}s")
    print(f"  Speedup of warm vs cold: {t_cold/t_warm:.2f}x")


if __name__ == "__main__":
    main()

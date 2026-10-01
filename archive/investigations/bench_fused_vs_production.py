"""Does the fused scatter/gather (compute CIC weights once, reuse for scatter + a single 3-channel
gather instead of 3 separate ones) actually speed up `run_no_split_production` at real production
scale? RES=256/RES_PM=512/BOXSIZE=1000, the same config used throughout this session's speed work.
Cold/warm split (warm = pure execution, excludes the one-time jax.jit compile), same convention as
`time_production_driver_512.py`.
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
    print(f"=== Building IC (RES={RES}, RES_PM={RES_PM}) ===")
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
    print(f"    n_part_tot={n_part_tot}")

    q = jnp.asarray(q_np, dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(grad_phi_ini_np, dtype=jnp.float64)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_np, dtype=jnp.float64)
    chunk_size = n_part_tot // 64

    print("\n=== run_no_split_production (existing, 1 scatter + 3 separate gathers/step) ===")
    t0 = time.time()
    out1 = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                   A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                   check_momentum=True, chunk_size=chunk_size)
    jax.block_until_ready(out1["pos"])
    t_cold_prod = time.time() - t0
    t0 = time.time()
    out1w = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                    A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                    check_momentum=False, chunk_size=chunk_size)
    jax.block_until_ready(out1w["pos"])
    t_warm_prod = time.time() - t0
    print(f"  cold={t_cold_prod:.2f}s  warm={t_warm_prod:.2f}s")

    print("\n=== run_no_split_fused (compute-weights-once + fused 3-channel gather) ===")
    t0 = time.time()
    out2 = run_no_split_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                              A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                              check_momentum=True, chunk_size=chunk_size)
    jax.block_until_ready(out2["pos"])
    t_cold_fused = time.time() - t0
    t0 = time.time()
    out2w = run_no_split_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                               A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                               check_momentum=False, chunk_size=chunk_size)
    jax.block_until_ready(out2w["pos"])
    t_warm_fused = time.time() - t0
    print(f"  cold={t_cold_fused:.2f}s  warm={t_warm_fused:.2f}s")

    rel = float(jnp.linalg.norm(out2w["pos"] - out1w["pos"]) / jnp.linalg.norm(out1w["pos"]))
    print(f"\n  rel diff between the two drivers' outputs (should be ~0): {rel:.3e}")
    assert rel < 1e-11, "Fused driver output diverges from production driver at production scale!"

    print(f"\n=== Summary ===")
    print(f"  production:  cold={t_cold_prod:.2f}s  warm={t_warm_prod:.2f}s")
    print(f"  fused:       cold={t_cold_fused:.2f}s  warm={t_warm_fused:.2f}s")
    print(f"  warm speedup: {t_warm_prod/t_warm_fused:.3f}x")


if __name__ == "__main__":
    main()

"""End-to-end benchmark of the hoisted-zero-mode `field_subcycle` fix (+ `unroll` sweep) at
production scale (RES=256/RES_PM=512/BOXSIZE=1000/N_p=6), against a FRESH same-day/same-node
measurement of `run_no_split_production` (not just the old RESULTS.md 69.18s number -- run both
in the same process/session for a fair head-to-head, per the task's own instruction to be explicit
about which baseline is used and why: node/GPU/JAX-version variation across sessions is a real
confound this project has hit before, e.g. the Pallas-gather correction's own ablation absolute
totals differing ~17% from the driver's own despite consistent attribution).

Correctness (exact regression, `rel<1e-12`) is checked FIRST, before any speed number is trusted,
by `run_no_split_field_subcycle_fast.py`'s own `__main__` block (already run separately at small
scale) -- this script assumes that already passed and focuses on production-scale timing.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import forcesplit, hyperbolic

from run_no_split_production import run_no_split_production
from run_no_split_field_subcycle_fast import run_no_split_field_subcycle_fast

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


def build_ic():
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
    return cosmo, q, grad_phi_ini, grad_inv_mu2, n_part_tot


def time_call(fn, *args, **kwargs):
    t0 = time.time()
    out = fn(*args, **kwargs)
    jax.block_until_ready(out["pos"])
    return out, time.time() - t0


def main():
    cosmo, q, grad_phi_ini, grad_inv_mu2, n_part_tot = build_ic()
    chunk_size = n_part_tot // 64

    print("\n=== run_no_split_production (baseline, fresh measurement THIS session/node) ===")
    out_prod_cold, t_cold_prod = time_call(run_no_split_production, cosmo, q, grad_phi_ini, grad_inv_mu2,
                                           BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                                           apply_correction=True, check_momentum=True, chunk_size=chunk_size)
    out_prod_warm, t_warm_prod = time_call(run_no_split_production, cosmo, q, grad_phi_ini, grad_inv_mu2,
                                           BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                                           apply_correction=True, check_momentum=False, chunk_size=chunk_size)
    print(f"  cold={t_cold_prod:.2f}s  warm={t_warm_prod:.2f}s")

    results = {}
    for unroll in (1, 2, 4, 8, 16):
        print(f"\n=== run_no_split_field_subcycle_fast, unroll={unroll} ===")
        out_cold, t_cold = time_call(run_no_split_field_subcycle_fast, cosmo, q, grad_phi_ini, grad_inv_mu2,
                                     BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                                     apply_correction=True, check_momentum=True, chunk_size=chunk_size,
                                     unroll=unroll)
        out_warm, t_warm = time_call(run_no_split_field_subcycle_fast, cosmo, q, grad_phi_ini, grad_inv_mu2,
                                     BOXSIZE, RES_PM, A_INI, A_END, N_P, cs=CS, tau=TAU,
                                     apply_correction=True, check_momentum=False, chunk_size=chunk_size,
                                     unroll=unroll)
        rel = float(jnp.linalg.norm(out_warm["pos"] - out_prod_warm["pos"]) / jnp.linalg.norm(out_prod_warm["pos"]))
        print(f"  cold={t_cold:.2f}s  warm={t_warm:.2f}s  rel_diff_vs_production={rel:.3e}")
        results[unroll] = (t_cold, t_warm, rel)

    print(f"\n=== Summary (RES={RES}/RES_PM={RES_PM}/BOXSIZE={BOXSIZE}, N_p={N_P}) ===")
    print(f"  run_no_split_production (fresh baseline):  cold={t_cold_prod:.2f}s  warm={t_warm_prod:.2f}s")
    for unroll, (t_cold, t_warm, rel) in results.items():
        print(f"  field_subcycle_fast unroll={unroll:2d}:            cold={t_cold:.2f}s  warm={t_warm:.2f}s  "
             f"speedup={t_warm_prod/t_warm:.3f}x  rel_diff={rel:.2e}")


if __name__ == "__main__":
    main()

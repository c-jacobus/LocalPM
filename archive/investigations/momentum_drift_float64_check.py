"""Session-2, third follow-up critique, priority #6: 'one float64 run at reduced resolution. If
the drift falls to ~1e-13, it's atomic-scatter roundoff exactly as you suspect, and the item
closes. If it stays at 1e-5 in float64, something algorithmic is wrong.' One run, then stop.

Small toy config (res=64, boxsize=200 Mpc/h -- this project's own established toy-test scale),
plain CIC (`use_cic=True`, matching the CIC-control driver that already showed the ~1e-5 drift at
production scale/float32), N_P=16 (matching production), run at BOTH dtype_num=32 and dtype_num=64.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from run_no_split_adaptive_softening import run_no_split_adaptive_softening

RES = 64
BOXSIZE = 200.0
N_P = 16
CS = 1.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
COSMO_KWARGS = dict(Omega_c=0.25, Omega_b=0.05, h=0.7, n_s=0.965, sigma8=0.81)


def build_ic(seed=0):
    dj = (DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
         .with_timetables()
         .with_linear_ps(transfer_function="Eisenstein-Hu")
         .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=True)
         .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    q = onp.asarray(dj.q).reshape(-1, 3)
    gp = onp.asarray(dj._lpt.psi["psi_1"]).reshape(-1, 3)
    return dj.cosmo, q, gp


def run_and_report(cosmo, q, gp, dtype_num, zero_nyquist=False):
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE))
    q_j = jnp.asarray(q, dtype=jnp.float64 if dtype_num == 64 else jnp.float32)
    gp_j = jnp.asarray(gp, dtype=jnp.float64 if dtype_num == 64 else jnp.float32)
    t0 = time.time()
    out = run_no_split_adaptive_softening(
        cosmo, q_j, gp_j, jnp.asarray(0.0), BOXSIZE, RES, A_INI, A_END, N_P,
        res_particle=RES, S=4, cs=CS, tau=tau, dtype_num=dtype_num, check_momentum=True,
        deposit_chunk=RES ** 3, use_cic=True, zero_nyquist=zero_nyquist)
    print(f"  [dtype{dtype_num}, zero_nyquist={zero_nyquist}] done in {time.time()-t0:.1f}s",
         flush=True)
    return out


if __name__ == "__main__":
    cosmo, q, gp = build_ic()
    print(f"=== momentum drift, float32 vs float64, res={RES}, boxsize={BOXSIZE}, N_P={N_P} ===\n")
    print("--- dtype_num=32 ---", flush=True)
    run_and_report(cosmo, q, gp, 32)
    print("\n--- dtype_num=64 ---", flush=True)
    run_and_report(cosmo, q, gp, 64)
    print("\n--- dtype_num=32, zero_nyquist=True (Session-2 4th follow-up critique's own proposed"
         " exact mechanism) ---", flush=True)
    run_and_report(cosmo, q, gp, 32, zero_nyquist=True)
    print("\nDONE", flush=True)

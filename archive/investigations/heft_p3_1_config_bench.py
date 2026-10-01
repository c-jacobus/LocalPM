"""Feasibility benchmark before committing to a new (RES, BOXSIZE) for the P3.1 work.

Reports the three things that decide whether a configuration is usable:
  1. The PHYSICAL regime -- k range, and RMS displacement in CELLS. The whole reason to change
     resolution is that at the default config displacement is 0.333 cells, so advection does no
     work and a Lagrangian (2LPT) initializer cannot be meaningfully tested.
  2. The COST -- CFL substep count and measured wall time for one forward and one gradient
     evaluation. This architecture's substep count is `cs*Delta_eta/dx` with `Delta_eta` set by
     COSMOLOGY (~8270 Mpc/h), not by box size, so it scales as `1/dx` no matter how small the box
     is. Combined with `res^3` cells, field-solve work scales as `res^3/dx`.
  3. Whether it runs at all (memory).

Configure via HEFT_RES / HEFT_BOXSIZE.
"""
import os
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import driver, hyperbolic
from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import (RES, BOXSIZE, N_BULLFROG_STEPS, WORDER, CS, build_q_grid,
                               make_forward, make_loglik)
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.run_no_split_jitted import run_no_split_jitted, freeze_schedule
from hyppm.ic.local_2lpt import fft_2lpt

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


def main():
    dx = BOXSIZE / RES
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    print(f"=== config benchmark: RES={RES}, BOXSIZE={BOXSIZE} Mpc/h, dx={dx:.4f} Mpc/h ===",
          flush=True)
    print(f"  k_F   = {k_f:.4f} h/Mpc", flush=True)
    print(f"  k_Nyq = {k_nyq:.4f} h/Mpc", flush=True)
    print(f"  cells = {RES**3:,}   rfft modes = {RES*RES*(RES//2+1):,}", flush=True)

    cosmo = hc.build_cosmo()
    sched = freeze_schedule(cosmo, BOXSIZE, RES, hc.A_INI, hc.A_END, N_BULLFROG_STEPS, cs=CS,
                            safety=0.9)
    m_tot = sum(sched["m_n"])
    print(f"  CFL substeps: per step {sched['m_n']}, TOTAL {m_tot:,}", flush=True)
    print(f"  field-solve cell-updates per forward eval ~ {m_tot * RES**3:.3e}", flush=True)

    q_grid = build_q_grid(RES, BOXSIZE)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)

    print("\n--- forward eval (includes one-time compile) ---", flush=True)
    t0 = time.time()
    d_target = jax.block_until_ready(forward(s_true))
    t_cold = time.time() - t0
    t0 = time.time()
    d2 = jax.block_until_ready(forward(s_true))
    t_warm = time.time() - t0
    print(f"  cold {t_cold:.2f}s   warm {t_warm:.2f}s", flush=True)

    # displacement: the quantity that decides whether advection matters
    tau = float(hyperbolic.critical_damping(CS, 2 * k_f))
    delta_L = jnp.fft.irfftn(s_true, s=(RES, RES, RES))
    psi1, _ = fft_2lpt(delta_L, BOXSIZE)
    out = run_no_split_jitted(cosmo, q_grid.reshape(-1, 3), psi1.reshape(-1, 3), 0.0, BOXSIZE, RES,
                              hc.A_INI, hc.A_END, N_BULLFROG_STEPS, cs=CS, tau=tau, dtype_num=64,
                              worder=WORDER, check_momentum=False)
    disp = onp.asarray(out["pos"] - q_grid.reshape(-1, 3))
    disp = disp - BOXSIZE * onp.round(disp / BOXSIZE)
    rms = float(onp.sqrt((disp ** 2).sum(axis=1).mean()))
    print(f"\n  RMS displacement = {rms:.4f} Mpc/h = {rms/dx:.3f} CELLS", flush=True)
    print(f"  (default config gives 0.333 cells -- advection does no work there)", flush=True)

    noise_var = float(jnp.var(d_target)) * 1e-1 + 1e-12
    ll = make_loglik(forward, d_target, noise_var)

    def U(x):
        return -(lpw(x) + ll(x2s(x)))

    vg = jax.value_and_grad(U)
    x0 = s2x(draw(onp.random.default_rng(5)))
    print("\n--- gradient eval ---", flush=True)
    t0 = time.time()
    v, g = vg(x0)
    jax.block_until_ready(g)
    t_gcold = time.time() - t0
    t0 = time.time()
    v, g = vg(x0)
    jax.block_until_ready(g)
    t_gwarm = time.time() - t0
    print(f"  cold {t_gcold:.2f}s   warm {t_gwarm:.2f}s   (-lnP={float(v):.6e})", flush=True)

    print(f"\n--- projected cost ---", flush=True)
    print(f"  L-BFGS iteration (~2 grad evals + line search) ~ {2.5*t_gwarm:.1f}s", flush=True)
    for n in (120, 400):
        print(f"  {n}-iteration run ~ {2.5*t_gwarm*n/60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

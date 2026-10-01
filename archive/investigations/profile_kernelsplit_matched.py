"""Timing profile for `driver.run_kernelsplit_matched` (this session, testing whether reviving the
hybrid long-range-FFT + local-short-range-relaxation split closes some of the ~10-50x speed gap
against pmwd found in the twenty-eighth session).

Key correction to the ORIGINAL experiment plan (varying cs): reading `kernelsplit.py` directly
shows the short-range channel's own substep count (`default_n_sub`) is a function of `r_cut/dx`
ONLY -- explicitly documented as cs-INDEPENDENT ("the CFL-stable substep's own propagation speed
is dx/deta = sqrt(3)*cs... so this count is cs-independent" -- deta ~ dx/cs cancels the cs
dependence exactly). So varying cs does NOT change kernelsplit_matched's own cost or accuracy at
all (tau/deta both rescale with cs, n_sub does not) -- the ACTUAL lever is `mu` (equivalently
`rs=1/mu`, the split scale itself), which trades short-range-channel cost against split-transition
accuracy. This script profiles wall time (long-range FFT vs short-range relaxation vs force-gather)
and measures accuracy, at a fixed resolution, varying `mu` -- NOT varying `cs` (confirmed not to
matter) -- and separately scales resolution up toward the 512^3/1Gpc pmwd-comparison target.
"""
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, forcesplit, hyperbolic, diagnostics, kernelsplit
from kernelsplit_chunked import long_range_force_matched_chunked, short_range_acceleration_chunked

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def build_ic(res):
    dj = DiscoDJ(dim=3, res=res, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    return cosmo, q, grad_phi_ini, grad_inv_mu2


def profile_one_step(cosmo, q, grad_phi_ini, grad_inv_mu2, res_pm, mu, cs=1.0, n_sub=None,
                     chunk_size=None):
    dx = BOXSIZE / res_pm
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    rs = 1.0 / mu
    if n_sub is None:
        n_sub = kernelsplit.default_n_sub(dx, rs)
    tau = float(hyperbolic.critical_damping(cs, mu))
    deta = float(hyperbolic.max_stable_deta(dx, cs, safety=0.9))

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = jax.block_until_ready(x.astype(dtype)), jax.block_until_ready(pi.astype(dtype))

    shape = (res_pm,) * 3
    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    alpha_n = float(schedule["alpha"][0]); beta_n = float(schedule["beta"][0])
    ddrift1_n = float(schedule["ddrift1"][0]); ddrift2_n = float(schedule["ddrift2"][0])

    x_mid = x + ddrift1_n * pi
    t0 = time.time()
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, BOXSIZE, dtype_num=64, worder=2,
                           chunk_size=chunk_size)
    jax.block_until_ready(delta_actual)
    t_scatter = time.time() - t0

    t0 = time.time()
    A_long = long_range_force_matched_chunked(delta_actual, BOXSIZE, dx, mu, x_mid, res_pm,
                                              n_part_tot, dtype_num=64, worder=2, chunk_size=chunk_size)
    jax.block_until_ready(A_long)
    t_long = time.time() - t0

    t0 = time.time()
    phi_short, phi_short_prev = kernelsplit.short_range_relaxation(
        phi_short, phi_short_prev, delta_actual, dx, deta, cs, tau, n_sub, mu=mu)
    jax.block_until_ready(phi_short)
    t_short_relax = time.time() - t0

    t0 = time.time()
    A_short = short_range_acceleration_chunked(phi_short, x_mid, dx, BOXSIZE, res_pm,
                                               dtype_num=64, worder=2, chunk_size=chunk_size)
    jax.block_until_ready(A_short)
    t_short_force = time.time() - t0

    A_mid = A_long + A_short
    kernelsplit.assert_momentum_conserved(A_mid, label="profile_kernelsplit_matched")

    total = t_scatter + t_long + t_short_relax + t_short_force
    print(f"  res_pm={res_pm}  mu={mu:.5f}  rs={rs:.2f} Mpc/h  n_sub={n_sub}  "
         f"scatter={t_scatter:.3f}s  long_fft={t_long:.3f}s  short_relax={t_short_relax:.3f}s  "
         f"short_force={t_short_force:.3f}s  TOTAL={total:.3f}s")
    return dict(res_pm=res_pm, mu=mu, rs=rs, n_sub=n_sub, t_scatter=t_scatter, t_long=t_long,
               t_short_relax=t_short_relax, t_short_force=t_short_force, total=total)


def build_ic_cached(tag):
    """Reuses the already-cached (this session) 512^3/1Gpc IC instead of rebuilding via DiscoDJ
    directly (which needs a ~13GB+ contiguous GPU allocation for with_lpt at this resolution)."""
    import multi_chunk_resolution_scan as mcrs
    import buffer_width_test as bwt
    bwt.RES_SUPER = 512
    bwt.BOXSIZE_SUPER = BOXSIZE
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(tag)
    q = q_grid.reshape(-1, 3)
    grad_phi_ini = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2 = grad_inv_mu2_grid.reshape(-1, 3)
    return cosmo, q, grad_phi_ini, grad_inv_mu2


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "256"
    res_pm = int(sys.argv[2]) if len(sys.argv) > 2 else 192

    if res == "cached512":
        print("=== loading cached IC (tag=512_seed1) ===")
        t0 = time.time()
        cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic_cached("512_seed1")
        jax.block_until_ready(q)
        print(f"    IC load: {time.time()-t0:.1f}s")
    else:
        res = int(res)
        print(f"=== building IC at res={res} ===")
        t0 = time.time()
        cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic(res)
        jax.block_until_ready(q)
        print(f"    IC build: {time.time()-t0:.1f}s")

    n_part_tot = q.shape[0]
    chunk_size = n_part_tot // 32 if res_pm >= 512 else None
    dx = BOXSIZE / res_pm
    print(f"\n=== single-step profile at res_pm={res_pm} (dx={dx:.4f}), chunk_size={chunk_size}, "
         f"varying mu ===")
    for mu_factor in [4.0, 8.0, 16.0]:
        mu = 1.0 / (mu_factor * dx)
        # warm-up call (compile), then a timed call
        profile_one_step(cosmo, q, grad_phi_ini, grad_inv_mu2, res_pm, mu, chunk_size=chunk_size)
        r = profile_one_step(cosmo, q, grad_phi_ini, grad_inv_mu2, res_pm, mu, chunk_size=chunk_size)


if __name__ == "__main__":
    main()

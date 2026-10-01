"""Why did the isolated 5.2x fused-gather microbenchmark win vanish (0.996x, noise) once wired
into the full `run_no_split_production` driver at RES=256/RES_PM=512? Ablation, not assertion:
build 4 variants of the SAME jitted per-step loop (baseline, no-gather, no-scatter,
no-field_subcycle -- each replacing ONE piece with a near-zero-cost stand-in of the SAME output
shape, keeping the rest of the graph, schedule, and jit-compilation identical) and compare warm
wall time. `baseline - no_X` estimates X's actual marginal cost INSIDE the real fused/scheduled
graph -- which is not necessarily the same as X's cost measured in isolation, since XLA can
overlap/hide cheap ops behind expensive ones once they're compiled together.

Uses DISCO-DJ's own `scatter`/`gather` throughout (matching `run_no_split_production.py` exactly)
-- this profiles the EXISTING production driver's own cost structure, to explain why swapping in
a faster gather (`run_no_split_pallas_fused.py`) didn't move the total.
"""
import functools
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import apply_laplacian, gradient

from composite_ratio_refit_general import refit_composite_ratio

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


@functools.lru_cache(maxsize=32)
def _build_loop(mode, res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, c0, c1, c2, chunk_size):
    """mode in {'baseline', 'no_gather', 'no_scatter', 'no_subcycle'}"""
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3

    def do_scatter(mesh0, x):
        if mode == "no_scatter":
            # same output shape/dtype, near-zero cost (no atomic/weight work at all)
            return jnp.zeros(shape, dtype=dtype) + jnp.sum(x) * 0.0
        return scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                       chunk_size=chunk_size)

    def do_subcycle(phi, phi_prev, delta_actual, deta, m):
        if mode == "no_subcycle":
            # pass through unchanged, but keep a data dependency so XLA can't prove delta_actual
            # is dead and prune the (still-executed) scatter that produced it away entirely
            eps = jnp.sum(delta_actual) * 0.0
            return phi + eps, phi_prev + eps
        return driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta, cs, tau, m)

    def do_gather3(acc_grid, x_mid):
        if mode == "no_gather":
            return jnp.zeros((n_part_tot, 3), dtype=dtype) + jnp.sum(acc_grid) * 0.0
        return jnp.stack([gather(acc_grid[..., ax], x_mid, n_part_tot=n_part_tot, res=res_pm,
                                 boxsize=boxsize, dtype_num=dtype_num, worder=worder,
                                 chunk_size=chunk_size) for ax in range(3)], axis=-1)

    def corrected_acceleration(phi, delta_res, x_mid):
        Ls = apply_laplacian(delta_res, dx)
        phi_corrected = c0 * phi + c1 * delta_res + c2 * Ls
        acc_grid = jnp.stack([-gradient(phi_corrected, dx, axis=ax) for ax in range(3)], axis=-1)
        return do_gather3(acc_grid, x_mid)

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = do_scatter(mesh0, x)
        phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        phi_prev = phi
        A_mid_first = None
        for n in range(n_bullfrog_steps):
            x_mid = x + ddrift1s[n] * pi
            mesh0 = jnp.zeros(shape, dtype=dtype)
            delta_actual = do_scatter(mesh0, x_mid)
            phi, phi_prev = do_subcycle(phi, phi_prev, delta_actual, deta_n[n], m_n[n])
            A_mid = corrected_acceleration(phi, delta_actual, x_mid)
            if n == 0:
                A_mid_first = A_mid
            pi1 = alphas[n] * pi + betas[n] * A_mid
            x1 = x_mid + ddrift2s[n] * pi1
            x, pi = x1, pi1
        return x, pi, A_mid_first

    return jax.jit(full_loop)


def run_variant(mode, cosmo, q, grad_phi_ini, grad_inv_mu2, chunk_size):
    dx = BOXSIZE / RES_PM
    dtype = jnp.float64
    n_part_tot = int(q.shape[0])

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    deta_n = tuple(float(d) for d in deta_n)
    m_n = tuple(int(m) for m in m_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])

    c = refit_composite_ratio(RES_PM, BOXSIZE)
    c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])

    loop = _build_loop(mode, RES_PM, BOXSIZE, n_part_tot, N_P, dx, CS, TAU, 64, 2, m_n, deta_n,
                       alphas, betas, ddrift1s, ddrift2s, c0, c1, c2, chunk_size)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    t0 = time.time()
    x, pi, A = loop(x0, pi0)
    jax.block_until_ready((x, pi, A))
    t_cold = time.time() - t0

    times = []
    for _ in range(2):
        t0 = time.time()
        x, pi, A = loop(x0, pi0)
        jax.block_until_ready((x, pi, A))
        times.append(time.time() - t0)
    t_warm = min(times)
    return t_cold, t_warm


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

    results = {}
    for mode in ("baseline", "no_gather", "no_scatter", "no_subcycle"):
        print(f"\n=== mode={mode} ===")
        t_cold, t_warm = run_variant(mode, cosmo, q, grad_phi_ini, grad_inv_mu2, chunk_size)
        print(f"  cold={t_cold:.2f}s  warm={t_warm:.2f}s")
        results[mode] = (t_cold, t_warm)

    print("\n=== Summary (warm times) ===")
    base = results["baseline"][1]
    for mode in ("baseline", "no_gather", "no_scatter", "no_subcycle"):
        t = results[mode][1]
        delta = base - t
        print(f"  {mode:14s}: warm={t:6.2f}s   (baseline - this) = {delta:6.2f}s "
             f"({100*delta/base:5.1f}% of baseline)")


if __name__ == "__main__":
    main()

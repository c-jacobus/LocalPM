"""Shared, reusable Fisher-diagonal mass-matrix machinery, factored out of
`diagnose_fisher_mass_matrix_v2.py` once that script's own DIAGONAL-probe calibration (not the
axis-aligned one `diagnose_fisher_mass_matrix.py` used, which hit an exact central-difference-
gradient null at k_Nyq -- see `diagnose_fisher_axis_vs_diagonal.py`) was confirmed to work, so the
later random-init chain script doesn't have to duplicate ~150 lines or re-derive the same
Fourier-diagonal mass-matrix leapfrog bookkeeping.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')


def diagonal_mode(k_val, x_idx, res):
    xx, yy, zz = jnp.meshgrid(x_idx, x_idx, x_idx, indexing="ij")
    k1 = k_val / jnp.sqrt(3.0)
    u = jnp.cos(k1 * (xx + yy + zz))
    return u / jnp.linalg.norm(u)


def measure_fisher_diagonal(log_likelihood, s_true, res, dx, n_k=10, eps_fd=1e-3, cache_path=None,
                            force=False):
    """Central-FD Hessian-vector-product-style measurement of -v^T Hessian(log_likelihood)(s_true) v
    along a DIAGONAL (non-axis-aligned, hence not subject to the central-difference-gradient's own
    exact axis-Nyquist null) unit direction, at `n_k` k values geometrically spaced from the box
    fundamental to the grid Nyquist. Cached to `cache_path` (an .npz) when given, since each point
    costs ~1 minute (two full forward-model gradient evaluations)."""
    boxsize = res * dx
    k_F = 2 * onp.pi / boxsize
    k_Nyq = onp.pi / dx
    if cache_path is not None and Path(cache_path).exists() and not force:
        d = onp.load(cache_path)
        print(f"[measure_fisher_diagonal] cache hit: {cache_path}", flush=True)
        return d["k_probe"], d["fisher_vals"]

    x_idx = jnp.arange(res) * dx
    grad_ll = jax.grad(log_likelihood)
    k_probe = onp.geomspace(k_F, k_Nyq, n_k)

    # Resumable: each probe costs ~2 minutes and this project's own shared/interactive nodes have
    # real, unpredictable interruptions (GPU contention OOM, or -- confirmed directly this session
    # -- the whole SLURM allocation ending mid-computation with zero warning). The final cache
    # above is only written once ALL n_k probes complete; without this, an interruption at probe
    # k of n_k throws away k-1 already-expensive results. Partial progress checkpoints to a
    # SEPARATE file (never treated as the trustworthy "complete" cache above) after every probe.
    partial_path = None if cache_path is None else Path(str(cache_path) + ".partial.npz")
    fisher_vals = []
    start_i = 0
    if partial_path is not None and partial_path.exists() and not force:
        d = onp.load(partial_path)
        prev_k_probe = onp.asarray(d["k_probe"])
        if len(prev_k_probe) <= n_k and onp.allclose(prev_k_probe, k_probe[:len(prev_k_probe)]):
            fisher_vals = list(onp.asarray(d["fisher_vals"]))
            start_i = len(fisher_vals)
            print(f"[measure_fisher_diagonal] partial cache hit: resuming from probe "
                 f"{start_i}/{n_k} -> {partial_path}", flush=True)

    for k_val in k_probe[start_i:]:
        t0 = time.time()
        v = diagonal_mode(float(k_val), x_idx, res)
        g_plus = grad_ll(s_true + eps_fd * v)
        g_minus = grad_ll(s_true - eps_fd * v)
        fisher_k = float(-jnp.sum(v * (g_plus - g_minus)) / (2 * eps_fd))
        fisher_vals.append(fisher_k)
        print(f"  [measure_fisher_diagonal] k={k_val:.4f}  Fisher={fisher_k:.6e}  "
             f"({time.time()-t0:.1f}s)", flush=True)
        if partial_path is not None:
            onp.savez(partial_path, k_probe=k_probe[:len(fisher_vals)],
                     fisher_vals=onp.asarray(fisher_vals))
    fisher_vals = onp.asarray(fisher_vals)
    if cache_path is not None:
        onp.savez(cache_path, k_probe=k_probe, fisher_vals=fisher_vals)
        print(f"[measure_fisher_diagonal] cached -> {cache_path}", flush=True)
        if partial_path is not None and partial_path.exists():
            partial_path.unlink()
    return k_probe, fisher_vals


def build_mass_hat(k_probe, fisher_vals, res, boxsize):
    """Piecewise log-log interpolation of the measured Fisher_likelihood(k) onto the full rfft
    grid (mirrors `abacus_stochasticity_spectrum.build_noise_grid`'s own convention: log-log
    linear between bins, flat-extrapolated beyond the measured range) -- NOT a single global
    power-law fit, which badly misrepresents a Fisher(k) whose log-log slope steepens across the
    range (confirmed non-power-law in the original, axis-aligned-probe measurement)."""
    fisher_clipped = onp.clip(onp.asarray(fisher_vals), 1e-12, None)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    log_k_clipped = onp.log(onp.clip(kmag, k_probe[0], k_probe[-1]))
    log_fisher_grid = onp.interp(log_k_clipped, onp.log(k_probe), onp.log(fisher_clipped))
    fisher_grid = onp.where(kmag > 0, onp.exp(log_fisher_grid), 0.0)
    return jnp.asarray(1.0 + fisher_grid)


def make_mass_ops(mass_hat, res):
    sqrt_mass_hat = jnp.sqrt(mass_hat)
    inv_mass_hat = 1.0 / mass_hat
    inv_sqrt_mass_hat = 1.0 / sqrt_mass_hat

    def apply_fourier_scale(v, scale_hat):
        v_hat = jnp.fft.rfftn(v)
        return jnp.fft.irfftn(v_hat * scale_hat, s=(res, res, res))

    def draw_momentum(key):
        z = jax.random.normal(key, (res, res, res), dtype=jnp.float64)
        return apply_fourier_scale(z, sqrt_mass_hat)

    def kinetic_energy(p):
        q = apply_fourier_scale(p, inv_sqrt_mass_hat)
        return 0.5 * jnp.sum(q ** 2)

    def velocity(p):
        return apply_fourier_scale(p, inv_mass_hat)

    return draw_momentum, kinetic_energy, velocity


def make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity):
    def mass_leapfrog_step(key, x, log_post_fn, step_size, n_leap):
        key_p, key_u = jax.random.split(key)
        p0 = draw_momentum(key_p)
        logp0, g0 = jax.value_and_grad(log_post_fn)(x)
        H0 = -logp0 + kinetic_energy(p0)

        p = p0 + 0.5 * step_size * g0
        xn = x
        for i in range(n_leap):
            xn = xn + step_size * velocity(p)
            g = jax.grad(log_post_fn)(xn)
            p = p + step_size * g * (1.0 if i < n_leap - 1 else 0.5)
        logpn = log_post_fn(xn)
        Hn = -logpn + kinetic_energy(p)

        log_accept = jnp.minimum(0.0, H0 - Hn)
        accept = jnp.log(jax.random.uniform(key_u)) < log_accept
        x_new = jnp.where(accept, xn, x)
        logp_new = jnp.where(accept, logpn, logp0)
        return x_new, accept, logp_new

    return mass_leapfrog_step

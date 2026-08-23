"""Corrected Fisher-diagonal mass-matrix calibration, per the axis-vs-diagonal degeneracy found in
`diagnose_fisher_axis_vs_diagonal.py`: the ORIGINAL `diagnose_fisher_mass_matrix.py` measured
Fisher_likelihood(k) using AXIS-ALIGNED probes throughout, and at k=k_Nyq that probe IS the exact
grid Nyquist mode along one axis -- a mode a standard central-difference gradient stencil responds
to with EXACTLY ZERO force by construction. Measured decisively: Fisher_axis(k_Nyq)=-2.5e-21
(numerical zero) vs Fisher_diagonal(k_Nyq)=0.510 -- twenty orders of magnitude apart. The original
power-law fit (residual 30.8 in log-space) was garbage, dominated by this one corrupted endpoint.

Fix: measure Fisher_likelihood(k) using a DIAGONAL probe (k_vec=(k,k,k)/sqrt(3), validated
non-degenerate at both k_F and k_Nyq) at MORE k points, and build mass_hat via PIECEWISE LOG-LOG
INTERPOLATION (mirroring `abacus_stochasticity_spectrum.build_noise_grid`'s own convention) instead
of a single global power law -- the earlier session already found the log-log slope steepens
substantially across the range (not a single power law), so a global power-law fit was always
going to misrepresent the shape even before the degenerate-endpoint problem is considered.
"""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.core.grids import get_fourier_grid

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX, N_LEAP
from whitened_fourier_coords import build_whitening
from hyppm.diagnostics import cross_correlation_coefficient
from sampler_premise_hmc import leapfrog_hmc_step

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))
print(f"noise_std = {noise_std:.4e}", flush=True)

boxsize_local = RES_LOCAL * DX
s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, boxsize_local)
s_true = delta_to_s(delta_ini_true_bare)
d = RES_LOCAL ** 3


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


k_F = 2 * jnp.pi / boxsize_local
k_Nyq = jnp.pi / DX
x_idx = jnp.arange(RES_LOCAL) * DX
XX, YY, ZZ = jnp.meshgrid(x_idx, x_idx, x_idx, indexing="ij")


def diagonal_mode(k_val):
    k1 = k_val / jnp.sqrt(3.0)
    u = jnp.cos(k1 * (XX + YY + ZZ))
    return u / jnp.linalg.norm(u)


print("\n--- Fisher_likelihood(k) at s_true, DIAGONAL probe only (non-degenerate at every k "
     "tested), central finite difference of jax.grad ---", flush=True)
grad_ll = jax.grad(log_likelihood)
EPS_FD = 1e-3
k_probe = onp.geomspace(float(k_F), float(k_Nyq), 10)
fisher_vals = []
for k_val in k_probe:
    t0 = time.time()
    v = diagonal_mode(float(k_val))
    g_plus = grad_ll(s_true + EPS_FD * v)
    g_minus = grad_ll(s_true - EPS_FD * v)
    fisher_k = float(-jnp.sum(v * (g_plus - g_minus)) / (2 * EPS_FD))
    fisher_vals.append(fisher_k)
    print(f"  k={k_val:.4f}  Fisher_likelihood(k)={fisher_k:.6e}  ({time.time()-t0:.1f}s)",
         flush=True)
fisher_vals = onp.asarray(fisher_vals)
fisher_vals_clipped = onp.clip(fisher_vals, 1e-12, None)
n_clipped = int(onp.sum(fisher_vals < 1e-12))
if n_clipped:
    print(f"  ({n_clipped} point(s) clipped to 1e-12 floor before log-log interpolation -- "
         f"FD noise floor, not a real negative Fisher)", flush=True)

print("\n--- piecewise log-log interpolation onto the full rfft grid (build_noise_grid's own "
     "convention: log-log linear between bins, flat-extrapolated at the ends) ---", flush=True)
k_vecs = get_fourier_grid((RES_LOCAL,) * 3, boxsize=boxsize_local, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
log_k_clipped = onp.log(onp.clip(kmag, k_probe[0], k_probe[-1]))
log_fisher_grid = onp.interp(log_k_clipped, onp.log(k_probe), onp.log(fisher_vals_clipped))
fisher_grid = onp.where(kmag > 0, onp.exp(log_fisher_grid), 0.0)
mass_hat = jnp.asarray(1.0 + fisher_grid)
print(f"  mass_hat(k) range over full grid: min={float(jnp.min(mass_hat)):.4e} "
     f"max={float(jnp.max(mass_hat)):.4e}  (at k=0: {float(mass_hat[0,0,0]):.4e}, should be 1.0)",
     flush=True)


def apply_fourier_scale(v, scale_hat):
    v_hat = jnp.fft.rfftn(v)
    return jnp.fft.irfftn(v_hat * scale_hat, s=(RES_LOCAL, RES_LOCAL, RES_LOCAL))


sqrt_mass_hat = jnp.sqrt(mass_hat)
inv_mass_hat = 1.0 / mass_hat
inv_sqrt_mass_hat = 1.0 / sqrt_mass_hat


def draw_momentum(key):
    z = jax.random.normal(key, (RES_LOCAL, RES_LOCAL, RES_LOCAL), dtype=jnp.float64)
    return apply_fourier_scale(z, sqrt_mass_hat)


def kinetic_energy(p):
    q = apply_fourier_scale(p, inv_sqrt_mass_hat)
    return 0.5 * jnp.sum(q ** 2)


def velocity(p):
    return apply_fourier_scale(p, inv_mass_hat)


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


print("\n--- sanity check: mass-matrix leapfrog reduces EXACTLY to the plain isotropic one when "
     "mass_hat==1 everywhere ---", flush=True)
mass_hat_id = jnp.ones_like(mass_hat)
sqrt_mass_hat_bak, inv_mass_hat_bak, inv_sqrt_mass_hat_bak = sqrt_mass_hat, inv_mass_hat, \
    inv_sqrt_mass_hat
sqrt_mass_hat = jnp.sqrt(mass_hat_id)
inv_mass_hat = 1.0 / mass_hat_id
inv_sqrt_mass_hat = 1.0 / sqrt_mass_hat
key_check = jax.random.PRNGKey(999)
x_check, acc_check, logp_check = mass_leapfrog_step(key_check, s_true, log_prior_whitened, 5.5577e-2,
                                                    N_LEAP)
x_ref, acc_ref, logp_ref = leapfrog_hmc_step(key_check, s_true, log_prior_whitened, 5.5577e-2, N_LEAP)
rel_diff = float(jnp.linalg.norm(x_check - x_ref) / jnp.linalg.norm(x_ref))
print(f"  identity-mass vs plain leapfrog: rel_diff(x)={rel_diff:.3e}  acc match="
     f"{bool(acc_check) == bool(acc_ref)}  ({'PASS' if rel_diff < 1e-10 else 'FAIL'})", flush=True)
sqrt_mass_hat, inv_mass_hat, inv_sqrt_mass_hat = sqrt_mass_hat_bak, inv_mass_hat_bak, \
    inv_sqrt_mass_hat_bak

print("\n--- pilot step-size search, FULL posterior, Fisher-preconditioned leapfrog (corrected "
     "calibration) ---", flush=True)
key = jax.random.PRNGKey(0)
step_init, n_pilot, max_trials, factor = 5.5577e-2, 8, 16, 3.0
history = []
step = step_init
direction = None
for trial in range(max_trials):
    key, subkey = jax.random.split(key)
    accs = []
    x = s_true
    t0 = time.time()
    for i in range(n_pilot):
        subkey, k_i = jax.random.split(subkey)
        x, acc, _ = mass_leapfrog_step(k_i, x, log_post, step, N_LEAP)
        accs.append(bool(acc))
    acc_rate = float(onp.mean(accs))
    history.append((step, acc_rate))
    print(f"  pilot step={step:.4e} accept={acc_rate:.3f} (n={n_pilot}) ({time.time()-t0:.1f}s)",
         flush=True)
    if direction is None:
        direction = factor if acc_rate >= 0.5 else (1.0 / factor)
    if direction > 1.0 and acc_rate < 0.5:
        break
    if direction < 1.0 and acc_rate >= 0.5:
        break
    step *= direction

good = [s_ for s_, a in history if a >= 0.5]
step_size = max(good) if good else min(h[0] for h in history)
print(f"chosen step_size = {step_size:.4e}  (vs plain-isotropic chain's own 2.287e-05, ratio = "
     f"{step_size / 2.287e-05:.4e})", flush=True)

print("\n--- 15 iterations at this step, from s_true, k-RESOLVED r(k) via shell-averaged "
     "cross-correlation (not a single-mode projection) ---", flush=True)
x = s_true
accs_all = []
N_ITERS = 15
t0 = time.time()
for it in range(N_ITERS):
    key, k_i = jax.random.split(key)
    x, acc, logp = mass_leapfrog_step(k_i, x, log_post, step_size, N_LEAP)
    accs_all.append(bool(acc))
    delta_x = s_to_delta(x)
    k_bins, r_k = cross_correlation_coefficient(onp.asarray(delta_x), boxsize_local, n_bins=12)
    r_lo, r_mid, r_hi = r_k[0], r_k[len(r_k) // 2], r_k[-1]
    print(f"  [{it+1}/{N_ITERS}] logp={float(logp):.6e} accept={bool(acc)}  "
         f"r(k_lo={k_bins[0]:.3f})={r_lo:.4f}  r(k_mid={k_bins[len(r_k)//2]:.3f})={r_mid:.4f}  "
         f"r(k_hi={k_bins[-1]:.3f})={r_hi:.4f}", flush=True)
print(f"{N_ITERS} iterations done, {time.time()-t0:.1f}s, accept_rate="
     f"{float(onp.mean(accs_all)):.3f}", flush=True)
print("DONE", flush=True)

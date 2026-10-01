"""Critique's own Order item 4, now unblocked (items 1-2 came back clean, no second bug -- see
RESULTS.md's newest "Second critique" section): build a Fourier-DIAGONAL Fisher mass matrix for
the whitened-coordinate HMC, using a DIRECT measurement of the likelihood's own curvature (no
hand-derived T(k)/P_noise(k) template assumed -- an exact Hessian-vector product of the REAL
forward model at s_true, along several axis-aligned unit k-modes), then test whether a
mass-matrix-preconditioned leapfrog recovers a workable step near the prior-only optimum
(~1e-2 -- `diagnose_prior_only_hmc.py`'s own `5.5577e-2`) instead of the plain-isotropic full-
posterior chain's own `2.287e-5`, and whether low-k and high-k modes then mix comparably.

Mass matrix, diagonal in the SAME Fourier basis `s_to_delta`/`delta_to_s` already use:
  mass_hat(k) = 1 + Fisher_likelihood(k)
(the "1" is the prior's own already-whitened, flat unit curvature; Fisher_likelihood(k) is
measured directly, not assumed, via `-v^T Hessian(log_likelihood)(s_true) v` for unit-normalized
axis-aligned real-space modes v at a handful of k, then radially interpolated in log-log space
onto the full rfft grid).

Standard Euclidean mass-matrix leapfrog, applied via a self-adjoint diagonal-in-Fourier operator
(verified self-consistent: momentum draw p=M^{1/2}z, kinetic energy KE(p)=0.5*sum(M^{-1/2}p)^2,
velocity M^{-1}p -- all three go through the SAME `apply_fourier_scale` helper with reciprocal/
sqrt exponents of `mass_hat`, so the Hermitian/weight bookkeeping that matters for `rfftn`/
`irfftn` round-trips cancels automatically, exactly as it already does for `s_to_delta`/
`delta_to_s` themselves)."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.core.grids import get_fourier_grid

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX, N_LEAP
from whitened_fourier_coords import build_whitening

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


def axis_mode_direction(k_val, axis=0):
    prof = jnp.cos(k_val * x_idx)
    shape = [1, 1, 1]
    shape[axis] = RES_LOCAL
    prof = prof.reshape(shape)
    u = jnp.broadcast_to(prof, (RES_LOCAL,) * 3)
    return u / jnp.linalg.norm(u)


print("\n--- Fisher_likelihood(k) at s_true via CENTRAL FINITE DIFFERENCE of jax.grad (no template "
     "assumed) ---", flush=True)
# NOTE: an earlier version of this measurement used jax.jvp(jax.grad(log_likelihood), ...) (a
# forward-over-reverse HVP) and OOM'd outright ("RESOURCE_EXHAUSTED... 7.51GiB") even on an
# otherwise-idle 40GB GPU -- forward-mode differentiation of an already-reverse-mode (and
# jax.checkpoint-wrapped) graph duplicates buffers in a way plain reverse-mode does not.
# Sidestepped by staying entirely within the ALREADY-PROVEN-CHEAP AD mode this whole session's
# diagnostics use (plain jax.grad/jax.value_and_grad, no OOM in any of them): a central finite
# difference of the gradient along v, projected onto v, gives the same directional curvature
# -v^T H v to O(eps^2) with only two extra ordinary gradient evaluations per k.
grad_ll = jax.grad(log_likelihood)
EPS_FD = 1e-3
k_probe = onp.geomspace(float(k_F), float(k_Nyq), 8)
fisher_vals = []
for k_val in k_probe:
    t0 = time.time()
    v = axis_mode_direction(float(k_val), axis=0)
    g_plus = grad_ll(s_true + EPS_FD * v)
    g_minus = grad_ll(s_true - EPS_FD * v)
    fisher_k = float(-jnp.sum(v * (g_plus - g_minus)) / (2 * EPS_FD))
    fisher_vals.append(fisher_k)
    print(f"  k={k_val:.4f}  Fisher_likelihood(k)={fisher_k:.6e}  ({time.time()-t0:.1f}s)",
         flush=True)
fisher_vals = onp.asarray(fisher_vals)

print("\n  -- eps stability check at k_F (does the FD estimate depend strongly on step size?) --",
     flush=True)
v_kf = axis_mode_direction(float(k_probe[0]), axis=0)
for eps_test in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
    gp = grad_ll(s_true + eps_test * v_kf)
    gm = grad_ll(s_true - eps_test * v_kf)
    fk = float(-jnp.sum(v_kf * (gp - gm)) / (2 * eps_test))
    print(f"    eps={eps_test:.1e}  Fisher(k_F)={fk:.6e}", flush=True)

print(f"\ncross-check vs diagnose_likelihood_magnitude.py's own finite-shift measurement at k_F: "
     f"0.5*Fisher(k_F)={0.5*fisher_vals[0]:.4e}  vs that script's -logL(s_true+1*u_low)-(-logL(s_"
     f"true))~1.558e7 (not expected to match exactly -- HVP is a LOCAL quadratic approx; the finite"
     f" shift also picks up any linear term and nonlinear-in-shift behaviour of the real forward "
     f"model)", flush=True)

print("\n--- radial log-log power-law fit of Fisher_likelihood(k), then build the full rfft-grid "
     "mass_hat ---", flush=True)
log_k, log_f = onp.log(k_probe), onp.log(onp.clip(fisher_vals, 1e-300, None))
slope, intercept = onp.polyfit(log_k, log_f, 1)
print(f"  power-law fit: Fisher_likelihood(k) ~= {onp.exp(intercept):.4e} * k^{slope:.4f}  "
     f"(residuals: {onp.abs(onp.polyval([slope, intercept], log_k) - log_f).max():.4f} max "
     f"log-space)", flush=True)

k_vecs = get_fourier_grid((RES_LOCAL,) * 3, boxsize=boxsize_local, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
kmag_safe = onp.where(kmag > 0, kmag, k_probe[0])
fisher_grid = onp.exp(intercept) * kmag_safe ** slope
fisher_grid = onp.where(kmag > 0, fisher_grid, 0.0)  # k=0 mode: no likelihood curvature added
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
from sampler_premise_hmc import leapfrog_hmc_step
x_ref, acc_ref, logp_ref = leapfrog_hmc_step(key_check, s_true, log_prior_whitened, 5.5577e-2, N_LEAP)
rel_diff = float(jnp.linalg.norm(x_check - x_ref) / jnp.linalg.norm(x_ref))
print(f"  identity-mass vs plain leapfrog: rel_diff(x)={rel_diff:.3e}  acc match="
     f"{bool(acc_check) == bool(acc_ref)}  ({'PASS' if rel_diff < 1e-10 else 'FAIL'})", flush=True)
sqrt_mass_hat, inv_mass_hat, inv_sqrt_mass_hat = sqrt_mass_hat_bak, inv_mass_hat_bak, \
    inv_sqrt_mass_hat_bak

print("\n--- pilot step-size search, FULL posterior, Fisher-preconditioned leapfrog ---",
     flush=True)
key = jax.random.PRNGKey(0)
step_init, n_pilot, max_trials, factor = 5.5577e-2, 8, 14, 3.0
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

print("\n--- 30 iterations at this step, track k-banded mixing (Fisher-preconditioned) ---",
     flush=True)
u_low = axis_mode_direction(float(k_F), axis=0)
u_high = axis_mode_direction(float(k_Nyq), axis=0)
x = s_true
proj_low_0 = float(jnp.sum(x * u_low))
proj_high_0 = float(jnp.sum(x * u_high))
accs_all = []
N_ITERS = 30
t0 = time.time()
for it in range(N_ITERS):
    key, k_i = jax.random.split(key)
    x, acc, logp = mass_leapfrog_step(k_i, x, log_post, step_size, N_LEAP)
    accs_all.append(bool(acc))
    r_ic = float(jnp.corrcoef(s_to_delta(x)[core_mask_3d].ravel(),
                              delta_ini_true_bare[core_mask_3d].ravel())[0, 1])
    print(f"  [{it+1}/{N_ITERS}] logp={float(logp):.6e} accept={bool(acc)} "
         f"r(IC,real-space,core)={r_ic:.4f}", flush=True)
print(f"{N_ITERS} iterations done, {time.time()-t0:.1f}s, accept_rate="
     f"{float(onp.mean(accs_all)):.3f}", flush=True)
proj_low_f = float(jnp.sum(x * u_low))
proj_high_f = float(jnp.sum(x * u_high))
print(f"low-k  mode projection: {proj_low_0:.4f} -> {proj_low_f:.4f}  (moved by "
     f"{abs(proj_low_f - proj_low_0):.4f})", flush=True)
print(f"high-k mode projection: {proj_high_0:.4f} -> {proj_high_f:.4f}  (moved by "
     f"{abs(proj_high_f - proj_high_0):.4f})", flush=True)
print("DONE", flush=True)

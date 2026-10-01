"""Per direct user request (decisive, no forward model needed): sample the WHITENED PRIOR ALONE
via HMC (no likelihood term at all). If the whitening is correctly calibrated, the workable step
size should be close to the textbook d^(-1/4) optimum for a high-dimensional isotropic Gaussian,
and the acceptance rate should be uniformly healthy with no k-dependence (there is no k-dependent
curvature left to cause one). If the workable step comes out ~1e-5 (matching the FULL posterior
chain's own tiny step) even with NO likelihood present, that localizes the remaining problem to
the prior/whitening itself, not the likelihood -- contradicting the extensive verification already
done and requiring another look. If it comes out ~1e-2 (~d^-1/4), the prior is clean and the tiny
full-posterior step is entirely a likelihood-side effect."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hmc_chunked_no_bias import RES_LOCAL, DX
from whitened_fourier_coords import build_whitening
from sampler_premise_hmc import leapfrog_hmc_step

s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
d = RES_LOCAL ** 3
d_inv_quarter = d ** -0.25
print(f"d={d}  d^(-1/4)={d_inv_quarter:.4e}", flush=True)

key = jax.random.PRNGKey(0)
key, k0 = jax.random.split(key)
s0 = jax.random.normal(k0, (RES_LOCAL, RES_LOCAL, RES_LOCAL), dtype=jnp.float64)
lp0 = float(log_prior_whitened(s0))
print(f"log_prior(s0) = {lp0:.6e}  (expected ~ -d/2 = {-d / 2:.6e})", flush=True)

N_LEAP = 3
print(f"\n--- pilot step-size search, prior ONLY (no likelihood, no forward model) ---", flush=True)
step_init, n_pilot, max_trials, factor = d_inv_quarter, 20, 20, 3.0
history = []
step = step_init
direction = None
for trial in range(max_trials):
    key, subkey = jax.random.split(key)
    accs = []
    x = s0
    t0 = time.time()
    for i in range(n_pilot):
        subkey, k_i = jax.random.split(subkey)
        x, acc, _ = leapfrog_hmc_step(k_i, x, log_prior_whitened, step, N_LEAP)
        accs.append(bool(acc))
    acc_rate = float(onp.mean(accs))
    history.append((step, acc_rate))
    print(f"  pilot step={step:.4e} accept={acc_rate:.3f} (n={n_pilot}) ({time.time() - t0:.2f}s)",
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
print(f"chosen step_size = {step_size:.4e}  (vs d^(-1/4) = {d_inv_quarter:.4e}, "
     f"ratio = {step_size / d_inv_quarter:.4e})", flush=True)

print(f"\n--- run 200 iterations at this step, track k-banded acceptance / mixing ---", flush=True)
boxsize_local = RES_LOCAL * DX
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


u_low = axis_mode_direction(k_F, axis=0)
u_high = axis_mode_direction(k_Nyq, axis=0)

x = s0
proj_low_0 = float(jnp.sum(x * u_low))
proj_high_0 = float(jnp.sum(x * u_high))
accs_all = []
N_ITERS = 200
t0 = time.time()
for it in range(N_ITERS):
    key, k_i = jax.random.split(key)
    x, acc, logp = leapfrog_hmc_step(k_i, x, log_prior_whitened, step_size, N_LEAP)
    accs_all.append(bool(acc))
print(f"{N_ITERS} iterations done, {time.time() - t0:.1f}s, accept_rate="
     f"{float(onp.mean(accs_all)):.3f}", flush=True)
proj_low_f = float(jnp.sum(x * u_low))
proj_high_f = float(jnp.sum(x * u_high))
print(f"low-k  mode projection: {proj_low_0:.4f} -> {proj_low_f:.4f}  "
     f"(moved by {abs(proj_low_f - proj_low_0):.4f}, expect O(1) movement over 200 iters if "
     f"mixing normally)", flush=True)
print(f"high-k mode projection: {proj_high_0:.4f} -> {proj_high_f:.4f}  "
     f"(moved by {abs(proj_high_f - proj_high_0):.4f})", flush=True)
print("DONE", flush=True)

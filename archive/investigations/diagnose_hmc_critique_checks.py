"""Responds directly to an external critique of the `hmc_chunked_no_bias.py` gradient-chaos
finding, which argues the reported numbers (log_post(s_true)=-4.42e6, |grad(log_post)(s_true)|=
6.15e6) are algebraically inconsistent with a prior-dominated point (expected |grad|~sqrt(2*|lp|)
~2970, a ~2000x mismatch) and proposes this is a normalization/chain-rule bug in the whitening,
not genuine chaos. Runs the critique's own proposed checks against the REAL pipeline, in order of
cost (cheapest/most decisive first):

  A. std(s_true), |s_true| vs sqrt(d) -- is s_true's own real-space scale what the whitening
     construction intends?
  B. log_prior_whitened(s_true) alone and its EXACT gradient-norm identity |grad_prior|==|s_true|
     (pure algebra, no forward model -- isolates whether the PRIOR half of the code has a bug).
  C. Round-trip sensitivity: s_to_delta(s_true) differs from delta_ini_true_bare by ~1e-8 relative
     (whitened_fourier_coords.verify_whitening's own already-established number) -- does forwarding
     THAT tiny difference through N_P BullFrog steps blow up (direct, gradient-free evidence of
     genuine sensitivity/chaos, or lack of it)?
  D. Full log_post/grad(log_post) at s_true, decomposed: grad_likelihood = grad_full - grad_prior
     (linear since log_post=log_prior+log_likelihood) -- localizes whether the excess-over-2970
     gradient magnitude comes from the prior term (bug) or the likelihood term (chaos, real or
     apparent).
  E. Finite-difference vs analytic gradient at a NON-truth point (where the likelihood gradient is
     generically nonzero, unlike at truth), along a low-k and a high-k unit direction -- tests
     whether the chain rule through the whitening transform is correctly scaled per the critique's
     own suspected mechanism (a missing/extra sqrt(P_target(k)) factor would show up as a
     k-dependent FD-vs-analytic ratio).
  F. Delta log_post at s_true + 1.0*(unit low-k mode) -- distinguishes "genuinely unconstrained
     large-scale mode" (Delta~O(1)) from "well-constrained, sampler pushed off by a wrong force"
     (Delta~1e4), per the critique's own framing.
"""
import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX
from whitened_fourier_coords import build_whitening

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
s_true = delta_to_s(delta_ini_true_bare)

d = RES_LOCAL ** 3
print(f"\n=== A: scale of s_true ===", flush=True)
print(f"d = RES_LOCAL^3 = {d}, sqrt(d) = {d ** 0.5:.2f}", flush=True)
print(f"mean(s_true) = {float(jnp.mean(s_true)):.6e}, std(s_true) = {float(jnp.std(s_true)):.6f}, "
     f"|s_true| = {float(jnp.linalg.norm(s_true)):.6e}", flush=True)
key0 = jax.random.PRNGKey(12345)
z_iid = jax.random.normal(key0, s_true.shape, dtype=jnp.float64)
print(f"[reference] a literal jax.random.normal draw of the SAME shape: "
     f"std={float(jnp.std(z_iid)):.6f}, |z|={float(jnp.linalg.norm(z_iid)):.6e} "
     f"(sanity check on the reference itself, should be ~1 and ~sqrt(d))", flush=True)

print(f"\n=== B: prior-only value/gradient identity (no forward model) ===", flush=True)
lp_prior_true = float(log_prior_whitened(s_true))
t0 = time.time()
grad_prior_true = jax.grad(log_prior_whitened)(s_true)
g_prior_norm = float(jnp.linalg.norm(grad_prior_true))
print(f"log_prior_whitened(s_true) = {lp_prior_true:.6e}  (expected ~ -d/2 = {-d / 2:.6e} if "
     f"std(s_true)==1)", flush=True)
print(f"|grad(log_prior_whitened)(s_true)| = {g_prior_norm:.6e}  ({time.time() - t0:.2f}s)",
     flush=True)
print(f"EXACT algebraic identity check: |grad_prior| should equal |s_true| exactly "
     f"(log_prior_whitened(s)=-0.5*sum(s_hat^2) with unit Jacobian per real dof) -> "
     f"|s_true|={float(jnp.linalg.norm(s_true)):.6e} vs |grad_prior|={g_prior_norm:.6e}, "
     f"ratio={g_prior_norm / float(jnp.linalg.norm(s_true)):.6f}", flush=True)
print(f"sqrt(2*|lp_prior_true|) = {(2 * abs(lp_prior_true)) ** 0.5:.6e}  (should also equal "
     f"|grad_prior| exactly)", flush=True)

print(f"\n=== setting up true observation (forward model, no grad) ===", flush=True)
gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
t0 = time.time()
delta_final_obs = forward(gp_true, gm_true)
delta_final_obs.block_until_ready()
print(f"forward(true) done, {time.time() - t0:.1f}s", flush=True)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))
print(f"noise_std = {noise_std:.4e}", flush=True)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


print(f"\n=== C: does the whitening round-trip's own tiny IC difference blow up under the "
     f"dynamics? ===", flush=True)
delta_bare_rt = s_to_delta(s_true)
rel_ic_diff = float(jnp.linalg.norm(delta_bare_rt - delta_ini_true_bare)
                    / jnp.linalg.norm(delta_ini_true_bare))
print(f"||s_to_delta(s_true) - delta_ini_true_bare|| / ||delta_ini_true_bare|| = {rel_ic_diff:.3e}",
     flush=True)
gp_rt, gm_rt = bare_delta_to_gp_gm(delta_bare_rt)
t0 = time.time()
delta_final_rt = forward(gp_rt, gm_rt)
delta_final_rt.block_until_ready()
print(f"forward(round-trip IC) done, {time.time() - t0:.1f}s", flush=True)
resid_rt = jnp.where(core_mask_3d, delta_final_rt - delta_final_obs, 0.0)
rel_final_diff = float(jnp.linalg.norm(resid_rt) / jnp.linalg.norm(
    jnp.where(core_mask_3d, delta_final_obs, 0.0)))
lik_true = float(-0.5 * jnp.sum(resid_rt ** 2) / noise_std ** 2)
print(f"final-field relative difference (core) from a {rel_ic_diff:.3e}-level IC perturbation: "
     f"{rel_final_diff:.3e}", flush=True)
print(f"log_likelihood(s_true) [round-trip residual] = {lik_true:.6e}  "
     f"(this IS what the chain's own log_likelihood(s_true) call computes internally)", flush=True)
if rel_ic_diff > 0:
    amp_factor = rel_final_diff / rel_ic_diff
    print(f"amplification factor (final rel diff / IC rel diff) = {amp_factor:.3e}", flush=True)

print(f"\n=== D: decompose |grad(log_post)(s_true)| into prior vs likelihood contributions ===",
     flush=True)
t0 = time.time()
lp_full_true, grad_full_true = jax.value_and_grad(log_post)(s_true)
lp_full_true = float(lp_full_true)
g_full_norm = float(jnp.linalg.norm(grad_full_true))
print(f"log_post(s_true) = {lp_full_true:.6e}  |grad(log_post)(s_true)| = {g_full_norm:.6e}  "
     f"({time.time() - t0:.1f}s)", flush=True)
grad_lik_true = grad_full_true - grad_prior_true
g_lik_norm = float(jnp.linalg.norm(grad_lik_true))
print(f"=> |grad_prior| = {g_prior_norm:.6e}, |grad_likelihood| = {g_lik_norm:.6e} "
     f"(grad_full = grad_prior + grad_likelihood exactly, since log_post is their sum)", flush=True)
print(f"critique's check 1: expected |grad| if prior-dominated = sqrt(2*|log_post(s_true)|) = "
     f"{(2 * abs(lp_full_true)) ** 0.5:.6e}  vs measured |grad_full| = {g_full_norm:.6e}  "
     f"(ratio={g_full_norm / (2 * abs(lp_full_true)) ** 0.5:.3e})", flush=True)
print(f"VERDICT: {'PRIOR term itself is inconsistent (likely bug in whitening/log_prior code)' if g_prior_norm > 10 * (2 * abs(lp_prior_true)) ** 0.5 else 'prior term is internally consistent (exact identity holds)'}"
     , flush=True)
print(f"         {'likelihood gradient dominates the total, despite near-zero likelihood VALUE at truth (consistent with the chaos/sensitivity claim, or a chain-rule bug specific to the likelihood path)' if g_lik_norm > g_prior_norm else 'likelihood gradient is subdominant -- excess must be explained elsewhere'}",
     flush=True)

print(f"\n=== E: finite-difference vs analytic gradient at a NON-truth point, banded by k ===",
     flush=True)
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
print(f"low-k direction: k={float(k_F):.4e} h/Mpc (box fundamental); "
     f"high-k direction: k={float(k_Nyq):.4e} h/Mpc (mesh Nyquist)", flush=True)

key1 = jax.random.PRNGKey(2)
noise_rand = jax.random.normal(key1, s_true.shape, dtype=jnp.float64)
s_rand = s_true + 0.3 * noise_rand

t0 = time.time()
lp_rand, grad_rand = jax.value_and_grad(log_post)(s_rand)
print(f"log_post(s_rand) = {float(lp_rand):.6e}  |grad| = "
     f"{float(jnp.linalg.norm(grad_rand)):.6e}  ({time.time() - t0:.1f}s)", flush=True)

h = 1.0e-3
for name, u in [("low-k", u_low), ("high-k", u_high)]:
    analytic = float(jnp.sum(grad_rand * u))
    t0 = time.time()
    lp_plus = float(log_post(s_rand + h * u))
    lp_minus = float(log_post(s_rand - h * u))
    fd = (lp_plus - lp_minus) / (2 * h)
    print(f"[{name}] analytic directional deriv = {analytic:.6e}  central-FD = {fd:.6e}  "
         f"ratio(FD/analytic) = {fd / analytic if analytic != 0 else float('nan'):.4f}  "
         f"({time.time() - t0:.1f}s for 2 forward evals)", flush=True)

print(f"\n=== F: Delta log_post at s_true + 1.0*(unit low-k mode) ===", flush=True)
t0 = time.time()
lp_shift = float(log_post(s_true + 1.0 * u_low))
dlogp = lp_shift - lp_full_true
print(f"log_post(s_true + 1*u_low) = {lp_shift:.6e}   log_post(s_true) = {lp_full_true:.6e}   "
     f"Delta = {dlogp:.6e}  ({time.time() - t0:.1f}s)", flush=True)
print(f"interpretation: |Delta| ~ O(1) => genuinely unconstrained large-scale mode (real "
     f"identifiability limit); |Delta| ~ 1e4+ => well constrained, something else is pushing the "
     f"sampler off it", flush=True)

print("\nDONE", flush=True)

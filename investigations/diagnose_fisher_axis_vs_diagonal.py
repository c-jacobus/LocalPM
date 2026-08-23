"""Sanity check before trusting diagnose_fisher_mass_matrix.py's own near-zero Fisher_likelihood
reading at k~k_Nyq: EVERY k-probe used in this whole session's diagnostics (check-1, check-2, and
the Fisher measurement) is an AXIS-ALIGNED mode, cos(k*x) broadcast along one axis. At EXACTLY
k=k_Nyq=pi/dx, that is the LITERAL grid Nyquist mode along that axis (the alternating +1,-1,+1,-1..
pattern) -- and a standard central-difference gradient stencil ((f[i+1]-f[i-1])/(2dx)) gives an
EXACTLY ZERO response to that pattern by construction (f[i+1]=f[i-1] for the alternating sequence).
This is a well-known, EXACT null of the discrete gradient operator this project's whole force
calculation uses (`operators.gradient`), not a new finding -- but it means an axis-aligned probe AT
k_Nyq is the single WORST-CASE direction for measuring "how much does the forward model respond to
near-Nyquist content," not a representative one. Compares Fisher_likelihood at the SAME |k| via
(a) the axis-aligned probe (reproducing the original measurement) and (b) a DIAGONAL probe
(k_vec=(k,k,k)/sqrt(3), which is NOT aligned with any single central-difference stencil axis and so
should not hit the same exact null) at two k values: near k_Nyq (the suspect point) and, as a
control, at k_F (where no such degeneracy is expected, so axis-aligned and diagonal should roughly
agree)."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))

from whitened_fourier_coords import build_whitening
boxsize_local = RES_LOCAL * DX
s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, boxsize_local)
s_true = delta_to_s(delta_ini_true_bare)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


grad_ll = jax.grad(log_likelihood)
EPS_FD = 1e-3
k_F = 2 * jnp.pi / boxsize_local
k_Nyq = jnp.pi / DX
x_idx = jnp.arange(RES_LOCAL) * DX
XX, YY, ZZ = jnp.meshgrid(x_idx, x_idx, x_idx, indexing="ij")


def fisher_along(v):
    v = v / jnp.linalg.norm(v)
    g_plus = grad_ll(s_true + EPS_FD * v)
    g_minus = grad_ll(s_true - EPS_FD * v)
    return float(-jnp.sum(v * (g_plus - g_minus)) / (2 * EPS_FD))


def axis_mode(k_val):
    prof = jnp.cos(k_val * x_idx).reshape(RES_LOCAL, 1, 1)
    return jnp.broadcast_to(prof, (RES_LOCAL,) * 3)


def diagonal_mode(k_val):
    # k_vec = (k_val,k_val,k_val)/sqrt(3) so |k_vec|=k_val; NOT aligned with any single stencil
    # axis, so it should not hit the axis-aligned central-difference null.
    k1 = k_val / jnp.sqrt(3.0)
    return jnp.cos(k1 * (XX + YY + ZZ))


print(f"k_F={float(k_F):.4f}  k_Nyq={float(k_Nyq):.4f}", flush=True)

for label, k_val in [("k_F (control -- no degeneracy expected)", float(k_F)),
                    ("k_Nyq (suspect point)", float(k_Nyq)),
                    ("0.9*k_Nyq (near-suspect)", 0.9 * float(k_Nyq))]:
    t0 = time.time()
    f_axis = fisher_along(axis_mode(k_val))
    f_diag = fisher_along(diagonal_mode(k_val))
    print(f"  {label}: k={k_val:.4f}  Fisher_axis={f_axis:.6e}  Fisher_diagonal={f_diag:.6e}  "
         f"ratio(diag/axis)={f_diag / max(abs(f_axis), 1e-300):.3e}  ({time.time()-t0:.1f}s)",
         flush=True)

print("DONE", flush=True)

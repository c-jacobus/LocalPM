"""Order item 2: is the likelihood magnitude at a unit low-k shift physically reasonable, or does
it point to a missing dx^3/res^3-type factor? Computes the ACTUAL real-space perturbation induced
by a unit shift in the whitened low-k mode (no hand-derivation -- direct evaluation), compares its
RMS to noise_std, and cross-checks the resulting chi-squared-like estimate against the measured
-logL. Also directly measures P(k) of delta_ini_true_bare against the assumed P_target(k) template
to test the "real Abacus field doesn't exactly match the Eisenstein-Hu template" hypothesis for
the log_prior(s_true) vs -d/2 discrepancy."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid

from hyppm.diagnostics import power_spectrum

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX
from whitened_fourier_coords import build_whitening
from hyppm.inference.sampler_premise_forward import COSMO_KWARGS
from hyppm.inference.sampler_premise_posterior import build_p_target_grid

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

print("\n=== P(k) template check: does delta_ini_true_bare's OWN measured power match the "
     "assumed P_target(k)? ===", flush=True)
p_target_grid, weight = build_p_target_grid(RES_LOCAL, boxsize_local)
k_meas, p_meas, n_modes = power_spectrum(delta_ini_true_bare, boxsize_local, n_bins=48)
# evaluate the SAME Eisenstein-Hu template at the bin centers for a direct, like-for-like ratio
dj0 = (DiscoDJ(dim=3, res=RES_LOCAL, boxsize=boxsize_local, cosmo=COSMO_KWARGS, precision="double")
      .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
p_target_at_bins = onp.asarray(dj0.evaluate_linear_ps(1.0, jnp.asarray(k_meas)))
ratio = onp.asarray(p_meas) / p_target_at_bins
print(f"{'k':>10} {'P_measured':>12} {'P_target':>12} {'ratio':>8} {'n_modes':>9}", flush=True)
for i in range(0, len(k_meas), 3):
    print(f"{k_meas[i]:10.4f} {p_meas[i]:12.4e} {p_target_at_bins[i]:12.4e} {ratio[i]:8.4f} "
         f"{n_modes[i]:9.0f}", flush=True)
# aggregate variance check: sum_k weight(k)*P_measured(k)/P_target(k) / d should match
# -2*log_prior(s_true)/d if the per-mode inv_var construction is what's driving the log_prior
# excess (a template-shape mismatch), rather than a uniform code bug.
d = RES_LOCAL ** 3
lp_true = float(log_prior_whitened(s_true))
print(f"\nlog_prior(s_true) = {lp_true:.6e}  -d/2 = {-d / 2:.6e}  "
     f"ratio = {lp_true / (-d / 2):.6f}", flush=True)
mean_ratio_weighted = float(onp.sum(onp.asarray(n_modes) * ratio) / onp.sum(n_modes))
print(f"mode-count-weighted mean(P_measured/P_target) across ALL bins = {mean_ratio_weighted:.6f}  "
     f"(if this matches the log_prior/(-d/2) ratio above, the discrepancy is a real P(k) template "
     f"mismatch, not a code bug)", flush=True)

print("\n=== likelihood magnitude at a unit low-k shift: direct measurement, no hand-derivation "
     "===", flush=True)
k_F = 2 * jnp.pi / boxsize_local
x_idx = jnp.arange(RES_LOCAL) * DX
prof = jnp.cos(k_F * x_idx).reshape(RES_LOCAL, 1, 1)
u_low = jnp.broadcast_to(prof, (RES_LOCAL,) * 3)
u_low = u_low / jnp.linalg.norm(u_low)

delta_bare_pert = s_to_delta(u_low)  # linear map, no forward model needed
rms_full = float(jnp.sqrt(jnp.mean(delta_bare_pert ** 2)))
rms_core = float(jnp.sqrt(jnp.mean(delta_bare_pert[core_mask_3d] ** 2)))
print(f"delta_bare perturbation from a UNIT shift in u_low: RMS(full)={rms_full:.4e}  "
     f"RMS(core)={rms_core:.4e}  (compare to delta_ini_true_bare's own RMS = "
     f"{float(jnp.std(delta_ini_true_bare)):.4e})", flush=True)

gp_pert, gm_pert = bare_delta_to_gp_gm(delta_bare_pert)
gp_shift, gm_shift = gp_true + gp_pert, gm_true + gm_pert
delta_final_shift = forward(gp_shift, gm_shift)
resid = jnp.where(core_mask_3d, delta_final_shift - delta_final_obs, 0.0)
neg_log_L = float(0.5 * jnp.sum(resid ** 2) / noise_std ** 2)
rms_resid_core = float(jnp.sqrt(jnp.mean(resid[core_mask_3d] ** 2)))
N_core = int(jnp.sum(core_mask_3d))
print(f"measured -logL(s_true+1*u_low) = {neg_log_L:.6e}", flush=True)
print(f"RMS(final-field residual, core) = {rms_resid_core:.4e}  vs noise_std = {noise_std:.4e}  "
     f"ratio (T*delta/sigma per cell, RMS) = {rms_resid_core / noise_std:.4e}", flush=True)
print(f"N_core = {N_core}", flush=True)
theory_estimate = 0.5 * N_core * (rms_resid_core / noise_std) ** 2
print(f"theory check: 0.5*N_core*(RMS_resid/sigma)^2 = {theory_estimate:.6e}  "
     f"(should equal -logL above EXACTLY if -logL = 0.5*sum(resid^2)/sigma^2 and resid is "
     f"roughly uniform in magnitude across the core -- this is just a consistency identity, not "
     f"an independent theory number)", flush=True)
print(f"\nratio (T*delta/sigma) tells us how many noise-sigma this ONE mode's own \"1-prior-sigma\" "
     f"shift moves the core RMS by -- if this ratio is >>1, the DATA genuinely constrains this "
     f"mode's amplitude to much less than its own prior width, which is what makes -logL large; "
     f"whether that's PHYSICALLY reasonable depends on how much true signal a 5%%-noise "
     f"measurement of a low-k mode over a {int(RES_LOCAL**0.333)}...actually N_core={N_core} cell "
     f"volume should be able to constrain.", flush=True)
print("DONE", flush=True)

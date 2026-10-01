"""Direct verification of a domain-expert critique's diagnosis of the flat-logp/frozen-step-size
plateau seen in the 27-iteration WF-warmstart chain. Three fast, no-new-dynamics checks:

(1) sigma_model = RMS(forward(delta_true) - d). NOTE: in THIS experiment `d` (`delta_final_obs`)
    was built as EXACTLY `forward(bare_delta_to_gp_gm(delta_ini_true_bare))` -- no noise was ever
    injected. So this quantity, taken literally, is a pure REPRODUCIBILITY check (rerun forward()
    on the identical input), not a measurement of "irreducible forward-model error" -- it should
    be ~0 (up to floating-point determinism), which would mean the critique's "model floor"
    framing needs a small but important correction: the ~100%-of-RMS residual at iteration 27 is
    NOT because forward() cannot represent d (it can, exactly, at delta_ini=delta_true) but
    because the CHAIN has not found delta_true (chaotic sensitivity / high-dimensional search
    difficulty), which calls for a related but distinct fix.
(2) The raw propagator ceiling: r(k) between `d` (=forward(delta_true), a real, once-evolved
    nonlinear field) and `delta_ini_true_bare` directly, with NO Wiener filtering at all -- the
    best any linear estimator built from `d` alone could ever achieve. Decisive test of whether
    the WF's own r(k=0.478)=0.0068 is a real ceiling (this number is also small) or a bug (this
    number is much larger, e.g. ~0.5).
(3) The WF's own r(k) curve vs the theoretical sqrt(gain(k)), gain(k)=S(k)*ninv_tilde/
    (1+S(k)*ninv_tilde) -- the textbook expected correlation for a genuinely linear
    signal+independent-noise model (flagged as a real caveat: the true `d` vs `delta_ini` relation
    here is NONLINEAR structure formation, not signal+independent-noise, so this comparison is a
    sanity check on the LINEAR-algebra correctness of the port, not a claim that the idealized
    formula must hold exactly).

Also recovers the ACTUAL residual RMS (not just inferred from logp) at s0 (the WF start) and at
the final chain state, to pin down the "resid ~100% of field RMS" claim with real numbers.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg
from hyppm.inference.wiener_filter_warmstart import build_wiener_operator
from whitened_fourier_coords import build_whitening
from hyppm.inference.sampler_premise_posterior import build_p_target_grid
from hyppm import forcesplit
from hyppm.diagnostics import cross_correlation_coefficient

CACHE_DIR_PSCRATCH = cfg.CACHE_DIR.parent


def main():
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d, cosmo = m["delta_ini_true_bare"], m["core_mask_3d"], m["cosmo"]

    obs_cache_path = CACHE_DIR_PSCRATCH / f"observation_cache_res{cfg.RES_LOCAL}.npz"
    obs = onp.load(obs_cache_path)
    delta_final_obs = jnp.asarray(obs["delta_final_obs"])
    noise_std = float(obs["noise_std"])
    delta_wf = onp.asarray(obs["delta_wf"])

    print(f"noise_std (assumed likelihood width) = {noise_std:.4e}", flush=True)
    core_rms_true_field = float(jnp.std(delta_final_obs[core_mask_3d]))
    print(f"core RMS of the true final field = {core_rms_true_field:.4f}  "
         f"(noise_std/core_rms = {noise_std/core_rms_true_field:.4f}, should be ~0.05 by "
         f"construction)", flush=True)

    # (1) sigma_model: literal reproducibility check -- forward(delta_true) recomputed fresh
    print("\n--- (1) sigma_model = RMS(forward(delta_true) - d) [literal, no new noise assumed] ---",
         flush=True)
    gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
    forward_true_fresh = forward(gp_true, gm_true)
    resid_repro = onp.asarray(forward_true_fresh - delta_final_obs)[onp.asarray(core_mask_3d)]
    sigma_model_naive = float(onp.sqrt(onp.mean(resid_repro ** 2)))
    print(f"sigma_model (naive, core RMS) = {sigma_model_naive:.4e}  "
         f"(relative to core field RMS {core_rms_true_field:.4f}: "
         f"{sigma_model_naive/core_rms_true_field:.2e})", flush=True)
    print("NOTE: `d` was built as EXACTLY forward(bare_delta_to_gp_gm(delta_ini_true_bare)) in "
         "this experiment (no noise injected) -- so this number is a reproducibility check, not "
         "a measurement of irreducible model-vs-truth error. A near-zero result here means the "
         "large residual seen at iteration 27 is NOT because forward() cannot represent d (it "
         "can, exactly, at delta_ini=delta_true) -- it is because the CHAIN has not found "
         "delta_true.", flush=True)

    # (2) raw propagator ceiling: r(k) between d and delta_ini_true_bare directly, no WF at all
    print("\n--- (2) raw propagator ceiling: r(k) = corr(d, delta_ini_true_bare), no WF ---",
         flush=True)
    k_raw, r_raw, nm_raw = cross_correlation_coefficient(
        onp.asarray(delta_final_obs), onp.asarray(delta_ini_true_bare), cfg.BOXSIZE_LOCAL,
        n_bins=20)
    for i in range(len(k_raw)):
        if nm_raw[i] > 0:
            print(f"  k={k_raw[i]:.4f}  r_raw={r_raw[i]:.4f}  n_modes={int(nm_raw[i])}", flush=True)

    # (3) WF's own r(k) vs theoretical sqrt(gain(k))
    print("\n--- (3) WF r(k) vs theoretical sqrt(gain(k)) ---", flush=True)
    S_grid, _ = build_p_target_grid(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    S_grid = jnp.where(jnp.isfinite(S_grid), S_grid, 0.0)
    D_end = float(forcesplit.growth_D(cosmo, cfg.A_END_CHAIN))
    ninv_scalar = 1.0 / noise_std ** 2
    ninv_tilde = D_end ** 2 * ninv_scalar
    gain_grid = onp.asarray(S_grid) * ninv_tilde / (1.0 + onp.asarray(S_grid) * ninv_tilde)

    k_wf, r_wf, nm_wf = cross_correlation_coefficient(
        delta_wf, onp.asarray(delta_ini_true_bare), cfg.BOXSIZE_LOCAL, n_bins=20)

    # bin the theoretical gain the SAME way (shell-average gain(k) on the grid, then sqrt)
    from discodj.core.grids import get_fourier_grid
    k_vecs = get_fourier_grid((cfg.RES_LOCAL,) * 3, boxsize=cfg.BOXSIZE_LOCAL, sparse_k_vecs=True,
                             full=False, relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kx, ky, kz = onp.broadcast_arrays(*k_vecs)
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    k_nyq = onp.pi * cfg.RES_LOCAL / cfg.BOXSIZE_LOCAL
    edges = onp.linspace(0, k_nyq, 21)
    print(f"{'k':>8} {'r_wf':>8} {'sqrt(gain)':>10} {'r_raw(ceiling)':>14}")
    for i in range(len(k_wf)):
        if nm_wf[i] == 0:
            continue
        lo, hi = edges[i], edges[i + 1]
        sel = (kmag >= lo) & (kmag < hi)
        gain_bin = float(onp.mean(gain_grid[sel])) if onp.any(sel) else float("nan")
        print(f"{k_wf[i]:>8.4f} {r_wf[i]:>8.4f} {onp.sqrt(max(gain_bin,0)):>10.4f} "
             f"{r_raw[i]:>14.4f}", flush=True)

    # residual RMS at s0 and at the final chain state, precise numbers behind the logp-inferred claim
    print("\n--- residual RMS trajectory: s0 (WF start) vs final chain state ---", flush=True)
    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    s0 = delta_to_s(jnp.asarray(delta_wf))
    gp0, gm0 = bare_delta_to_gp_gm(s_to_delta(s0))
    forward_s0 = forward(gp0, gm0)
    resid_s0 = onp.asarray(forward_s0 - delta_final_obs)[onp.asarray(core_mask_3d)]
    rms_s0 = float(onp.sqrt(onp.mean(resid_s0 ** 2)))
    print(f"RMS(forward(s0) - d) = {rms_s0:.4f}  ({rms_s0/core_rms_true_field*100:.1f}% of core "
         f"field RMS, {rms_s0/noise_std:.2f}x noise_std)", flush=True)

    import os
    hmc_cache_dir = __import__("pathlib").Path(
        f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_seed"
        f"{os.environ.get('HMC_SEED', '1')}")
    chain_final_path = hmc_cache_dir / "chain_final.npz"
    if chain_final_path.exists():
        cf = onp.load(chain_final_path)
        s_final = jnp.asarray(cf["s_final"])
        gpf, gmf = bare_delta_to_gp_gm(s_to_delta(s_final))
        forward_final = forward(gpf, gmf)
        resid_final = onp.asarray(forward_final - delta_final_obs)[onp.asarray(core_mask_3d)]
        rms_final = float(onp.sqrt(onp.mean(resid_final ** 2)))
        print(f"RMS(forward(s_final,it=27) - d) = {rms_final:.4f}  "
             f"({rms_final/core_rms_true_field*100:.1f}% of core field RMS, "
             f"{rms_final/noise_std:.2f}x noise_std)", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()

"""Direct verification of a domain-expert critique of the v2 k-weighted likelihood
(ATLAS_WIENER_WARMSTART.md sec 12-13): since d=forward(delta_true) EXACTLY (no injected noise),
log_likelihood(s) = -0.5*sum_k w_k*|resid_hat(k)|^2 with w_k=inv_var_err(k)>=0 is bounded above by
0 for ANY choice of nonnegative weights, with equality (the GLOBAL max) at s=s_true. So
log_post(s0_wf) > log_post(s_true) can ONLY happen via the PRIOR term (a smoother field being
cheaper under an isotropic-per-mode Gaussian prior) outweighing the likelihood's own correct
penalty for s0's large residual -- i.e. exactly the "prior arbitrage" mechanism this project's own
CLAUDE.md already names as a standing risk for ANY forward model whose effective transfer departs
from unity. This script decomposes log_prior/log_likelihood SEPARATELY at s0 and s_true, and bins
log_likelihood(s0)'s own k-dependent contribution to show WHERE the "budget" is (and is not) being
spent, using s0/s_true already cached in chain_final.npz -- no new BullFrog dynamics beyond ONE
forward pass at s0 (s_true's own forward-pass result is already known to give exactly zero
residual, confirmed in sec 12).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from k_weighted_likelihood import make_log_likelihood_k_weighted
from discodj.core.grids import get_fourier_grid

PSCRATCH = "/pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_v2_seed1"


def main():
    chain = onp.load(f"{PSCRATCH}/chain_final.npz")
    s0 = jnp.asarray(chain["s0"])
    s_true = jnp.asarray(chain["s_true"])
    delta_final_obs = jnp.asarray(chain["delta_final_obs"])

    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]

    calib = onp.load(
        f"/pscratch/sd/c/cjacobus/hyppm_runs/k_weighted_calibration_res{cfg.RES_LOCAL}.npz")
    inv_var_err = jnp.asarray(calib["inv_var_err"])
    q_grid = onp.asarray(calib["q_grid"])

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    log_likelihood = make_log_likelihood_k_weighted(inv_var_err, cfg.RES_LOCAL, forward,
                                                    bare_delta_to_gp_gm, s_to_delta,
                                                    delta_final_obs)

    print("--- separate prior/likelihood breakdown (not just the combined log_post) ---",
         flush=True)
    lp_prior_true = float(log_prior_whitened(s_true))
    ll_true = float(log_likelihood(s_true))
    print(f"s_true:  log_prior={lp_prior_true:.6e}  log_likelihood={ll_true:.6e}  "
         f"log_post={lp_prior_true+ll_true:.6e}", flush=True)

    lp_prior_0 = float(log_prior_whitened(s0))
    ll_0 = float(log_likelihood(s0))
    print(f"s0(WF):  log_prior={lp_prior_0:.6e}  log_likelihood={ll_0:.6e}  "
         f"log_post={lp_prior_0+ll_0:.6e}", flush=True)

    print(f"\nlog_likelihood(s0) <= 0 = log_likelihood(s_true)? "
         f"{ll_0 <= ll_true + 1e-6}  (algebraic necessity for any w_k>=0)", flush=True)
    print(f"log_prior(s0) - log_prior(s_true) = {lp_prior_0 - lp_prior_true:.6e}  "
         f"(positive => s0 is 'cheaper' under the prior, i.e. smoother)", flush=True)
    print(f"log_likelihood(s_true) - log_likelihood(s0) = {ll_true - ll_0:.6e}  "
         f"(the likelihood's own penalty for s0's residual, always >= 0)", flush=True)
    print(f"=> log_post(s0)-log_post(s_true) = "
         f"{(lp_prior_0+ll_0)-(lp_prior_true+ll_true):.6e}  "
         f"(positive means the PRIOR gain exceeds the LIKELIHOOD penalty -- prior arbitrage)",
         flush=True)

    print("\n--- per-k-bin decomposition of log_likelihood(s0)'s own residual ---", flush=True)
    gp0, gm0 = bare_delta_to_gp_gm(s_to_delta(s0))
    delta_final_0 = forward(gp0, gm0)
    resid = onp.asarray(delta_final_0 - delta_final_obs)
    resid_hat = onp.fft.rfftn(resid)
    iv = onp.asarray(inv_var_err)

    k_vecs = get_fourier_grid((cfg.RES_LOCAL,) * 3, boxsize=cfg.BOXSIZE_LOCAL, sparse_k_vecs=True,
                              full=False, relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))

    k_edges = onp.array([0.0, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.4, 0.6, 0.9, 2.0])
    print(f"{'k_lo':>7} {'k_hi':>7} {'n_modes':>9} {'sum(w_k)':>12} {'sum(|resid|^2)':>16} "
         f"{'bin contrib to -2*logL':>24} {'q(mid)':>8}", flush=True)
    total_contrib = 0.0
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag >= lo) & (kmag < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        w_sum = float(iv[mask].sum())
        p_sum = float((onp.abs(resid_hat[mask]) ** 2).sum())
        contrib = float((iv[mask] * onp.abs(resid_hat[mask]) ** 2).sum())
        total_contrib += contrib
        qmid = float(onp.median(q_grid[mask]))
        print(f"{lo:7.3f} {hi:7.3f} {n:9d} {w_sum:12.4e} {p_sum:16.4e} {contrib:24.4e} "
             f"{qmid:8.4f}", flush=True)
    print(f"\nsum of all bin contributions to -2*logL = {total_contrib:.6e}  "
         f"(should match -2*ll_0 = {-2*ll_0:.6e})", flush=True)

    print("\n--- the box fundamental mode specifically ---", flush=True)
    kF = float(kmag[kmag > 0].min())
    at_kF = onp.isclose(kmag, kF)
    print(f"k_F={kF:.6f}  n_modes={int(at_kF.sum())}  q(k_F)={float(onp.median(q_grid[at_kF])):.6e}"
         f"  inv_var_err(k_F)={float(onp.median(iv[at_kF])):.6e}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
